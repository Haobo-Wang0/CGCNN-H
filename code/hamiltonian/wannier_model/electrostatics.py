"""Learned Ewald sources, conservative charge transfer, and reciprocal fields."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .config import ChargeTransferConfig, EwaldConfig, InductionConfig, Precision
from .response import ElectrostaticFields


class ElectrostaticsError(ValueError):
    """Raised when charge-transfer or Ewald inputs are inconsistent."""


@dataclass(frozen=True)
class LayerwiseChargeResult:
    """Charge state accumulated from every message-passing layer."""

    element_charge_table: torch.Tensor
    initial_charge: torch.Tensor
    raw_edge_transfers: tuple[torch.Tensor, ...]
    weighted_edge_transfers: tuple[torch.Tensor, ...]
    layer_charge_deltas: torch.Tensor
    charge_layers: torch.Tensor
    total_charge: torch.Tensor
    initial_graph_sum: torch.Tensor
    transfer_graph_sum: torch.Tensor
    total_graph_sum: torch.Tensor


@dataclass(frozen=True)
class LayerwiseChargeSummary:
    """Memory-bounded charge-transfer state retained by the V3 forward."""

    element_charge_table: torch.Tensor
    initial_charge: torch.Tensor
    total_charge: torch.Tensor
    initial_graph_sum: torch.Tensor
    transfer_graph_sum: torch.Tensor
    total_graph_sum: torch.Tensor


class LayerwiseEdgeChargeTransfer(nn.Module):
    """Predict one conservative edge-charge update per backbone layer."""

    def __init__(
        self,
        *,
        config: ChargeTransferConfig,
        num_atom_types: int,
        edge_feature_dim: int,
        num_layers: int,
        precision: Precision,
    ) -> None:
        super().__init__()
        if num_atom_types <= 0 or edge_feature_dim <= 0 or num_layers <= 0:
            raise ValueError("atom, edge, and layer dimensions must be positive")
        self.config = config
        self.num_atom_types = int(num_atom_types)
        self.num_layers = int(num_layers)
        self.element_embedding = nn.Embedding(
            self.num_atom_types,
            config.charge_channels,
        )
        nn.init.zeros_(self.element_embedding.weight)
        if config.initial_element_charges is not None:
            initial = torch.as_tensor(
                config.initial_element_charges,
                dtype=torch.get_default_dtype(),
            )
            if initial.ndim == 1:
                initial = initial.unsqueeze(-1)
            expected = (self.num_atom_types, config.charge_channels)
            if tuple(initial.shape) != expected:
                raise ValueError(
                    f"initial element charges must have shape {expected}, "
                    f"got {tuple(initial.shape)}"
                )
            with torch.no_grad():
                self.element_embedding.weight.copy_(initial)
        self.register_buffer(
            "element_stoichiometry",
            torch.tensor(config.neutral_stoichiometry),
        )
        self.layer_edge_networks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(edge_feature_dim, config.edge_hidden_dim),
                nn.SiLU(),
                nn.Linear(config.edge_hidden_dim, config.charge_channels),
            )
            for _ in range(self.num_layers)
        )
        self.layer_residual_weights = nn.Parameter(
            torch.full(
                (self.num_layers, config.charge_channels),
                float(config.initial_residual_weight),
            )
        )
        if config.zero_init_transfer:
            for network in self.layer_edge_networks:
                output = network[-1]
                assert isinstance(output, nn.Linear)
                nn.init.zeros_(output.weight)
                nn.init.zeros_(output.bias)
        dtype = torch.float32 if precision == "float32" else torch.float64
        self.to(dtype=dtype)

    @staticmethod
    def graph_sums(
        values: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int | None = None,
    ) -> torch.Tensor:
        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        result = values.new_zeros((num_graphs, values.shape[-1]))
        result.index_add_(0, batch, values)
        return result

    def neutral_element_table(self) -> torch.Tensor:
        """Project element charges onto the configured neutral stoichiometry."""
        raw = self.element_embedding.weight
        counts = self.element_stoichiometry.to(device=raw.device, dtype=raw.dtype)
        residual = (counts.unsqueeze(-1) * raw).sum(dim=0, keepdim=True)
        norm = torch.dot(counts, counts)
        return raw - counts.unsqueeze(-1) * residual / norm

    def initial_charge(
        self,
        atom_types: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if atom_types.ndim != 1 or tuple(batch.shape) != tuple(atom_types.shape):
            raise ElectrostaticsError("atom_types and batch must both have shape [N]")
        if atom_types.numel() and (
            int(atom_types.min()) < 0
            or int(atom_types.max()) >= self.num_atom_types
        ):
            raise ElectrostaticsError("atom type index is outside the configured table")
        table = self.neutral_element_table()
        charge = table[atom_types]
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        graph_sum = self.graph_sums(charge, batch, num_graphs)
        counts = torch.bincount(batch, minlength=num_graphs).to(charge.dtype)
        charge = charge - graph_sum[batch] / counts[batch].unsqueeze(-1)
        return table, charge

    @staticmethod
    def conservative_delta(
        transfer: torch.Tensor,
        edge_index: torch.Tensor,
        num_atoms: int,
    ) -> torch.Tensor:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ElectrostaticsError("edge_index must have shape [2, E]")
        if transfer.ndim != 2 or transfer.shape[0] != edge_index.shape[1]:
            raise ElectrostaticsError(
                "edge transfer must have one row per directed edge"
            )
        source, target = edge_index
        delta = transfer.new_zeros((num_atoms, transfer.shape[-1]))
        delta.index_add_(0, source, transfer)
        delta.index_add_(0, target, -transfer)
        return delta

    def forward(
        self,
        *,
        atom_types: torch.Tensor,
        batch: torch.Tensor,
        layer_edge_indices: Sequence[torch.Tensor],
        layer_edge_states: Sequence[torch.Tensor],
    ) -> LayerwiseChargeResult:
        if len(layer_edge_indices) != self.num_layers:
            raise ElectrostaticsError(
                f"expected {self.num_layers} layer edge-index tensors, "
                f"got {len(layer_edge_indices)}"
            )
        if len(layer_edge_states) != self.num_layers:
            raise ElectrostaticsError(
                f"expected {self.num_layers} layer edge states, "
                f"got {len(layer_edge_states)}"
            )
        table, initial = self.initial_charge(atom_types, batch)
        charge = initial
        raw_transfers: list[torch.Tensor] = []
        weighted_transfers: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        charge_layers = [charge]
        for index, (edge_index, edge_state, network) in enumerate(
            zip(
                layer_edge_indices,
                layer_edge_states,
                self.layer_edge_networks,
            )
        ):
            if edge_state.ndim != 2 or edge_state.shape[0] != edge_index.shape[1]:
                raise ElectrostaticsError(
                    f"layer {index} edge state is incompatible with its edge index"
                )
            raw = network(edge_state)
            weighted = raw * self.layer_residual_weights[index]
            delta = self.conservative_delta(
                weighted,
                edge_index,
                atom_types.shape[0],
            )
            charge = charge + delta
            raw_transfers.append(raw)
            weighted_transfers.append(weighted)
            deltas.append(delta)
            charge_layers.append(charge)

        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        total_delta = charge - initial
        return LayerwiseChargeResult(
            element_charge_table=table,
            initial_charge=initial,
            raw_edge_transfers=tuple(raw_transfers),
            weighted_edge_transfers=tuple(weighted_transfers),
            layer_charge_deltas=torch.stack(deltas),
            charge_layers=torch.stack(charge_layers),
            total_charge=charge,
            initial_graph_sum=self.graph_sums(initial, batch, num_graphs),
            transfer_graph_sum=self.graph_sums(total_delta, batch, num_graphs),
            total_graph_sum=self.graph_sums(charge, batch, num_graphs),
        )


class NodeMLPEwaldSource(nn.Module):
    """Map final atom features to graph-neutral latent Ewald sources."""

    def __init__(
        self,
        *,
        config: EwaldConfig,
        atom_feature_dim: int,
        precision: Precision,
    ) -> None:
        super().__init__()
        if config.source_mode != "node_mlp":
            raise ValueError("NodeMLPEwaldSource requires source_mode='node_mlp'")
        if atom_feature_dim <= 0:
            raise ValueError("atom_feature_dim must be positive")
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(atom_feature_dim, config.source_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.source_hidden_dim, config.source_dim),
        )
        if config.source_zero_init:
            output = self.network[-1]
            assert isinstance(output, nn.Linear)
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
        dtype = torch.float32 if precision == "float32" else torch.float64
        self.to(dtype=dtype)

    def forward(
        self,
        *,
        atom_features: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if atom_features.ndim != 2:
            raise ElectrostaticsError("atom_features must have shape [N, hidden_dim]")
        if batch.ndim != 1 or batch.shape[0] != atom_features.shape[0]:
            raise ElectrostaticsError("batch must have shape [N]")
        raw_source = self.network(atom_features)
        if raw_source.shape[0] == 0:
            return raw_source
        num_graphs = int(batch.max().item()) + 1
        graph_sum = LayerwiseEdgeChargeTransfer.graph_sums(
            raw_source,
            batch,
            num_graphs,
        )
        counts = torch.bincount(batch, minlength=num_graphs).to(raw_source.dtype)
        if bool((counts == 0).any()):
            raise ElectrostaticsError("batch graph indices must be contiguous")
        return raw_source - graph_sum[batch] / counts[batch].unsqueeze(-1)


@dataclass(frozen=True)
class NodeEwaldMultipoleResult:
    """Node-feature source moments beyond the scalar Ewald charge.

    Dipoles use Cartesian ``(x, y, z)`` components. Quadrupoles store the
    symmetric tensor as ``(xx, yy, zz, xy, xz, yz)``.
    """

    dipole: torch.Tensor
    quadrupole: torch.Tensor | None


class NodeEwaldMultipoleSource(nn.Module):
    """Predict source dipoles and quadrupoles from final atom features.

    For ``source_multipole_order=1``, the output has three dipole components
    per source channel.  For order 2, it has nine components: three dipoles
    followed by six symmetric-quadrupole components.
    """

    def __init__(
        self,
        *,
        config: EwaldConfig,
        atom_feature_dim: int,
        precision: Precision,
    ) -> None:
        super().__init__()
        if config.source_multipole_order not in (1, 2):
            raise ValueError(
                "NodeEwaldMultipoleSource requires source_multipole_order 1 or 2"
            )
        if atom_feature_dim <= 0:
            raise ValueError("atom_feature_dim must be positive")
        self.config = config
        components_per_channel = 3 if config.source_multipole_order == 1 else 9
        self.network = nn.Sequential(
            nn.Linear(atom_feature_dim, config.source_hidden_dim),
            nn.SiLU(),
            nn.Linear(
                config.source_hidden_dim,
                config.source_dim * components_per_channel,
            ),
        )
        if config.source_zero_init:
            output = self.network[-1]
            assert isinstance(output, nn.Linear)
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
        dtype = torch.float32 if precision == "float32" else torch.float64
        self.to(dtype=dtype)

    def forward(self, atom_features: torch.Tensor) -> NodeEwaldMultipoleResult:
        if atom_features.ndim != 2:
            raise ElectrostaticsError("atom_features must have shape [N, hidden_dim]")
        count = atom_features.shape[0]
        raw = self.network(atom_features).reshape(
            count,
            self.config.source_dim,
            3 if self.config.source_multipole_order == 1 else 9,
        )
        dipole = raw[..., :3]
        quadrupole = None if self.config.source_multipole_order == 1 else raw[..., 3:]
        return NodeEwaldMultipoleResult(
            dipole=dipole,
            quadrupole=quadrupole,
        )


@dataclass(frozen=True)
class OnePassInductionResult:
    """One-pass induced sources evaluated from the permanent-source field."""

    kappa: torch.Tensor
    alpha: torch.Tensor | None
    charge_lagrange_multiplier: torch.Tensor
    induced_charge: torch.Tensor
    induced_dipole: torch.Tensor | None
    induced_charge_graph_sum: torch.Tensor


class OnePassInduction(nn.Module):
    """Predict positive scalar susceptibilities and induce sources once."""

    def __init__(
        self,
        *,
        config: InductionConfig,
        atom_feature_dim: int,
        precision: Precision,
    ) -> None:
        super().__init__()
        if not config.enabled:
            raise ValueError("OnePassInduction requires induction.enabled=true")
        if atom_feature_dim <= 0:
            raise ValueError("atom_feature_dim must be positive")
        self.config = config
        self.kappa_network = self._response_network(
            atom_feature_dim,
            config.hidden_dim,
            config.initial_kappa,
        )
        self.alpha_network: nn.Sequential | None = None
        if config.order == 1:
            self.alpha_network = self._response_network(
                atom_feature_dim,
                config.hidden_dim,
                config.initial_alpha,
            )
        dtype = torch.float32 if precision == "float32" else torch.float64
        self.to(dtype=dtype)

    @staticmethod
    def _response_network(
        input_dim: int,
        hidden_dim: int,
        initial_value: float,
    ) -> nn.Sequential:
        network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        output = network[-1]
        assert isinstance(output, nn.Linear)
        inverse_softplus = math.log(math.expm1(float(initial_value)))
        nn.init.zeros_(output.weight)
        nn.init.constant_(output.bias, inverse_softplus)
        return network

    def forward(
        self,
        *,
        atom_features: torch.Tensor,
        batch: torch.Tensor,
        fields: ElectrostaticFields,
    ) -> OnePassInductionResult:
        if atom_features.ndim != 2:
            raise ElectrostaticsError("atom_features must have shape [N, hidden_dim]")
        if batch.ndim != 1 or batch.shape[0] != atom_features.shape[0]:
            raise ElectrostaticsError("batch must have shape [N]")
        potential = fields.validate(
            count=atom_features.shape[0],
            dtype=atom_features.dtype,
            device=atom_features.device,
            name="induction_fields",
        )
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        kappa = F.softplus(self.kappa_network(atom_features))
        kappa_sum = LayerwiseEdgeChargeTransfer.graph_sums(
            kappa,
            batch,
            num_graphs,
        )
        weighted_potential_sum = LayerwiseEdgeChargeTransfer.graph_sums(
            kappa * potential.unsqueeze(-1),
            batch,
            num_graphs,
        )
        lagrange_multiplier = weighted_potential_sum / kappa_sum
        induced_charge = -kappa * (
            potential.unsqueeze(-1) - lagrange_multiplier[batch]
        )
        induced_charge_graph_sum = LayerwiseEdgeChargeTransfer.graph_sums(
            induced_charge,
            batch,
            num_graphs,
        )

        alpha = None
        induced_dipole = None
        if self.alpha_network is not None:
            alpha = F.softplus(self.alpha_network(atom_features))
            induced_dipole = (
                alpha.unsqueeze(-1) * fields.electric_field.unsqueeze(1)
            )
        return OnePassInductionResult(
            kappa=kappa,
            alpha=alpha,
            charge_lagrange_multiplier=lagrange_multiplier,
            induced_charge=induced_charge,
            induced_dipole=induced_dipole,
            induced_charge_graph_sum=induced_charge_graph_sum,
        )


@dataclass(frozen=True)
class EwaldFieldResult:
    """Ewald fields, channel-resolved values, and graph energies."""

    fields: ElectrostaticFields
    potential_by_channel: torch.Tensor
    electric_field_by_channel: torch.Tensor
    field_gradient_by_channel: torch.Tensor
    energy_by_graph: torch.Tensor | None
    charge_graph_sum: torch.Tensor
    screening_kappa: torch.Tensor


class ReciprocalEwald(nn.Module):
    """Differentiable reciprocal-space Ewald potential for periodic graphs."""

    def __init__(self, config: EwaldConfig, *, precision: Precision) -> None:
        super().__init__()
        if config.exponent != 1:
            raise ValueError("ReciprocalEwald currently supports exponent=1")
        self.config = config
        maximum = float(config.learnable_screening_kappa_max_inv_A)
        initial = float(config.screening_kappa_inv_A)
        if maximum > 0.0:
            if initial > maximum:
                raise ValueError(
                    "initial screening kappa cannot exceed its learnable maximum"
                )
            ratio = min(max(initial / maximum, 1e-8), 1.0 - 1e-8)
            logit = math.log(ratio / (1.0 - ratio))
            self.screening_kappa_logit = nn.Parameter(torch.tensor(logit))
        else:
            self.register_parameter("screening_kappa_logit", None)
        self.register_buffer("fixed_screening_kappa", torch.tensor(initial))
        dtype = torch.float32 if precision == "float32" else torch.float64
        self.to(dtype=dtype)

    def screening_kappa(self, like: torch.Tensor) -> torch.Tensor:
        maximum = float(self.config.learnable_screening_kappa_max_inv_A)
        if self.screening_kappa_logit is not None:
            return maximum * torch.sigmoid(
                self.screening_kappa_logit.to(device=like.device, dtype=like.dtype)
            )
        return self.fixed_screening_kappa.to(device=like.device, dtype=like.dtype)

    def _single_graph_fields(
        self,
        *,
        source_positions: torch.Tensor,
        query_positions: torch.Tensor,
        charge: torch.Tensor,
        dipole: torch.Tensor | None,
        quadrupole: torch.Tensor | None,
        lattice: torch.Tensor,
        remove_self_interaction: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if float(torch.abs(torch.linalg.det(lattice)).detach().cpu()) <= 1e-8:
            raise ElectrostaticsError("Ewald requires a full-rank periodic lattice")
        reciprocal = 2.0 * torch.pi * torch.linalg.inv(lattice).T
        lengths = torch.linalg.vector_norm(lattice, dim=1)
        bounds = [
            max(1, int(value.detach().cpu().item() / self.config.grid_spacing_A))
            for value in lengths
        ]
        axes = [
            torch.arange(-bound, bound + 1, device=lattice.device)
            for bound in bounds
        ]
        nvec = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        nvec = nvec.reshape(-1, 3).to(dtype=lattice.dtype)
        kvec = nvec @ reciprocal
        k_squared = kvec.square().sum(dim=1)
        cutoff = (2.0 * torch.pi / self.config.grid_spacing_A) ** 2
        keep = (k_squared > 0.0) & (k_squared <= cutoff)
        nvec = nvec[keep]
        kvec = kvec[keep]
        k_squared = k_squared[keep]
        if k_squared.numel() == 0:
            count = query_positions.shape[0]
            channels = charge.shape[1]
            return (
                query_positions.new_zeros((count, channels)),
                query_positions.new_zeros((count, channels, 3)),
                query_positions.new_zeros((count, channels, 6)),
            )

        nonzero = (nvec != 0).to(torch.int64)
        first_nonzero = torch.argmax(nonzero, dim=1)
        sign = torch.gather(nvec, 1, first_nonzero.unsqueeze(1)).squeeze(1)
        hemisphere = sign > 0
        kvec = kvec[hemisphere]
        k_squared = k_squared[hemisphere]

        source_phase = torch.exp(1j * (source_positions @ kvec.T))
        query_phase = torch.exp(1j * (query_positions @ kvec.T))
        source_amplitude = charge.unsqueeze(2).to(dtype=source_phase.dtype)
        dipole_k = None
        if dipole is not None:
            dipole_k = torch.einsum("nca,ma->ncm", dipole, kvec)
            source_amplitude = source_amplitude + 1j * dipole_k
        quadrupole_k = None
        if quadrupole is not None:
            k_products = torch.stack(
                [
                    kvec[:, 0].square(),
                    kvec[:, 1].square(),
                    kvec[:, 2].square(),
                    2.0 * kvec[:, 0] * kvec[:, 1],
                    2.0 * kvec[:, 0] * kvec[:, 2],
                    2.0 * kvec[:, 1] * kvec[:, 2],
                ],
                dim=-1,
            )
            quadrupole_k = torch.einsum(
                "ncs,ms->ncm",
                quadrupole,
                k_products,
            )
            source_amplitude = source_amplitude - 0.5 * quadrupole_k
        structure = (
            source_amplitude * source_phase.unsqueeze(1)
        ).sum(dim=0)
        kappa = self.screening_kappa(k_squared)
        kernel = torch.exp(
            -0.5 * self.config.gaussian_width_A**2 * k_squared
        ) / (k_squared + kappa.square())
        volume = torch.abs(torch.linalg.det(lattice))
        weight = 4.0 * kernel / volume
        phase_product = query_phase.unsqueeze(1) * torch.conj(structure).unsqueeze(0)
        real_part = torch.real(phase_product)
        imaginary_part = torch.imag(phase_product)
        potential = torch.einsum("ncm,m->nc", real_part, weight)
        electric = torch.einsum(
            "ncm,m,ma->nca",
            imaginary_part,
            weight,
            kvec,
        )
        tensor = torch.einsum(
            "ncm,m,ma,mb->ncab",
            real_part,
            weight,
            kvec,
            kvec,
        )
        gradient = torch.stack(
            [
                tensor[..., 0, 0],
                tensor[..., 1, 1],
                tensor[..., 2, 2],
                tensor[..., 0, 1],
                tensor[..., 0, 2],
                tensor[..., 1, 2],
            ],
            dim=-1,
        )
        if remove_self_interaction and self.config.remove_self_interaction:
            if query_positions.shape[0] != source_positions.shape[0]:
                raise ElectrostaticsError(
                    "self-interaction removal requires source-position queries"
                )
            self_potential = 2.0 / (
                self.config.gaussian_width_A * (2.0 * torch.pi) ** 1.5
            )
            potential = potential - charge * self_potential
            self_gradient = charge * (
                self_potential / (3.0 * self.config.gaussian_width_A**2)
            )
            gradient[..., :3] = gradient[..., :3] - self_gradient.unsqueeze(-1)
            if dipole_k is not None:
                dipole_self_electric = torch.einsum(
                    "ncm,m,ma->nca",
                    -dipole_k,
                    weight,
                    kvec,
                )
                electric = electric - dipole_self_electric
            if quadrupole_k is not None:
                quadrupole_self_scalar = -0.5 * quadrupole_k
                quadrupole_self_potential = torch.einsum(
                    "ncm,m->nc",
                    quadrupole_self_scalar,
                    weight,
                )
                potential = potential - quadrupole_self_potential
                quadrupole_self_tensor = torch.einsum(
                    "ncm,m,ma,mb->ncab",
                    quadrupole_self_scalar,
                    weight,
                    kvec,
                    kvec,
                )
                quadrupole_self_gradient = torch.stack(
                    [
                        quadrupole_self_tensor[..., 0, 0],
                        quadrupole_self_tensor[..., 1, 1],
                        quadrupole_self_tensor[..., 2, 2],
                        quadrupole_self_tensor[..., 0, 1],
                        quadrupole_self_tensor[..., 0, 2],
                        quadrupole_self_tensor[..., 1, 2],
                    ],
                    dim=-1,
                )
                gradient = gradient - quadrupole_self_gradient
        return potential, electric, gradient

    def forward(
        self,
        *,
        positions: torch.Tensor,
        lattice: torch.Tensor,
        batch: torch.Tensor,
        charge: torch.Tensor,
        dipole: torch.Tensor | None = None,
        quadrupole: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        query_batch: torch.Tensor | None = None,
        remove_query_self_interaction: bool | None = None,
        source_multipole_order: int | None = None,
    ) -> EwaldFieldResult:
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ElectrostaticsError("positions must have shape [N, 3]")
        if charge.ndim == 1:
            charge = charge.unsqueeze(-1)
        if charge.ndim != 2 or charge.shape[0] != positions.shape[0]:
            raise ElectrostaticsError("charge must have shape [N, channels]")
        if charge.shape[1] != self.config.source_dim:
            raise ElectrostaticsError(
                f"charge must have {self.config.source_dim} channels"
            )
        expected_dipole = (positions.shape[0], self.config.source_dim, 3)
        expected_quadrupole = (positions.shape[0], self.config.source_dim, 6)
        if dipole is not None and tuple(dipole.shape) != expected_dipole:
            raise ElectrostaticsError(
                f"dipole must have shape {expected_dipole}, got {tuple(dipole.shape)}"
            )
        if quadrupole is not None and tuple(quadrupole.shape) != expected_quadrupole:
            raise ElectrostaticsError(
                "quadrupole must have shape "
                f"{expected_quadrupole}, got {tuple(quadrupole.shape)}"
            )
        order = (
            self.config.source_multipole_order
            if source_multipole_order is None
            else source_multipole_order
        )
        if isinstance(order, bool) or order not in (0, 1, 2):
            raise ElectrostaticsError("source_multipole_order must be 0, 1, or 2")
        if order == 0 and (dipole is not None or quadrupole is not None):
            raise ElectrostaticsError(
                "source_multipole_order=0 does not accept dipole or quadrupole"
            )
        if order >= 1 and dipole is None:
            raise ElectrostaticsError(
                "positive source_multipole_order requires dipole sources"
            )
        if order < 2 and quadrupole is not None:
            raise ElectrostaticsError(
                "quadrupole sources require source_multipole_order=2"
            )
        if order == 2 and quadrupole is None:
            raise ElectrostaticsError(
                "source_multipole_order=2 requires quadrupole sources"
            )
        for name, source in (("dipole", dipole), ("quadrupole", quadrupole)):
            if source is not None and (
                source.dtype != charge.dtype or source.device != charge.device
            ):
                raise ElectrostaticsError(
                    f"{name} must match charge dtype and device"
                )
        lattice = lattice.reshape(-1, 3, 3)
        source_queries = query_positions is None
        if query_positions is None:
            query_positions = positions
            query_batch = batch
        elif query_batch is None:
            if lattice.shape[0] != 1:
                raise ElectrostaticsError(
                    "query_batch is required for a multi-graph lattice batch"
                )
            query_batch = torch.zeros(
                query_positions.shape[0],
                device=query_positions.device,
                dtype=torch.long,
            )
        assert query_batch is not None
        if remove_query_self_interaction is None:
            remove_query_self_interaction = source_queries
        if remove_query_self_interaction and not source_queries:
            raise ElectrostaticsError(
                "self-interaction removal is only defined for source queries"
            )

        query_count = query_positions.shape[0]
        channels = charge.shape[1]
        potential_by_channel = query_positions.new_zeros((query_count, channels))
        electric_by_channel = query_positions.new_zeros(
            (query_count, channels, 3)
        )
        gradient_by_channel = query_positions.new_zeros(
            (query_count, channels, 6)
        )
        num_graphs = lattice.shape[0]
        for graph_index in range(num_graphs):
            source_mask = batch == graph_index
            query_mask = query_batch == graph_index
            if not bool(source_mask.any()):
                raise ElectrostaticsError(
                    f"graph {graph_index} has no Ewald charge sources"
                )
            potential, electric, gradient = self._single_graph_fields(
                source_positions=positions[source_mask],
                query_positions=query_positions[query_mask],
                charge=charge[source_mask],
                dipole=None if dipole is None else dipole[source_mask],
                quadrupole=(
                    None if quadrupole is None else quadrupole[source_mask]
                ),
                lattice=lattice[graph_index],
                remove_self_interaction=bool(remove_query_self_interaction),
            )
            potential_by_channel[query_mask] = potential
            electric_by_channel[query_mask] = electric
            gradient_by_channel[query_mask] = gradient

        if self.config.external_field is not None:
            direction = self.config.external_field_direction
            strength = float(self.config.external_field)
            potential_by_channel = potential_by_channel - (
                strength * query_positions[:, direction, None]
            )
            electric_by_channel[:, :, direction] += strength
        if not self.config.compute_electric_field:
            electric_by_channel.zero_()
            gradient_by_channel.zero_()

        potential = potential_by_channel.sum(dim=1)
        electric = electric_by_channel.sum(dim=1)
        gradient = gradient_by_channel.sum(dim=1)
        energy_by_graph = None
        if source_queries:
            energy_terms = charge * potential_by_channel
            if dipole is not None:
                energy_terms = energy_terms - (
                    dipole * electric_by_channel
                ).sum(dim=-1)
            if quadrupole is not None:
                quadrupole_gradient = (
                    quadrupole[..., :3] * gradient_by_channel[..., :3]
                ).sum(dim=-1)
                quadrupole_gradient = quadrupole_gradient + 2.0 * (
                    quadrupole[..., 3:] * gradient_by_channel[..., 3:]
                ).sum(dim=-1)
                energy_terms = energy_terms - 0.5 * quadrupole_gradient
            per_atom_energy = 0.5 * energy_terms.sum(dim=1)
            energy_by_graph = per_atom_energy.new_zeros((num_graphs,))
            energy_by_graph.index_add_(0, batch, per_atom_energy)
            if self.config.charge_neutral_penalty is not None:
                graph_charge = LayerwiseEdgeChargeTransfer.graph_sums(
                    charge,
                    batch,
                    num_graphs,
                )
                energy_by_graph = energy_by_graph + float(
                    self.config.charge_neutral_penalty
                ) * graph_charge.square().mean(dim=1)
        charge_graph_sum = LayerwiseEdgeChargeTransfer.graph_sums(
            charge,
            batch,
            num_graphs,
        )
        return EwaldFieldResult(
            fields=ElectrostaticFields(
                potential=potential,
                electric_field=electric,
                field_gradient=gradient,
            ),
            potential_by_channel=potential_by_channel,
            electric_field_by_channel=electric_by_channel,
            field_gradient_by_channel=gradient_by_channel,
            energy_by_graph=energy_by_graph,
            charge_graph_sum=charge_graph_sum,
            screening_kappa=self.screening_kappa(charge),
        )
