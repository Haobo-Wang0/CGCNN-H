"""CGCNN-H for Wannier Hamiltonian and position-operator matrix elements.

ModelConfig selects the short-range backbone's readouts and electrostatic terms.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .batch_contract import model_inputs_from_graph
from .cell_correction import (
    CellCorrectionResult,
    formula_unit_volume_features,
)
from .config import ModelConfig
from .electrostatics import (
    LayerwiseChargeSummary,
    LayerwiseEdgeChargeTransfer,
    NodeEwaldMultipoleResult,
    NodeEwaldMultipoleSource,
    NodeMLPEwaldSource,
    OnePassInduction,
    OnePassInductionResult,
    ReciprocalEwald,
)
from .response import (
    ElectrostaticFields,
    MultipoleResponse,
    MultipoleResponseResult,
)
from .rmn import RmnHead, RmnOutput
from .v3_backbone import V3Backbone, V3CGConv, gaussian_expansion


DIAGONAL_SLOTS = (0, 5, 10, 15)


def quintic_distance_envelope(
    distance: torch.Tensor,
    start: float,
    cutoff: float,
) -> torch.Tensor:
    """C2-continuous gate used by the V3 short-range message path."""
    if not cutoff > start:
        raise ValueError("quintic envelope cutoff must exceed start")
    t = ((distance - start) / (cutoff - start)).clamp(0.0, 1.0)
    smooth = 6.0 * t.pow(5) - 15.0 * t.pow(4) + 10.0 * t.pow(3)
    return torch.where(
        distance <= start,
        torch.ones_like(distance),
        torch.where(distance >= cutoff, torch.zeros_like(distance), 1.0 - smooth),
    )


def distance_message_gate(
    distance: torch.Tensor,
    *,
    mode: str,
    exp_sigma: float,
    exp_power: float,
    envelope_start: float | None = None,
    envelope_cutoff: float | None = None,
) -> torch.Tensor:
    """Return the V3-configured scalar gate for each message edge."""
    if mode == "exponential":
        return torch.exp(-0.5 * (distance / exp_sigma).pow(exp_power))
    if mode == "quintic":
        if envelope_start is None or envelope_cutoff is None:
            raise ValueError("quintic envelope requires start and cutoff")
        return quintic_distance_envelope(distance, envelope_start, envelope_cutoff)
    raise ValueError(f"unknown distance message gate: {mode!r}")


class _V3ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP used by the V3 output heads."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.norm(x)
        update = F.silu(self.fc1(update))
        update = self.fc2(update)
        return x + update


class ModelForwardError(ValueError):
    """Raised when the direct full-MP forward produces invalid output."""


@dataclass(frozen=True)
class WannierModelOutput:
    """Prediction contract consumed by the current training loss."""

    onsite_pred: torch.Tensor
    hopping_pred: torch.Tensor
    atom_features: torch.Tensor
    hopping_features: torch.Tensor | None = None
    hopping_reverse_features: torch.Tensor | None = None
    response: MultipoleResponseResult | None = None
    charge_transfer: object | None = None
    induction: OnePassInductionResult | None = None
    ewald_source: torch.Tensor | None = None
    ewald_source_multipoles: NodeEwaldMultipoleResult | None = None
    pre_induction_electrostatics: object | None = None
    electrostatics: object | None = None
    hopping_electrostatics: object | None = None
    rmn: RmnOutput | None = None
    cell_correction: CellCorrectionResult | None = None
    layer_edge_indices: tuple[torch.Tensor, ...] = ()
    layer_edge_states: tuple[torch.Tensor, ...] = ()

    def validate(
        self,
        *,
        num_nodes: int,
        num_hr_edges: int,
        target_slots: int,
    ) -> None:
        expected_onsite = (num_nodes, target_slots)
        expected_hopping = (num_hr_edges, target_slots)
        if tuple(self.onsite_pred.shape) != expected_onsite:
            raise ModelForwardError(
                f"onsite_pred must have shape {expected_onsite}, "
                f"got {tuple(self.onsite_pred.shape)}"
            )
        if tuple(self.hopping_pred.shape) != expected_hopping:
            raise ModelForwardError(
                f"hopping_pred must have shape {expected_hopping}, "
                f"got {tuple(self.hopping_pred.shape)}"
            )
        if self.atom_features.ndim != 2 or self.atom_features.shape[0] != num_nodes:
            raise ModelForwardError(
                "atom_features must have shape [num_nodes, hidden_dim]"
            )
        if self.hopping_features is not None and (
            self.hopping_features.ndim != 2
            or self.hopping_features.shape[0] != num_hr_edges
        ):
            raise ModelForwardError(
                "hopping_features must have shape [num_hr_edges, feature_dim]"
            )
        if self.hopping_reverse_features is not None and (
            self.hopping_reverse_features.ndim != 2
            or self.hopping_reverse_features.shape[0] != num_hr_edges
        ):
            raise ModelForwardError(
                "hopping_reverse_features must have shape [num_hr_edges, feature_dim]"
            )
        if self.response is not None:
            if tuple(self.response.onsite_delta.shape) != expected_onsite:
                raise ModelForwardError(
                    "response onsite_delta must have shape "
                    f"{expected_onsite}, got {tuple(self.response.onsite_delta.shape)}"
                )
            if (
                self.response.hopping_delta is not None
                and tuple(self.response.hopping_delta.shape) != expected_hopping
            ):
                raise ModelForwardError(
                    "response hopping_delta must have shape "
                    f"{expected_hopping}, got "
                    f"{tuple(self.response.hopping_delta.shape)}"
                )
        if self.rmn is not None:
            self.rmn.validate(
                num_nodes=num_nodes,
                num_hr_edges=num_hr_edges,
                target_slots=target_slots,
            )
        if self.induction is not None:
            expected_scalar = (num_nodes, 1)
            if tuple(self.induction.kappa.shape) != expected_scalar:
                raise ModelForwardError(
                    f"induction.kappa must have shape {expected_scalar}"
                )
            if self.induction.alpha is not None and tuple(
                self.induction.alpha.shape
            ) != expected_scalar:
                raise ModelForwardError(
                    f"induction.alpha must have shape {expected_scalar}"
                )
            if tuple(self.induction.induced_charge.shape) != expected_scalar:
                raise ModelForwardError(
                    f"induction.induced_charge must have shape {expected_scalar}"
                )
            if self.induction.induced_dipole is not None and tuple(
                self.induction.induced_dipole.shape
            ) != (num_nodes, 1, 3):
                raise ModelForwardError(
                    "induction.induced_dipole must have shape [num_nodes, 1, 3]"
                )
            if (self.induction.alpha is None) != (
                self.induction.induced_dipole is None
            ):
                raise ModelForwardError(
                    "induction.alpha and induced_dipole must be enabled together"
                )
            graph_tensors = {
                "charge_lagrange_multiplier": (
                    self.induction.charge_lagrange_multiplier
                ),
                "induced_charge_graph_sum": (
                    self.induction.induced_charge_graph_sum
                ),
            }
            for name, tensor in graph_tensors.items():
                if tensor.ndim != 2 or tensor.shape[1] != 1:
                    raise ModelForwardError(
                        f"induction.{name} must have shape [num_graphs, 1]"
                    )
                if not bool(torch.isfinite(tensor).all()):
                    raise ModelForwardError(f"induction.{name} contains NaN or Inf")
            if graph_tensors["charge_lagrange_multiplier"].shape != (
                graph_tensors["induced_charge_graph_sum"].shape
            ):
                raise ModelForwardError(
                    "induction graph tensors must use the same num_graphs"
                )
        if self.ewald_source_multipoles is not None:
            dipole = self.ewald_source_multipoles.dipole
            quadrupole = self.ewald_source_multipoles.quadrupole
            if (
                dipole.ndim != 3
                or tuple(dipole.shape[:1]) != (num_nodes,)
                or dipole.shape[-1] != 3
            ):
                raise ModelForwardError(
                    "source dipole must have shape [num_nodes, source_dim, 3]"
                )
            if quadrupole is not None and (
                quadrupole.ndim != 3
                or tuple(quadrupole.shape[:1]) != (num_nodes,)
                or quadrupole.shape[-1] != 6
            ):
                raise ModelForwardError(
                    "source quadrupole must have shape [num_nodes, source_dim, 6]"
                )
        if self.cell_correction is not None and tuple(
            self.cell_correction.onsite_delta.shape
        ) != expected_onsite:
            raise ModelForwardError(
                f"cell correction must have shape {expected_onsite}"
            )

    def as_tuple(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.onsite_pred, self.hopping_pred


class CGCNNH(V3Backbone):
    """Crystal graph convolutional model for projected Wannier operators."""

    display_name = "CGCNN-H"

    def __init__(self, config: ModelConfig) -> None:
        self._validate_config(config)
        super().__init__(
            num_species=100,
            in_atom_fea_len=64,
            in_edge_fea_len=64,
            num_orbitals=4,
            gauss_stop=8.0,
            normalization="LayerNorm",
            atom_update_net="CGConv",
            num_spherical=4,
            num_layers=6,
            if_exp=True,
            exp_sigma=3.0,
            exp_power=2.0,
            use_ewald_les=True,
            ewald_source_dim=1,
            ewald_source_hidden_dim=64,
            ewald_dl=12.0,
            ewald_sigma=4.0,
            ewald_exponent=1,
            ewald_external_field=None,
            ewald_external_field_direction=0,
            ewald_charge_neutral_lambda=None,
            ewald_remove_self_interaction=True,
            ewald_feature_key="q",
            ewald_output_key="ewald_potential",
            ewald_aggregation_mode="sum",
            ewald_compute_field=True,
            ewald_source_species=None,
            ewald_use_prev_field=False,
            ewald_update_base_features=False,
            ewald_update_each_layer=False,
            ewald_apply_final_correction=True,
            ewald_final_onsite_delta_mode="scalar_no_response",
            ewald_ma_dipole_enabled=False,
            ewald_local_charge_channels=1,
            ewald_local_edge_transfer_hidden_dim=64,
            ewald_local_initial_element_charges=None,
            ewald_local_initial_residual_weight=1.0,
            ewald_local_zero_init=True,
        )
        self.config = config
        # V3 owns the short-range output heads and backbone modules.
        head_hidden_dim = config.backbone.output_head_hidden_dim
        self.node_lin_Re_new = nn.Sequential(
            nn.Linear(config.backbone.hidden_dim, head_hidden_dim),
            nn.SiLU(),
            _V3ResidualMLPBlock(head_hidden_dim),
            nn.Linear(head_hidden_dim, config.num_orbitals**2),
        )
        # HR hopping uses endpoint features and HR geometry directly.  Its
        # edge set is not the evolving short-range MP edge state.
        hopping_input_dim = (
            2 * config.backbone.hidden_dim + 2 * config.backbone.radial_basis_dim
        )
        self.edge_lin_Re_new = nn.Sequential(
            nn.Linear(hopping_input_dim, head_hidden_dim),
            nn.SiLU(),
            _V3ResidualMLPBlock(head_hidden_dim),
            nn.Linear(head_hidden_dim, config.num_orbitals**2),
        )
        # Configure the V3-owned convolution gates.
        for mp_layer in self.mp_layers:
            v3_conv = mp_layer.conv
            if not isinstance(v3_conv, V3CGConv):
                raise TypeError("V3 backbone must construct V3CGConv layers")
            v3_conv.distance_gate_mode = config.backbone.message_decay
            if config.backbone.message_decay == "quintic":
                v3_conv.distance_gate_start = float(
                    config.backbone.message_decay_start_A
                )
                v3_conv.distance_gate_cutoff = float(
                    config.backbone.message_decay_cutoff_A
                )
        # Consume either the legacy volume delta or full-cell volume per
        # MAPbI3 formula unit, and return a scalar onsite shift in eV.
        self.cell_head = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        if config.cell_correction.zero_init:
            nn.init.zeros_(self.cell_head[-1].weight)
            nn.init.zeros_(self.cell_head[-1].bias)
        # The first response stage is deliberately post-backbone: the MLP
        # reads only the final atom features, and the reciprocal Ewald field
        # is evaluated once before the onsite/cell corrections.  Keeping the
        # modules optional preserves the exact short-range checkpoint layout.
        self.node_ewald_source: NodeMLPEwaldSource | None = None
        self.node_ewald_multipoles: NodeEwaldMultipoleSource | None = None
        self.ewald: ReciprocalEwald | None = None
        self.charge_transfer: LayerwiseEdgeChargeTransfer | None = None
        retain_les_architecture = (
            config.ewald.enabled
            or config.charge_transfer.enabled
            or (
                config.multipole.enabled
                and config.multipole.response_order > 0
            )
            or config.induction.enabled
        )
        if config.charge_transfer.enabled:
            self.charge_transfer = LayerwiseEdgeChargeTransfer(
                config=config.charge_transfer,
                num_atom_types=config.num_atom_types,
                edge_feature_dim=config.backbone.radial_basis_dim,
                num_layers=config.backbone.num_layers,
                precision=config.precision,
            )
        if retain_les_architecture and config.ewald.source_mode == "node_mlp":
            self.node_ewald_source = NodeMLPEwaldSource(
                config=config.ewald,
                atom_feature_dim=config.backbone.hidden_dim,
                precision=config.precision,
            )
        if retain_les_architecture and config.ewald.source_multipole_order > 0:
            self.node_ewald_multipoles = NodeEwaldMultipoleSource(
                config=config.ewald,
                atom_feature_dim=config.backbone.hidden_dim,
                precision=config.precision,
            )
        if retain_les_architecture:
            self.ewald = ReciprocalEwald(
                config.ewald,
                precision=config.precision,
            )
        self.induction: OnePassInduction | None = None
        if config.induction.enabled:
            self.induction = OnePassInduction(
                config=config.induction,
                atom_feature_dim=config.backbone.hidden_dim,
                precision=config.precision,
            )
        self.multipole_response: MultipoleResponse | None = None
        if config.multipole.enabled and config.multipole.response_order > 0:
            first_hopping_layer = self.edge_lin_Re_new[0]
            if not isinstance(first_hopping_layer, nn.Linear):
                raise TypeError(
                    "target hopping head must begin with Linear for response features"
                )
            self.multipole_response = MultipoleResponse(
                config=config.multipole,
                atom_feature_dim=config.backbone.hidden_dim,
                hopping_feature_dim=first_hopping_layer.in_features,
                num_orbitals=config.num_orbitals,
                enforce_real_hamiltonian_symmetry=(
                    config.enforce_real_hamiltonian_symmetry
                ),
                precision=config.precision,
            )
        self.rmn_head: RmnHead | None = None
        if config.rmn.enabled:
            first_hopping_layer = self.edge_lin_Re_new[0]
            if not isinstance(first_hopping_layer, nn.Linear):
                raise TypeError(
                    "target hopping head must begin with Linear for rmn features"
                )
            self.rmn_head = RmnHead(
                atom_feature_dim=config.backbone.hidden_dim,
                edge_feature_dim=first_hopping_layer.in_features,
                num_orbitals=config.num_orbitals,
                hidden_dim=config.rmn.hidden_dim,
                normalization=config.rmn.normalization,
                zero_init=config.rmn.zero_init,
                enforce_real_symmetry=config.rmn.enforce_real_symmetry,
            )
        self.to(dtype=torch.float32)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ):
        """Load both nested legacy states and the flat top-level layout."""
        if any(
            key.startswith("hgnn.")
            or key.startswith("v3_charge_transfer.")
            for key in state_dict
        ):
            flat_state = OrderedDict()
            for key, value in state_dict.items():
                if key.startswith("hgnn."):
                    key = key[len("hgnn.") :]
                if key.startswith("v3_charge_transfer."):
                    key = "charge_transfer." + key[len("v3_charge_transfer.") :]
                if key.startswith("ewald_local_edge_charge."):
                    # Translate the target checkpoint's old HGNN namespace
                    # directly to the V3 CT module. V3 does not register the
                    # old duplicate head.
                    if self.charge_transfer is not None:
                        transfer_key = key[len("ewald_local_edge_charge.") :]
                        if transfer_key.startswith("layer_edge_nets."):
                            transfer_key = (
                                "layer_edge_networks."
                                + transfer_key[len("layer_edge_nets.") :]
                            )
                        flat_state["charge_transfer." + transfer_key] = value
                    continue
                flat_state[key] = value
            if self.ewald is not None:
                # The reciprocal module has no learned parameter in the
                # target checkpoint; its fixed screening buffer comes from
                # the active V3 config and should not make a legacy load fail.
                for key, value in self.ewald.state_dict().items():
                    flat_state.setdefault("ewald." + key, value)
            metadata = getattr(state_dict, "_metadata", None)
            if metadata is not None:
                flat_state._metadata = metadata
            state_dict = flat_state
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @staticmethod
    def _validate_config(config: ModelConfig) -> None:
        backbone = config.backbone
        expected = {
            "precision": (config.precision, "float32"),
            "hidden_dim": (backbone.hidden_dim, 64),
            "radial_basis_dim": (backbone.radial_basis_dim, 64),
            "num_layers": (backbone.num_layers, 6),
            "num_spherical": (backbone.num_spherical, 4),
            "num_orbitals": (config.num_orbitals, 4),
        }
        mismatches = [
            f"{name}={actual!r} (expected {wanted!r})"
            for name, (actual, wanted) in expected.items()
            if actual != wanted
        ]
        if mismatches:
            raise ValueError(
                "V3 target architecture requires: "
                + ", ".join(mismatches)
            )
        target_mismatches: list[str] = []
        if backbone.edge_schedule != "full_all_layers":
            target_mismatches.append(
                f"backbone.edge_schedule={backbone.edge_schedule!r} "
                "(expected 'full_all_layers')"
            )
        if backbone.message_decay not in ("exponential", "quintic"):
            target_mismatches.append(
                f"backbone.message_decay={backbone.message_decay!r} "
                "(expected 'exponential' or 'quintic')"
            )
        if backbone.message_decay == "exponential" and backbone.envelope_sigma_A != 3.0:
            target_mismatches.append(
                f"backbone.envelope_sigma_A={backbone.envelope_sigma_A!r} "
                "(expected 3.0)"
            )
        if backbone.message_decay == "exponential" and backbone.envelope_power != 2.0:
            target_mismatches.append(
                f"backbone.envelope_power={backbone.envelope_power!r} "
                "(expected 2.0)"
            )
        if backbone.message_decay == "quintic":
            if backbone.message_decay_start_A != 4.0:
                target_mismatches.append(
                    f"backbone.message_decay_start_A={backbone.message_decay_start_A!r} "
                    "(expected 4.0)"
                )
            if backbone.message_decay_cutoff_A != 5.0:
                target_mismatches.append(
                    f"backbone.message_decay_cutoff_A={backbone.message_decay_cutoff_A!r} "
                    "(expected 5.0)"
                )
        if config.cell_correction.feature_mode not in (
            "volume_delta_6p289", "volume_per_formula_unit"
        ):
            target_mismatches.append(
                f"cell_correction.feature_mode={config.cell_correction.feature_mode!r} "
                "(expected 'volume_delta_6p289' or 'volume_per_formula_unit')"
            )
        if config.cell_correction.feature_dim != 1:
            target_mismatches.append(
                f"cell_correction.feature_dim={config.cell_correction.feature_dim!r} "
                "(expected 1)"
            )
        if config.cell_correction.output_mode != "scalar":
            target_mismatches.append(
                f"cell_correction.output_mode={config.cell_correction.output_mode!r} "
                "(expected 'scalar')"
            )
        if config.cell_correction.hidden_dim != 64:
            target_mismatches.append(
                f"cell_correction.hidden_dim={config.cell_correction.hidden_dim!r} "
                "(expected 64)"
            )
        if target_mismatches:
            raise ValueError(
                "V3 only supports the layerwise full-MP target: "
                + ", ".join(target_mismatches)
            )
        if not config.cell_correction.enabled:
            raise ValueError("V3 requires the scalar volume cell correction")
        retain_les_architecture = (
            config.ewald.enabled
            or config.charge_transfer.enabled
            or (
                config.multipole.enabled
                and config.multipole.response_order > 0
            )
            or config.induction.enabled
        )
        if retain_les_architecture:
            expected_source_mode = (
                "charge_transfer"
                if config.charge_transfer.enabled
                else "node_mlp"
            )
            if config.ewald.source_mode != expected_source_mode:
                raise ValueError(
                    "V3 Ewald source mode must match charge_transfer.enabled: "
                    f"expected {expected_source_mode!r}, "
                    f"got {config.ewald.source_mode!r}"
                )
            if config.ewald.source_multipole_order not in (0, 1, 2):
                raise ValueError(
                    "V3 supports ewald.source_multipole_order=0, 1, or 2"
                )
            if config.ewald.final_onsite_mode != "scalar_no_response":
                raise ValueError(
                    "V3 response requires "
                    "ewald.final_onsite_mode='scalar_no_response'"
                )
        if config.multipole.enabled and config.multipole.response_order > 0:
            if not (
                config.multipole.onsite_enabled
                or config.multipole.hopping_enabled
            ):
                raise ValueError(
                    "V3 multipole response needs onsite or hopping response"
                )
            if not config.ewald.compute_electric_field:
                raise ValueError(
                    "V3 multipole response requires Ewald electric fields and "
                    "field gradients"
                )

    @property
    def target_slots(self) -> int:
        return self.config.target_slots

    def _onsite_head_input(
        self,
        atom_features: torch.Tensor,
        onsite_extra_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.onsite_extra_dim == 0:
            return atom_features
        if onsite_extra_features is None:
            onsite_extra_features = atom_features.new_zeros(
                (atom_features.shape[0], self.onsite_extra_dim)
            )
        if onsite_extra_features.shape != (
            atom_features.shape[0],
            self.onsite_extra_dim,
        ):
            raise ModelForwardError(
                "onsite_extra_features has an incompatible shape: "
                f"{tuple(onsite_extra_features.shape)}"
            )
        return torch.cat([atom_features, onsite_extra_features], dim=-1)

    def predict_onsite(
        self,
        atom_features: torch.Tensor,
        onsite_extra_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.node_lin_Re_new(
            self._onsite_head_input(atom_features, onsite_extra_features)
        )

    def _apply_no_response_onsite_baseline(
        self,
        onsite_pred: torch.Tensor,
        onsite_fields: ElectrostaticFields | None,
    ) -> torch.Tensor:
        """Apply the V3 ``onsite -= Phi`` term before learned response."""
        if not self.config.ewald.enabled or not self.config.ewald.apply_final_correction:
            return onsite_pred
        if self.config.ewald.final_onsite_mode != "scalar_no_response":
            raise ModelForwardError(
                "V3 supports final_onsite_mode='scalar_no_response'"
            )
        if onsite_fields is None:
            raise ModelForwardError(
                "onsite_fields are required for the scalar Ewald baseline"
            )
        potential = onsite_fields.validate(
            count=onsite_pred.shape[0],
            dtype=onsite_pred.dtype,
            device=onsite_pred.device,
            name="onsite_fields",
        )
        delta = torch.zeros_like(onsite_pred)
        delta[:, list(DIAGONAL_SLOTS)] = -potential.unsqueeze(-1)
        return onsite_pred + delta

    def forward(
        self,
        *,
        pos: torch.Tensor,
        atom_attr: torch.Tensor,
        lattice: torch.Tensor,
        batch: torch.Tensor,
        edge_index_hr: torch.Tensor,
        edge_atom_cell_hr: torch.Tensor,
        edge_index: torch.Tensor,
        edge_atom_cell: torch.Tensor,
        edge_index_virtual: torch.Tensor,
        edge_atom_cell_virtual: torch.Tensor,
        volume_delta_6p289: torch.Tensor,
    ) -> WannierModelOutput:
        lattice_b33 = self._view_lattice(lattice)
        atom_features = self.embed(atom_attr)
        edge_vector, edge_distance = self._edge_rij_pbc(
            pos, edge_index, edge_atom_cell, lattice_b33, batch
        )
        edge_distance_rbf = gaussian_expansion(
            edge_distance, 0.0, 8.0, self.distance_expansion_len
        )
        edge_distance_feature = self.dis_mlp_I(edge_distance_rbf)
        radius = edge_distance + 1e-8
        theta = torch.acos(torch.clamp(edge_vector[:, 2] / radius, -1.0, 1.0))
        phi = torch.atan2(edge_vector[:, 1], edge_vector[:, 0])
        edge_angle_feature = self.angle_mlp_I(self.sbf_basis(theta, phi))
        edge_features = self.fea0_downmlp(
            torch.cat([edge_distance_feature, edge_angle_feature], dim=-1)
        )
        # Keep the checkpoint-compatible pre-neighbor module available, but
        # skip standalone pre-neighbor aggregation in the V3 forward path.
        les_enabled = bool(self.config.ewald.enabled)
        charge_transfer = self.charge_transfer if les_enabled else None
        charge_element_table = None
        initial_charge = None
        charge = None
        if charge_transfer is not None:
            charge_element_table, charge = charge_transfer.initial_charge(
                atom_attr,
                batch,
            )
            initial_charge = charge
        for layer_index, mp_layer in enumerate(self.mp_layers):
            atom_features, edge_update = mp_layer(
                atom_features,
                edge_index,
                edge_features,
                batch,
                edge_distance,
            )
            edge_features = edge_features + edge_update
            if charge_transfer is not None:
                raw_transfer = charge_transfer.layer_edge_networks[layer_index](
                    edge_features
                )
                # CT has its own distance gate. Reuse the configured CGConv
                # envelope, but apply it to the signed transfer output rather
                # than to the persistent edge state.
                transfer_gate = self.mp_layers[layer_index].conv.distance_gate(
                    edge_distance
                )
                weighted_transfer = (
                    raw_transfer * transfer_gate.unsqueeze(-1)
                    * charge_transfer.layer_residual_weights[layer_index]
                )
                charge = charge + charge_transfer.conservative_delta(
                    weighted_transfer,
                    edge_index,
                    atom_features.shape[0],
                )

        onsite_pred = self.predict_onsite(atom_features)
        edge_vector_hr, edge_distance_hr = self._edge_rij_pbc(
            pos, edge_index_hr, edge_atom_cell_hr, lattice_b33, batch
        )
        edge_distance_rbf_hr = gaussian_expansion(
            edge_distance_hr, 0.0, self.gauss_stop, self.distance_expansion_len
        )
        edge_distance_feature_hr = self.dis_mlp_H(edge_distance_rbf_hr)
        radius_hr = edge_distance_hr + 1e-8
        theta_hr = torch.acos(
            torch.clamp(edge_vector_hr[:, 2] / radius_hr, -1.0, 1.0)
        )
        phi_hr = torch.atan2(edge_vector_hr[:, 1], edge_vector_hr[:, 0])
        edge_angle_feature_hr = self.angle_mlp_H(
            self.sbf_basis(theta_hr, phi_hr)
        )
        hopping_features = torch.cat(
            [
                atom_features[edge_index_hr[0]],
                atom_features[edge_index_hr[1]],
                edge_distance_feature_hr,
                edge_angle_feature_hr,
            ],
            dim=-1,
        )
        hopping_pred = self.edge_lin_Re_new(hopping_features)
        response_hopping_features = (
            hopping_features
            if les_enabled
            and self.multipole_response is not None
            and self.multipole_response.hopping_head is not None
            else None
        )

        charge_summary = None
        ewald_source = None
        ewald_source_multipoles = None
        induction_result = None
        pre_induction_ewald_result = None
        ewald_result = None
        hopping_ewald_result = None
        effective_source_order = self.config.ewald.source_multipole_order
        if charge_transfer is not None:
            assert charge is not None and initial_charge is not None
            num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
            initial_graph_sum = charge_transfer.graph_sums(
                initial_charge, batch, num_graphs
            )
            total_graph_sum = charge_transfer.graph_sums(charge, batch, num_graphs)
            charge_summary = LayerwiseChargeSummary(
                element_charge_table=charge_element_table,
                initial_charge=initial_charge,
                total_charge=charge,
                initial_graph_sum=initial_graph_sum,
                transfer_graph_sum=total_graph_sum - initial_graph_sum,
                total_graph_sum=total_graph_sum,
            )
            ewald_source = charge
        elif les_enabled and self.node_ewald_source is not None:
            ewald_source = self.node_ewald_source(
                atom_features=atom_features, batch=batch
            )
        if les_enabled and self.node_ewald_multipoles is not None:
            ewald_source_multipoles = self.node_ewald_multipoles(atom_features)

        if les_enabled and self.induction is not None:
            if self.ewald is None or ewald_source is None:
                raise ModelForwardError(
                    "one-pass induction requires an internal Ewald source"
                )
            pre_induction_ewald_result = self.ewald(
                positions=pos,
                lattice=lattice,
                batch=batch,
                charge=ewald_source,
                dipole=(
                    None
                    if ewald_source_multipoles is None
                    else ewald_source_multipoles.dipole
                ),
                quadrupole=(
                    None
                    if ewald_source_multipoles is None
                    else ewald_source_multipoles.quadrupole
                ),
                source_multipole_order=effective_source_order,
            )
            induction_result = self.induction(
                atom_features=atom_features,
                batch=batch,
                fields=pre_induction_ewald_result.fields,
            )
            ewald_source = ewald_source + induction_result.induced_charge
            if induction_result.induced_dipole is not None:
                permanent_dipole = (
                    None
                    if ewald_source_multipoles is None
                    else ewald_source_multipoles.dipole
                )
                induced_dipole = induction_result.induced_dipole
                total_dipole = (
                    induced_dipole
                    if permanent_dipole is None
                    else permanent_dipole + induced_dipole
                )
                ewald_source_multipoles = NodeEwaldMultipoleResult(
                    dipole=total_dipole,
                    quadrupole=(
                        None
                        if ewald_source_multipoles is None
                        else ewald_source_multipoles.quadrupole
                    ),
                )
            effective_source_order = max(
                effective_source_order, self.config.induction.order
            )

        if les_enabled and self.ewald is not None and ewald_source is not None:
            ewald_result = self.ewald(
                positions=pos,
                lattice=lattice,
                batch=batch,
                charge=ewald_source,
                dipole=(
                    None
                    if ewald_source_multipoles is None
                    else ewald_source_multipoles.dipole
                ),
                quadrupole=(
                    None
                    if ewald_source_multipoles is None
                    else ewald_source_multipoles.quadrupole
                ),
                source_multipole_order=effective_source_order,
            )

        onsite_fields = None if ewald_result is None else ewald_result.fields
        baseline_onsite = self._apply_no_response_onsite_baseline(
            onsite_pred, onsite_fields
        )
        response_result = None
        if les_enabled and self.multipole_response is not None:
            hopping_fields = None
            if self.multipole_response.hopping_head is not None:
                if self.config.enforce_real_hamiltonian_symmetry:
                    raise ModelForwardError(
                        "V3 hopping response currently requires real-symmetry=false"
                    )
                if self.ewald is None or ewald_source is None:
                    raise ModelForwardError(
                        "hopping response requires an internal Ewald source"
                    )
                source_hr = edge_index_hr[0]
                edge_centers = pos[source_hr] + 0.5 * edge_vector_hr
                hopping_ewald_result = self.ewald(
                    positions=pos,
                    lattice=lattice,
                    batch=batch,
                    charge=ewald_source,
                    dipole=(
                        None
                        if ewald_source_multipoles is None
                        else ewald_source_multipoles.dipole
                    ),
                    quadrupole=(
                        None
                        if ewald_source_multipoles is None
                        else ewald_source_multipoles.quadrupole
                    ),
                    query_positions=edge_centers,
                    query_batch=batch[source_hr],
                    remove_query_self_interaction=False,
                    source_multipole_order=effective_source_order,
                )
                hopping_fields = hopping_ewald_result.fields
            response_result = self.multipole_response(
                atom_features=atom_features,
                onsite_fields=onsite_fields,
                hopping_features=response_hopping_features,
                hopping_fields=hopping_fields,
            )

        rmn_result = None
        if self.rmn_head is not None and self.config.rmn.output_enabled:
            rmn_reverse_features = None
            if self.config.rmn.enforce_real_symmetry:
                reverse_theta = torch.acos(
                    torch.clamp(-edge_vector_hr[:, 2] / (edge_distance_hr + 1e-8), -1.0, 1.0)
                )
                reverse_phi = torch.atan2(-edge_vector_hr[:, 1], -edge_vector_hr[:, 0])
                reverse_angle = self.angle_mlp_H(
                    self.sbf_basis(reverse_theta, reverse_phi)
                )
                source, target = edge_index_hr
                rmn_reverse_features = torch.cat(
                    [
                        atom_features[target],
                        atom_features[source],
                        edge_distance_feature_hr,
                        reverse_angle,
                    ],
                    dim=-1,
                )
            rmn_result = self.rmn_head(
                atom_features=atom_features,
                edge_features=hopping_features,
                reverse_edge_features=rmn_reverse_features,
            )

        # Keep only the optional response result after the correction stages.
        # In the default onsite-only mode this releases all per-edge HR
        # features and geometry before constructing the small output object.
        del (
            edge_vector,
            edge_distance,
            edge_distance_rbf,
            edge_distance_feature,
            edge_angle_feature,
            edge_features,
            edge_update,
            edge_vector_hr,
            edge_distance_hr,
            edge_distance_rbf_hr,
            edge_distance_feature_hr,
            edge_angle_feature_hr,
            response_hopping_features,
            hopping_features,
        )

        onsite_pred = baseline_onsite
        if response_result is not None:
            onsite_pred = onsite_pred + response_result.onsite_delta
            if response_result.hopping_delta is not None:
                hopping_pred = hopping_pred + response_result.hopping_delta

        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        if self.config.cell_correction.feature_mode == "volume_per_formula_unit":
            head_features = formula_unit_volume_features(lattice_b33, batch)
        else:
            head_features = volume_delta_6p289.reshape(num_graphs, -1)
        if tuple(head_features.shape) != (num_graphs, 1):
            raise ModelForwardError(
                "cell-head features must have shape "
                f"({num_graphs}, 1), got {tuple(head_features.shape)}"
            )
        graph_shift = self.cell_head(head_features)
        atom_shift = graph_shift[batch]
        onsite_delta = torch.zeros_like(onsite_pred)
        onsite_delta[:, list(DIAGONAL_SLOTS)] = atom_shift.expand(
            -1, len(DIAGONAL_SLOTS)
        ).to(dtype=onsite_pred.dtype)
        onsite_pred = onsite_pred + onsite_delta
        correction = CellCorrectionResult(
            features=head_features,
            scaled_features=head_features,
            graph_shift=graph_shift,
            atom_shift=atom_shift,
            onsite_delta=onsite_delta,
        )
        output = WannierModelOutput(
            onsite_pred=onsite_pred,
            hopping_pred=hopping_pred,
            atom_features=atom_features,
            response=response_result,
            charge_transfer=charge_summary,
            induction=induction_result,
            ewald_source=ewald_source,
            ewald_source_multipoles=ewald_source_multipoles,
            pre_induction_electrostatics=pre_induction_ewald_result,
            electrostatics=ewald_result,
            hopping_electrostatics=hopping_ewald_result,
            rmn=rmn_result,
            cell_correction=correction,
        )
        output.validate(
            num_nodes=int(pos.shape[0]),
            num_hr_edges=int(edge_index_hr.shape[1]),
            target_slots=self.target_slots,
        )
        return output

    def forward_graph(self, graph: object) -> WannierModelOutput:
        inputs = model_inputs_from_graph(graph, precision=self.config.precision)
        return self(**inputs.as_kwargs())


# Training and analysis scripts use this original import name.
WannierModel = CGCNNH
