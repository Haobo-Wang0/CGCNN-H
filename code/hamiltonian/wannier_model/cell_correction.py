"""Graph-level cell-dependent corrections for onsite Hamiltonian diagonals."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import CellCorrectionConfig, Precision


# The 8S2S2 target cell uses a=6.28902 A.  Using the target precision here
# keeps the volume-only head centered at the standard 8S2S2 cell.
REFERENCE_CELL_LENGTH_A = 6.28902
REFERENCE_CELL_VOLUME_A3 = REFERENCE_CELL_LENGTH_A**3


class CellCorrectionError(ValueError):
    """Raised when cell tensors cannot be converted to configured features."""


@dataclass(frozen=True)
class CellCorrectionResult:
    """Graph shift, broadcast atom shift, and matrix-shaped onsite delta."""

    features: torch.Tensor
    scaled_features: torch.Tensor
    graph_shift: torch.Tensor
    atom_shift: torch.Tensor
    onsite_delta: torch.Tensor


def lattice_vector_volume_features(cell_lattice: torch.Tensor) -> torch.Tensor:
    """Return flattened lattice rows followed by absolute cell volume."""
    lattice = cell_lattice.reshape(-1, 3, 3)
    volume = torch.abs(torch.linalg.det(lattice)).unsqueeze(-1)
    return torch.cat([lattice.reshape(lattice.shape[0], 9), volume], dim=-1)


def minimum_cell_volume_delta_features(
    cell_lattice: torch.Tensor,
) -> torch.Tensor:
    """Return |det(L_min)| - 6.289^3 as one scalar per graph."""
    lattice = cell_lattice.reshape(-1, 3, 3)
    volume = torch.abs(torch.linalg.det(lattice)).unsqueeze(-1)
    return volume - volume.new_tensor(REFERENCE_CELL_VOLUME_A3)


def formula_unit_volume_features(
    cell_lattice: torch.Tensor,
    batch: torch.Tensor,
) -> torch.Tensor:
    """Return |det(full cell)| / (N_atoms/12) in A^3 for each MAPbI3 graph."""
    lattice = cell_lattice.reshape(-1, 3, 3)
    num_graphs = lattice.shape[0]
    if batch.ndim != 1 or batch.dtype != torch.long or not batch.numel():
        raise CellCorrectionError("formula-unit volume requires a non-empty long batch vector")
    if batch.device != lattice.device:
        raise CellCorrectionError("batch and full-cell lattice must share one device")
    if int(batch.min()) < 0 or int(batch.max()) >= num_graphs:
        raise CellCorrectionError("batch references a missing full-cell lattice")
    counts = torch.bincount(batch, minlength=num_graphs)
    if bool(((counts == 0) | (counts.remainder(12) != 0)).any()):
        raise CellCorrectionError("MAPbI3 volume correction requires a positive multiple of 12 atoms per graph")
    volume = torch.linalg.det(lattice).abs().reshape(num_graphs, 1)
    if not bool((torch.isfinite(volume) & (volume > 0)).all()):
        raise CellCorrectionError("full-cell volume must be finite and positive")
    formula_units = counts.to(dtype=lattice.dtype).reshape(num_graphs, 1) / 12.0
    return volume / formula_units


class CellOnsiteCorrection(nn.Module):
    """Predict and apply a scalar or orbital-resolved onsite diagonal shift."""

    def __init__(
        self,
        *,
        config: CellCorrectionConfig,
        num_orbitals: int,
        precision: Precision,
    ) -> None:
        super().__init__()
        if num_orbitals <= 0:
            raise ValueError("num_orbitals must be positive")
        self.config = config
        self.num_orbitals = int(num_orbitals)
        output_dim = 1 if config.output_mode == "scalar" else self.num_orbitals
        self.register_buffer(
            "feature_scale",
            torch.tensor(config.feature_scale).reshape(1, config.feature_dim),
        )
        if config.hidden_dim > 0:
            self.network: nn.Module = nn.Sequential(
                nn.Linear(config.feature_dim, config.hidden_dim),
                nn.SiLU(),
                nn.Linear(config.hidden_dim, output_dim),
            )
            output_layer = self.network[-1]
        else:
            self.network = nn.Linear(config.feature_dim, output_dim)
            output_layer = self.network
        assert isinstance(output_layer, nn.Linear)
        if config.zero_init:
            nn.init.zeros_(output_layer.weight)
            nn.init.zeros_(output_layer.bias)
        dtype = torch.float32 if precision == "float32" else torch.float64
        self.to(dtype=dtype)

    def build_features(
        self,
        *,
        cell_lattice: torch.Tensor,
        cell_features: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lattice = cell_lattice.reshape(-1, 3, 3)
        features = cell_features.reshape(lattice.shape[0], -1)
        if self.config.feature_mode == "lattice_vectors_volume":
            result = lattice_vector_volume_features(lattice)
        elif self.config.feature_mode == "abc_cos_volume":
            if features.shape[1] != 7:
                raise CellCorrectionError(
                    "abc_cos_volume features must have shape [B, 7]"
                )
            result = features
        elif self.config.feature_mode == "volume_per_formula_unit":
            if batch is None:
                raise CellCorrectionError("formula-unit volume requires per-atom batch assignments")
            result = formula_unit_volume_features(lattice, batch)
        else:
            result = minimum_cell_volume_delta_features(lattice)
        expected = (lattice.shape[0], self.config.feature_dim)
        if tuple(result.shape) != expected:
            raise CellCorrectionError(
                f"cell features must have shape {expected}, got {tuple(result.shape)}"
            )
        if not bool(torch.isfinite(result).all()):
            raise CellCorrectionError("cell features contain NaN or Inf")
        return result

    def forward(
        self,
        *,
        cell_lattice: torch.Tensor,
        cell_features: torch.Tensor,
        batch: torch.Tensor,
    ) -> CellCorrectionResult:
        features = self.build_features(
            cell_lattice=cell_lattice,
            cell_features=cell_features,
            batch=batch,
        )
        num_graphs = features.shape[0]
        if batch.numel() and int(batch.max()) >= num_graphs:
            raise CellCorrectionError("batch references a missing cell feature row")
        scale = self.feature_scale.to(device=features.device, dtype=features.dtype)
        scaled = features / scale
        graph_shift = self.network(scaled)
        atom_shift = graph_shift[batch]
        if graph_shift.shape[1] == 1:
            diagonal_shift = atom_shift.expand(-1, self.num_orbitals)
        else:
            diagonal_shift = atom_shift
        onsite_delta = atom_shift.new_zeros(
            (atom_shift.shape[0], self.num_orbitals, self.num_orbitals)
        )
        diagonal = torch.arange(self.num_orbitals, device=atom_shift.device)
        onsite_delta[:, diagonal, diagonal] = diagonal_shift
        return CellCorrectionResult(
            features=features,
            scaled_features=scaled,
            graph_shift=graph_shift,
            atom_shift=atom_shift,
            onsite_delta=onsite_delta.reshape(atom_shift.shape[0], -1),
        )
