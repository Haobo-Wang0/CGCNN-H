"""Optional real Cartesian Wannier position-matrix (rmn) heads.

The heads consume the same final atom and HR-edge representations as the
Hamiltonian path. Outputs use Angstrom and keep shape [count, 16, 3].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


class RmnForwardError(ValueError):
    """Raised when rmn features or predictions are inconsistent."""


@dataclass(frozen=True)
class RmnOutput:
    """Real Cartesian onsite and HR-edge position matrices in Angstrom."""

    onsite_pred: torch.Tensor
    edge_pred: torch.Tensor

    def validate(
        self,
        *,
        num_nodes: int,
        num_hr_edges: int,
        target_slots: int,
    ) -> None:
        expected = {
            "onsite_pred": (num_nodes, target_slots, 3),
            "edge_pred": (num_hr_edges, target_slots, 3),
        }
        for name, shape in expected.items():
            value = getattr(self, name)
            if tuple(value.shape) != shape:
                raise RmnForwardError(
                    f"rmn {name} must have shape {shape}, got {tuple(value.shape)}"
                )
            if not bool(torch.isfinite(value).all()):
                raise RmnForwardError(f"rmn {name} contains NaN or Inf")


def _normalization(name: str, hidden_dim: int) -> nn.Module:
    if name == "layer_norm":
        return nn.LayerNorm(hidden_dim)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unsupported rmn normalization: {name!r}")


class _ResidualBlock(nn.Module):
    """The same two-layer residual MLP used by the V2 position head."""

    def __init__(self, hidden_dim: int, normalization: str) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            _normalization(normalization, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            _normalization(normalization, hidden_dim),
            nn.SiLU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.layers(features)


class _RmnPredictionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        normalization: str,
    ) -> None:
        super().__init__()
        self.feature_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            _normalization(normalization, hidden_dim),
            nn.SiLU(),
            _ResidualBlock(hidden_dim, normalization),
            _ResidualBlock(hidden_dim, normalization),
        )
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.feature_layers(features))


class RmnHead(nn.Module):
    """Predict real Cartesian rmn blocks from atom and HR-edge features."""

    def __init__(
        self,
        *,
        atom_feature_dim: int,
        edge_feature_dim: int,
        num_orbitals: int,
        hidden_dim: int,
        normalization: str,
        zero_init: bool,
        enforce_real_symmetry: bool,
    ) -> None:
        super().__init__()
        if min(atom_feature_dim, edge_feature_dim, num_orbitals, hidden_dim) <= 0:
            raise ValueError("rmn dimensions must be positive")
        self.num_orbitals = int(num_orbitals)
        self.target_slots = self.num_orbitals**2
        self.enforce_real_symmetry = bool(enforce_real_symmetry)
        output_dim = self.target_slots * 3
        self.onsite_head = _RmnPredictionHead(
            atom_feature_dim,
            hidden_dim,
            output_dim,
            normalization,
        )
        self.edge_head = _RmnPredictionHead(
            edge_feature_dim,
            hidden_dim,
            output_dim,
            normalization,
        )
        if zero_init:
            nn.init.zeros_(self.onsite_head.output_layer.weight)
            nn.init.zeros_(self.onsite_head.output_layer.bias)
            nn.init.zeros_(self.edge_head.output_layer.weight)
            nn.init.zeros_(self.edge_head.output_layer.bias)

    def _reshape(self, values: torch.Tensor, name: str) -> torch.Tensor:
        expected = self.target_slots * 3
        if values.ndim != 2 or values.shape[1] != expected:
            raise RmnForwardError(
                f"{name} head must return [count, {expected}], got {tuple(values.shape)}"
            )
        return values.reshape(-1, self.num_orbitals, self.num_orbitals, 3)

    def forward(
        self,
        *,
        atom_features: torch.Tensor,
        edge_features: torch.Tensor,
        reverse_edge_features: torch.Tensor | None = None,
    ) -> RmnOutput:
        onsite = self._reshape(self.onsite_head(atom_features), "onsite")
        edge = self._reshape(self.edge_head(edge_features), "edge")
        if self.enforce_real_symmetry:
            onsite = 0.5 * (onsite + onsite.transpose(1, 2))
            if reverse_edge_features is None:
                raise RmnForwardError(
                    "rmn reverse edge features are required when symmetry is enabled"
                )
            reverse = self._reshape(
                self.edge_head(reverse_edge_features), "reverse edge"
            )
            edge = 0.5 * (edge + reverse.transpose(1, 2))
        output = RmnOutput(
            onsite_pred=onsite.reshape(-1, self.target_slots, 3),
            edge_pred=edge.reshape(-1, self.target_slots, 3),
        )
        output.validate(
            num_nodes=int(atom_features.shape[0]),
            num_hr_edges=int(edge_features.shape[0]),
            target_slots=self.target_slots,
        )
        return output
