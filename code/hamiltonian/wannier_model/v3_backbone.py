"""V3-owned short-range backbone and geometry primitives.

The module keeps the legacy parameter names used by the trained checkpoint
(``embed``, ``mp_layers``, ``pre_neighbor_agg``), but does not inherit from
the old HGNN implementation.  The V3 forward path uses only the classes in
this file.
"""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.norm import LayerNorm as PyGGraphLayerNorm
from torch_geometric.typing import Adj, OptTensor, PairTensor, Size

from .basis_creation import SphericalBesselBasis
from .initializers import he_orthogonal_init


DIAG_INDICES = (0, 5, 10, 15)


def gaussian_expansion(
    distance: torch.Tensor,
    min_val: float,
    max_val: float,
    num_gaussians: int,
) -> torch.Tensor:
    centers = torch.linspace(
        min_val, max_val, num_gaussians, device=distance.device, dtype=distance.dtype
    )
    width = (max_val - min_val) / (num_gaussians - 1)
    return torch.exp(
        -((distance.unsqueeze(1) - centers) ** 2) / (2.0 * width**2)
    )


def view_lattice(lattice: torch.Tensor) -> torch.Tensor:
    """Normalize [3,3], [B,3,3], or flattened [3B,3] lattice input."""
    if lattice.dim() == 2 and lattice.shape == (3, 3):
        return lattice.unsqueeze(0)
    if lattice.dim() == 3 and lattice.size(1) == 3 and lattice.size(2) == 3:
        return lattice
    if lattice.dim() == 2 and lattice.size(1) == 3 and lattice.size(0) % 3 == 0:
        return lattice.view(lattice.size(0) // 3, 3, 3)
    raise ValueError(f"Unsupported lattice shape: {tuple(lattice.shape)}")


def edge_rij_pbc(
    cart_coords: torch.Tensor,
    edge_index: torch.Tensor,
    edge_atom_cell: torch.Tensor,
    lattice_b33: torch.Tensor,
    batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return directed PBC edge vectors and distances."""
    src, dst = edge_index
    edge_batch = batch[src]
    shift = (
        edge_atom_cell.to(dtype=cart_coords.dtype).unsqueeze(-1)
        * lattice_b33[edge_batch]
    ).sum(dim=1)
    rij = cart_coords[dst] - cart_coords[src] + shift
    return rij, torch.linalg.vector_norm(rij, dim=-1)


class Dense(nn.Module):
    """Legacy-compatible linear wrapper used by the initial edge projection."""

    def __init__(
        self, in_features: int, out_features: int, *, bias: bool = False, activation=None
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self._activation = nn.Identity() if activation is None else activation
        he_orthogonal_init(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._activation(self.linear(x))


class PreNeighborAggregation(nn.Module):
    """Checkpoint-compatible module retained but skipped by V3 forward."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        src, dst = edge_index
        msg = self.msg_mlp(torch.cat([x[src], edge_attr], dim=-1))
        aggregate = torch.zeros_like(x)
        aggregate.index_add_(0, dst, msg)
        delta = self.upd_mlp(torch.cat([x, aggregate], dim=-1))
        return self.norm(x + delta)


class V3CGConv(MessagePassing):
    """V3 continuous-filter convolution with its configured distance gate."""

    def __init__(
        self,
        channels: Union[int, Tuple[int, int]],
        dim: int = 0,
        aggr: str = "add",
        normalization: str | None = None,
        bias: bool = True,
        if_exp: bool = False,
        exp_sigma: float = 3.0,
        exp_power: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(aggr=aggr, flow="source_to_target", **kwargs)
        self.channels = channels
        self.dim = dim
        self.normalization = normalization
        self.if_exp = bool(if_exp)
        self.exp_sigma = float(exp_sigma)
        self.exp_power = float(exp_power)
        if self.exp_sigma <= 0 or self.exp_power <= 0:
            raise ValueError("exp_sigma and exp_power must be positive")
        if isinstance(channels, int):
            channels = (channels, channels)
        self.lin_f = nn.Linear(channels[1] + dim * 2, channels[1], bias=bias)
        self.lin_s = nn.Linear(channels[1] + dim * 2, channels[1], bias=bias)
        if normalization == "LayerNorm":
            self.norm = PyGGraphLayerNorm(channels[1])
        elif normalization == "BatchNorm":
            self.norm = nn.BatchNorm1d(channels[1], track_running_stats=True)
        elif normalization is None:
            self.norm = None
        else:
            raise ValueError(f"unsupported V3 normalization: {normalization!r}")
        self.distance_gate_mode = "exponential"
        self.distance_gate_start: float | None = None
        self.distance_gate_cutoff: float | None = None

    def distance_gate(self, distance: torch.Tensor) -> torch.Tensor:
        if self.distance_gate_mode == "exponential":
            return torch.exp(-0.5 * (distance / self.exp_sigma).pow(self.exp_power))
        if self.distance_gate_mode == "quintic":
            if self.distance_gate_start is None or self.distance_gate_cutoff is None:
                raise ValueError("quintic distance gate requires start and cutoff")
            start, cutoff = self.distance_gate_start, self.distance_gate_cutoff
            t = ((distance - start) / (cutoff - start)).clamp(0.0, 1.0)
            smooth = 6.0 * t.pow(5) - 15.0 * t.pow(4) + 10.0 * t.pow(3)
            return torch.where(
                distance <= start,
                torch.ones_like(distance),
                torch.where(distance >= cutoff, torch.zeros_like(distance), 1.0 - smooth),
            )
        raise ValueError(f"unknown distance gate mode: {self.distance_gate_mode!r}")

    def forward(
        self,
        x: torch.Tensor | PairTensor,
        edge_index: Adj,
        edge_attr: OptTensor,
        batch: torch.Tensor,
        distance: torch.Tensor,
        size: Size | None = None,
    ) -> torch.Tensor:
        pair = (x, x) if isinstance(x, torch.Tensor) else x
        out = self.propagate(
            edge_index, x=pair, edge_attr=edge_attr, distance=distance, size=size
        )
        if self.norm is not None:
            if isinstance(self.norm, PyGGraphLayerNorm):
                out = self.norm(out, batch)
            else:
                out = self.norm(out)
        return out + pair[1]

    def message(
        self, x_i: torch.Tensor, x_j: torch.Tensor, edge_attr: torch.Tensor, distance: torch.Tensor
    ) -> torch.Tensor:
        z = torch.cat([x_i, x_j, edge_attr], dim=-1)
        out = self.lin_f(z).sigmoid() * F.softplus(self.lin_s(z))
        if self.if_exp:
            out = out * self.distance_gate(distance).view(-1, 1)
        return out


class V3MPLayer(nn.Module):
    """One V3 node update followed by the persistent edge residual update."""

    def __init__(
        self,
        in_atom_fea_len: int,
        in_edge_fea_len: int,
        out_edge_fea_len: int,
        if_exp: bool,
        exp_sigma: float,
        exp_power: float,
        if_edge_update: bool,
        normalization: str | None,
        atom_update_net: str,
        gauss_stop: float,
    ) -> None:
        super().__init__()
        del gauss_stop
        if atom_update_net.lower() != "cgconv":
            raise ValueError(f"V3 supports only CGConv, got {atom_update_net!r}")
        self.conv = V3CGConv(
            channels=in_atom_fea_len,
            dim=in_edge_fea_len,
            aggr="add",
            normalization=normalization,
            if_exp=if_exp,
            exp_sigma=exp_sigma,
            exp_power=exp_power,
        )
        self.if_edge_update = bool(if_edge_update)
        if self.if_edge_update:
            self.e_lin = nn.Sequential(
                nn.Linear(in_edge_fea_len + in_atom_fea_len * 2, 128),
                nn.SiLU(),
                nn.Linear(128, out_edge_fea_len),
                nn.SiLU(),
            )

    def forward(
        self,
        atom_fea: torch.Tensor,
        edge_idx: torch.Tensor,
        edge_fea: torch.Tensor,
        batch: torch.Tensor,
        distance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        atom_fea_new = self.conv(atom_fea, edge_idx, edge_fea, batch, distance)
        if not self.if_edge_update:
            return atom_fea_new, edge_fea
        row, col = edge_idx
        edge_input = torch.cat(
            [atom_fea_new[row], atom_fea_new[col], edge_fea], dim=-1
        )
        return atom_fea_new, self.e_lin(edge_input)


class V3Backbone(nn.Module):
    """V3-owned initialization and reusable short-range modules."""

    def __init__(
        self,
        num_species: int,
        in_atom_fea_len: int,
        in_edge_fea_len: int,
        num_orbitals: int,
        gauss_stop: float,
        normalization: str | None,
        atom_update_net: str,
        num_spherical: int,
        num_layers: int = 3,
        if_exp: bool = False,
        exp_sigma: float = 3.0,
        exp_power: float = 2.0,
        onsite_extra_dim: int = 0,
        **kwargs,
    ) -> None:
        super().__init__()
        del kwargs
        self.num_species = int(num_species)
        self.num_orbitals = int(num_orbitals)
        self.distance_expansion_len = int(in_edge_fea_len)
        self.gauss_stop = float(gauss_stop)
        self.if_exp = bool(if_exp)
        self.exp_sigma = float(exp_sigma)
        self.exp_power = float(exp_power)
        self.onsite_extra_dim = int(onsite_extra_dim)
        self.use_ewald_les = False

        self.embed = nn.Embedding(self.num_species + 5, in_atom_fea_len)
        self.dis_mlp_I = nn.Linear(in_edge_fea_len, in_edge_fea_len)
        self.dis_mlp_H = nn.Linear(in_edge_fea_len, in_edge_fea_len)
        self.angle_mlp_I = nn.Linear(num_spherical**2, in_edge_fea_len)
        self.angle_mlp_H = nn.Linear(num_spherical**2, in_edge_fea_len)
        self.fea0_downmlp = Dense(
            in_edge_fea_len * 2, in_edge_fea_len, activation=None, bias=False
        )
        self.pre_neighbor_agg = PreNeighborAggregation(
            in_atom_fea_len, in_edge_fea_len
        )
        self.num_layers = max(1, int(num_layers))
        self.mp_layers = nn.ModuleList(
            [
                V3MPLayer(
                    in_atom_fea_len,
                    in_edge_fea_len,
                    in_edge_fea_len,
                    self.if_exp,
                    self.exp_sigma,
                    self.exp_power,
                    True,
                    normalization,
                    atom_update_net,
                    self.gauss_stop,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.sbf_basis = SphericalBesselBasis(num_spherical)
        self._view_lattice = view_lattice
        self._edge_rij_pbc = edge_rij_pbc
