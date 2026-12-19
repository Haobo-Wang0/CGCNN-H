"""Learned dipole and quadrupole response above the fixed overlap baseline.

The model applies the orthonormal-Wannier zeroth-order term ``-I * potential``
outside this module.  Response order one predicts only ``d . field``; order two
adds ``1/2 * Q : field_gradient``.  Zero-initialized output layers make either
learned response exactly equivalent to the zeroth-order model at startup.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import MultipoleResponseConfig, Precision


SYMMETRIC_FIELD_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
DIPOLE_COMPONENTS = 3
QUADRUPOLE_COMPONENTS = len(SYMMETRIC_FIELD_COMPONENTS)


class ResponseInputError(ValueError):
    """Raised when electrostatic response tensors are inconsistent."""


@dataclass(frozen=True)
class ElectrostaticFields:
    """Scalar potential, electric field, and symmetric field gradient."""

    potential: torch.Tensor
    electric_field: torch.Tensor
    field_gradient: torch.Tensor

    def validate(
        self,
        *,
        count: int,
        dtype: torch.dtype,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        potential = self.potential
        if not isinstance(potential, torch.Tensor):
            raise ResponseInputError(f"{name}.potential must be a torch.Tensor")
        if potential.ndim == 2 and tuple(potential.shape) == (count, 1):
            potential = potential[:, 0]
        if tuple(potential.shape) != (count,):
            raise ResponseInputError(
                f"{name}.potential must have shape ({count},) or ({count}, 1), "
                f"got {tuple(self.potential.shape)}"
            )
        expected = {
            "potential": potential,
            "electric_field": self.electric_field,
            "field_gradient": self.field_gradient,
        }
        expected_shapes = {
            "potential": (count,),
            "electric_field": (count, 3),
            "field_gradient": (count, 6),
        }
        for field_name, tensor in expected.items():
            if not isinstance(tensor, torch.Tensor):
                raise ResponseInputError(
                    f"{name}.{field_name} must be a torch.Tensor"
                )
            if tuple(tensor.shape) != expected_shapes[field_name]:
                raise ResponseInputError(
                    f"{name}.{field_name} must have shape "
                    f"{expected_shapes[field_name]}, got {tuple(tensor.shape)}"
                )
            if tensor.dtype != dtype:
                raise ResponseInputError(
                    f"{name}.{field_name} must use {dtype}, got {tensor.dtype}"
                )
            if tensor.device != device:
                raise ResponseInputError(
                    f"{name}.{field_name} is on {tensor.device}, expected {device}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ResponseInputError(f"{name}.{field_name} contains NaN or Inf")
        return potential


@dataclass(frozen=True)
class MultipoleMoments:
    """Matrix-valued dipole and optional quadrupole coefficients."""

    d: torch.Tensor
    Q: torch.Tensor | None


@dataclass(frozen=True)
class MultipoleResponseResult:
    """Prediction deltas and optional moments retained for diagnostics."""

    onsite_delta: torch.Tensor
    hopping_delta: torch.Tensor | None
    onsite_moments: MultipoleMoments | None
    hopping_moments: MultipoleMoments | None


class MatrixMultipoleResponseHead(nn.Module):
    """Predict d and, at order two, symmetric Q for each matrix element."""

    def __init__(
        self,
        *,
        input_dim: int,
        num_orbitals: int,
        hidden_dim: int,
        response_order: int,
        enforce_real_hamiltonian_symmetry: bool,
        zero_init: bool,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or num_orbitals <= 0 or hidden_dim <= 0:
            raise ValueError("response input, orbital, and hidden dimensions must be positive")
        if response_order not in (1, 2):
            raise ValueError("learned response order must be 1 or 2")
        self.num_orbitals = int(num_orbitals)
        self.num_matrix_elements = self.num_orbitals**2
        self.response_order = int(response_order)
        self.enforce_real_hamiltonian_symmetry = bool(
            enforce_real_hamiltonian_symmetry
        )
        self.components_per_matrix_element = (
            DIPOLE_COMPONENTS
            if self.response_order == 1
            else DIPOLE_COMPONENTS + QUADRUPOLE_COMPONENTS
        )
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                self.num_matrix_elements
                * self.components_per_matrix_element,
            ),
        )
        if zero_init:
            nn.init.zeros_(self.output_layer.weight)
            nn.init.zeros_(self.output_layer.bias)

    @property
    def output_layer(self) -> nn.Linear:
        layer = self.network[-1]
        assert isinstance(layer, nn.Linear)
        return layer

    def moments_from_raw(self, raw: torch.Tensor) -> MultipoleMoments:
        raw = raw.reshape(
            raw.shape[0],
            self.num_matrix_elements,
            self.components_per_matrix_element,
        )
        return MultipoleMoments(
            d=raw[..., :DIPOLE_COMPONENTS],
            Q=(raw[..., DIPOLE_COMPONENTS:] if self.response_order == 2 else None),
        )

    @staticmethod
    def response_delta(
        moments: MultipoleMoments,
        fields: ElectrostaticFields,
        *,
        name: str,
    ) -> torch.Tensor:
        count = moments.d.shape[0]
        fields.validate(
            count=count,
            dtype=moments.d.dtype,
            device=moments.d.device,
            name=name,
        )
        dipole = torch.einsum("nma,na->nm", moments.d, fields.electric_field)
        if moments.Q is None:
            return dipole

        # In the six-component symmetric representation, xy/xz/yz occur twice
        # in Q:T. The outer factor 1/2 therefore remains only on xx/yy/zz.
        quadrupole = 0.5 * torch.einsum(
            "nmk,nk->nm",
            moments.Q[..., :3],
            fields.field_gradient[:, :3],
        )
        quadrupole = quadrupole + torch.einsum(
            "nmk,nk->nm",
            moments.Q[..., 3:],
            fields.field_gradient[:, 3:],
        )
        return dipole + quadrupole


class OnsiteMultipoleResponseHead(MatrixMultipoleResponseHead):
    """Hermitian learned d/Q response for onsite orbital matrices."""

    def __init__(
        self,
        *,
        atom_feature_dim: int,
        num_orbitals: int,
        hidden_dim: int,
        response_order: int,
        enforce_real_hamiltonian_symmetry: bool,
        zero_init: bool,
    ) -> None:
        super().__init__(
            input_dim=atom_feature_dim,
            num_orbitals=num_orbitals,
            hidden_dim=hidden_dim,
            response_order=response_order,
            enforce_real_hamiltonian_symmetry=enforce_real_hamiltonian_symmetry,
            zero_init=zero_init,
        )

    def forward(self, atom_features: torch.Tensor) -> MultipoleMoments:
        raw = self.network(atom_features).reshape(
            atom_features.shape[0],
            self.num_orbitals,
            self.num_orbitals,
            self.components_per_matrix_element,
        )
        if self.enforce_real_hamiltonian_symmetry:
            raw = 0.5 * (raw + raw.transpose(1, 2))
        return self.moments_from_raw(raw.reshape(atom_features.shape[0], -1))


class HoppingMultipoleResponseHead(MatrixMultipoleResponseHead):
    """Predict d/Q from the shared short-range hopping representation."""

    def __init__(
        self,
        *,
        hopping_feature_dim: int,
        num_orbitals: int,
        hidden_dim: int,
        response_order: int,
        enforce_real_hamiltonian_symmetry: bool,
        zero_init: bool,
    ) -> None:
        super().__init__(
            input_dim=hopping_feature_dim,
            num_orbitals=num_orbitals,
            hidden_dim=hidden_dim,
            response_order=response_order,
            enforce_real_hamiltonian_symmetry=enforce_real_hamiltonian_symmetry,
            zero_init=zero_init,
        )

    def forward(
        self,
        *,
        hopping_features: torch.Tensor,
        hopping_reverse_features: torch.Tensor | None = None,
    ) -> MultipoleMoments:
        raw = self.network(hopping_features).reshape(
            hopping_features.shape[0],
            self.num_orbitals,
            self.num_orbitals,
            self.components_per_matrix_element,
        )
        if self.enforce_real_hamiltonian_symmetry:
            if hopping_reverse_features is None:
                raise ResponseInputError(
                    "hopping_reverse_features are required when real "
                    "Hamiltonian symmetry is enforced"
                )
            raw_reverse = self.network(hopping_reverse_features).reshape_as(raw)
            raw = 0.5 * (raw + raw_reverse.transpose(1, 2))
        return self.moments_from_raw(raw.reshape(hopping_features.shape[0], -1))


class MultipoleResponse(nn.Module):
    """Configured onsite and optional hopping response correction."""

    def __init__(
        self,
        *,
        config: MultipoleResponseConfig,
        atom_feature_dim: int,
        hopping_feature_dim: int,
        num_orbitals: int,
        enforce_real_hamiltonian_symmetry: bool,
        precision: Precision,
    ) -> None:
        super().__init__()
        if not config.enabled or config.response_order not in (1, 2):
            raise ValueError(
                "MultipoleResponse requires enabled response_order 1 or 2"
            )
        self.config = config
        self.num_orbitals = int(num_orbitals)
        self.target_slots = self.num_orbitals**2
        self.enforce_real_hamiltonian_symmetry = bool(
            enforce_real_hamiltonian_symmetry
        )
        self.onsite_head: OnsiteMultipoleResponseHead | None = None
        self.hopping_head: HoppingMultipoleResponseHead | None = None
        if config.onsite_enabled:
            self.onsite_head = OnsiteMultipoleResponseHead(
                atom_feature_dim=atom_feature_dim,
                num_orbitals=num_orbitals,
                hidden_dim=config.hidden_dim,
                response_order=config.response_order,
                enforce_real_hamiltonian_symmetry=(
                    self.enforce_real_hamiltonian_symmetry
                ),
                zero_init=config.zero_init_response,
            )
        if config.hopping_enabled:
            self.hopping_head = HoppingMultipoleResponseHead(
                hopping_feature_dim=hopping_feature_dim,
                num_orbitals=num_orbitals,
                hidden_dim=config.hidden_dim,
                response_order=config.response_order,
                enforce_real_hamiltonian_symmetry=(
                    self.enforce_real_hamiltonian_symmetry
                ),
                zero_init=config.zero_init_response,
            )
        dtype = torch.float32 if precision == "float32" else torch.float64
        self.to(dtype=dtype)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def forward(
        self,
        *,
        atom_features: torch.Tensor,
        onsite_fields: ElectrostaticFields | None,
        hopping_features: torch.Tensor | None = None,
        hopping_reverse_features: torch.Tensor | None = None,
        hopping_fields: ElectrostaticFields | None = None,
    ) -> MultipoleResponseResult:
        onsite_delta = atom_features.new_zeros(
            (atom_features.shape[0], self.target_slots)
        )
        onsite_moments = None
        if self.onsite_head is not None:
            if onsite_fields is None:
                raise ResponseInputError(
                    "onsite_fields are required when onsite response is enabled"
                )
            onsite_moments = self.onsite_head(atom_features)
            onsite_delta = self.onsite_head.response_delta(
                onsite_moments,
                onsite_fields,
                name="onsite_fields",
            )

        hopping_delta = None
        hopping_moments = None
        if self.hopping_head is not None:
            required = {
                "hopping_features": hopping_features,
                "hopping_fields": hopping_fields,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ResponseInputError(
                    f"hopping response is enabled but inputs are missing: {missing}"
                )
            assert hopping_features is not None
            assert hopping_fields is not None
            hopping_moments = self.hopping_head(
                hopping_features=hopping_features,
                hopping_reverse_features=hopping_reverse_features,
            )
            hopping_delta = self.hopping_head.response_delta(
                hopping_moments,
                hopping_fields,
                name="hopping_fields",
            )

        return MultipoleResponseResult(
            onsite_delta=onsite_delta,
            hopping_delta=hopping_delta,
            onsite_moments=onsite_moments,
            hopping_moments=hopping_moments,
        )
