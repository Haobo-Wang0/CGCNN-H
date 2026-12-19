"""Typed, validated configuration for the Wannier Hamiltonian model.

Only parameters that change model construction or forward behavior belong
here. Dataset paths, batching, optimization, loss weights, augmentation, and
checkpoint policy are deliberately owned by the training layer.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, TypeVar

from .batch_contract import (
    CONTRACT_VERSION as INPUT_CONTRACT_VERSION,
    DEFAULT_PRECISION,
    ContractSummary,
    validate_model_batch,
)


MODEL_CONFIG_VERSION = "wannier_model_config_v6"

Precision = Literal["float32", "float64"]
Normalization = Literal["layer_norm", "graph_layer_norm", "batch_norm", "none"]
HeadNormalization = Literal["layer_norm", "graph_layer_norm", "none"]
AtomUpdate = Literal["cgconv"]
RadialBasis = Literal["gaussian"]
EdgeSchedule = Literal[
    "full_all_layers",
]
MessageDecay = Literal["cosine", "exponential", "quintic"]
EdgeProjectionActivation = Literal["none", "silu"]
EdgeFeatureCutoff = Literal["none", "cosine"]
CellFeatureMode = Literal[
    "lattice_vectors_volume",
    "abc_cos_volume",
    "volume_delta_6p289",
    "volume_per_formula_unit",
]
CellOutputMode = Literal["scalar", "orbital"]
ChargeMode = Literal["layerwise_edge"]
AggregationMode = Literal["sum", "mean"]
EwaldSourceMode = Literal["node_mlp", "charge_transfer"]
SourceMultipoleOrder = Literal[0, 1, 2]
OnsiteResponseMode = Literal["scalar_no_response", "scalar", "multipole"]
ResponseOrder = Literal[0, 1, 2]
InductionOrder = Literal[0, 1]
RmnNormalization = Literal["layer_norm", "none"]


DEFAULT_ATOM_TYPES = ("H", "C", "N", "I", "Pb")
DEFAULT_ORBITALS = ("s", "pz", "px", "py")
DEFAULT_STOICHIOMETRY = (6.0, 1.0, 1.0, 3.0, 1.0)
DEFAULT_CELL_VECTOR_SCALE = (10.0,) * 9 + (1000.0,)


class ModelConfigError(ValueError):
    """Raised when model configuration is invalid or ambiguous."""


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelConfigError(f"{name} must be a positive integer, got {value!r}")


def _nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelConfigError(f"{name} must be a non-negative integer, got {value!r}")


def _positive_float(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ModelConfigError(f"{name} must be positive, got {value!r}")


def _one_of(name: str, value: Any, allowed: tuple[Any, ...]) -> None:
    if value not in allowed:
        options = ", ".join(repr(item) for item in allowed)
        raise ModelConfigError(f"{name} must be one of ({options}), got {value!r}")


@dataclass(frozen=True)
class BackboneConfig:
    """Short-range Hamiltonian graph network and output heads.

    MP geometry is built from the 6 A graph, while HR predictions are emitted
    on the independent 13 A target graph. Separate radial stops prevent the
    historical 8 A basis limit from truncating the longer HR domain.
    """

    hidden_dim: int = 64
    radial_basis_dim: int = 64
    output_head_hidden_dim: int = 128
    num_layers: int = 6
    num_spherical: int = 4
    message_passing_cutoff_A: float = 6.0
    hamiltonian_cutoff_A: float = 13.0
    mp_radial_stop_A: float = 8.0
    hr_radial_stop_A: float = 13.0
    radial_basis: RadialBasis = "gaussian"
    edge_projection_activation: EdgeProjectionActivation = "none"
    edge_feature_cutoff: EdgeFeatureCutoff = "none"
    normalization: Normalization = "layer_norm"
    head_normalization: HeadNormalization = "layer_norm"
    atom_update: AtomUpdate = "cgconv"
    edge_schedule: EdgeSchedule = "full_all_layers"
    message_decay: MessageDecay = "quintic"
    message_decay_start_A: float = 4.0
    message_decay_cutoff_A: float = 5.0
    envelope_sigma_A: float = 3.0
    envelope_power: float = 2.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name in (
            "hidden_dim",
            "radial_basis_dim",
            "output_head_hidden_dim",
            "num_layers",
            "num_spherical",
        ):
            _positive_int(f"backbone.{name}", getattr(self, name))
        for name in (
            "message_passing_cutoff_A",
            "hamiltonian_cutoff_A",
            "mp_radial_stop_A",
            "hr_radial_stop_A",
            "message_decay_cutoff_A",
            "message_decay_start_A",
            "envelope_sigma_A",
            "envelope_power",
        ):
            _positive_float(f"backbone.{name}", getattr(self, name))
        if self.message_passing_cutoff_A > self.hamiltonian_cutoff_A:
            raise ModelConfigError(
                "backbone.message_passing_cutoff_A cannot exceed "
                "hamiltonian_cutoff_A"
            )
        if self.edge_feature_cutoff == "cosine":
            if self.mp_radial_stop_A < self.message_passing_cutoff_A:
                raise ModelConfigError(
                    "backbone.mp_radial_stop_A must cover the MP graph cutoff "
                    "when edge_feature_cutoff='cosine'"
                )
            if self.hr_radial_stop_A < self.hamiltonian_cutoff_A:
                raise ModelConfigError(
                    "backbone.hr_radial_stop_A must cover the HR graph cutoff "
                    "when edge_feature_cutoff='cosine'"
                )
        _one_of("backbone.radial_basis", self.radial_basis, ("gaussian",))
        _one_of(
            "backbone.edge_projection_activation",
            self.edge_projection_activation,
            ("none", "silu"),
        )
        _one_of(
            "backbone.edge_feature_cutoff",
            self.edge_feature_cutoff,
            ("none", "cosine"),
        )
        _one_of(
            "backbone.normalization",
            self.normalization,
            ("layer_norm", "graph_layer_norm", "batch_norm", "none"),
        )
        _one_of(
            "backbone.head_normalization",
            self.head_normalization,
            ("layer_norm", "graph_layer_norm", "none"),
        )
        _one_of("backbone.atom_update", self.atom_update, ("cgconv",))
        _one_of(
            "backbone.message_decay",
            self.message_decay,
            ("cosine", "exponential", "quintic"),
        )
        _one_of(
            "backbone.edge_schedule",
            self.edge_schedule,
            ("full_all_layers",),
        )
        if (
            self.message_decay in ("cosine", "quintic")
            and self.message_decay_cutoff_A > self.message_passing_cutoff_A
        ):
            raise ModelConfigError(
                "backbone.message_decay_cutoff_A cannot exceed the MP graph cutoff"
            )
        if self.message_decay == "quintic" and not (
            self.message_decay_start_A < self.message_decay_cutoff_A
        ):
            raise ModelConfigError(
                "backbone.message_decay_start_A must be smaller than "
                "message_decay_cutoff_A for quintic decay"
            )


@dataclass(frozen=True)
class EwaldConfig:
    """Long-range periodic electrostatic response used by charge modules."""

    enabled: bool = False
    source_mode: EwaldSourceMode = "charge_transfer"
    source_multipole_order: SourceMultipoleOrder = 0
    source_dim: int = 1
    source_hidden_dim: int = 64
    source_zero_init: bool = True
    grid_spacing_A: float = 12.0
    gaussian_width_A: float = 4.0
    exponent: int = 1
    remove_self_interaction: bool = True
    aggregation: AggregationMode = "sum"
    compute_electric_field: bool = True
    external_field: float | None = None
    external_field_direction: int = 0
    charge_neutral_penalty: float | None = None
    screening_kappa_inv_A: float = 0.0
    learnable_screening_kappa_max_inv_A: float = 0.0
    update_base_features: bool = False
    update_each_layer: bool = False
    apply_final_correction: bool = True
    final_onsite_mode: OnsiteResponseMode = "scalar_no_response"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.source_multipole_order, bool):
            raise ModelConfigError(
                "ewald.source_multipole_order must be 0, 1, or 2"
            )
        _one_of(
            "ewald.source_multipole_order",
            self.source_multipole_order,
            (0, 1, 2),
        )
        # ``enabled`` is a runtime switch.  Keep the configured source order
        # valid while disabled so an LES checkpoint can retain its complete
        # module layout and be loaded strictly without evaluating Ewald.
        _positive_int("ewald.source_dim", self.source_dim)
        _positive_int("ewald.source_hidden_dim", self.source_hidden_dim)
        _positive_float("ewald.grid_spacing_A", self.grid_spacing_A)
        _positive_float("ewald.gaussian_width_A", self.gaussian_width_A)
        _positive_int("ewald.exponent", self.exponent)
        _one_of(
            "ewald.source_mode",
            self.source_mode,
            ("node_mlp", "charge_transfer"),
        )
        _one_of("ewald.aggregation", self.aggregation, ("sum", "mean"))
        _one_of(
            "ewald.final_onsite_mode",
            self.final_onsite_mode,
            ("scalar_no_response", "scalar", "multipole"),
        )
        if self.external_field_direction not in (0, 1, 2):
            raise ModelConfigError(
                "ewald.external_field_direction must be 0, 1, or 2"
            )
        for name in (
            "screening_kappa_inv_A",
            "learnable_screening_kappa_max_inv_A",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ModelConfigError(f"ewald.{name} cannot be negative")
        if self.charge_neutral_penalty is not None:
            _positive_float(
                "ewald.charge_neutral_penalty", self.charge_neutral_penalty
            )


InitialCharges = tuple[float, ...] | tuple[tuple[float, ...], ...] | None


@dataclass(frozen=True)
class ChargeTransferConfig:
    """Conservative all-atom charge flow on each message-passing layer."""

    enabled: bool = False
    mode: ChargeMode = "layerwise_edge"
    charge_channels: int = 1
    edge_hidden_dim: int = 64
    neutral_stoichiometry: tuple[float, ...] = DEFAULT_STOICHIOMETRY
    initial_element_charges: InitialCharges = None
    initial_residual_weight: float = 1.0
    zero_init_transfer: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "neutral_stoichiometry",
            tuple(float(value) for value in self.neutral_stoichiometry),
        )
        if self.initial_element_charges is not None:
            charges = self.initial_element_charges
            if charges and isinstance(charges[0], (list, tuple)):
                normalized = tuple(
                    tuple(float(value) for value in row) for row in charges
                )
            else:
                normalized = tuple(float(value) for value in charges)
            object.__setattr__(self, "initial_element_charges", normalized)
        self.validate()

    def validate(self) -> None:
        _one_of("charge_transfer.mode", self.mode, ("layerwise_edge",))
        _positive_int("charge_transfer.charge_channels", self.charge_channels)
        _positive_int("charge_transfer.edge_hidden_dim", self.edge_hidden_dim)
        _positive_float(
            "charge_transfer.initial_residual_weight",
            self.initial_residual_weight,
        )
        if not self.neutral_stoichiometry:
            raise ModelConfigError(
                "charge_transfer.neutral_stoichiometry cannot be empty"
            )
        if any(value <= 0 for value in self.neutral_stoichiometry):
            raise ModelConfigError(
                "charge_transfer.neutral_stoichiometry entries must be positive"
            )


@dataclass(frozen=True)
class MultipoleResponseConfig:
    """Learned d/Q response above the fixed orthonormal-overlap baseline."""

    enabled: bool = False
    response_order: ResponseOrder = 0
    hidden_dim: int = 64
    onsite_enabled: bool = True
    hopping_enabled: bool = False
    zero_init_response: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.response_order, bool):
            raise ModelConfigError("multipole.response_order must be 0, 1, or 2")
        _one_of("multipole.response_order", self.response_order, (0, 1, 2))
        _positive_int("multipole.hidden_dim", self.hidden_dim)
        if not self.enabled and self.response_order != 0:
            raise ModelConfigError(
                "multipole.response_order must be 0 when multipole.enabled=false"
            )
        if (
            self.enabled
            and self.response_order > 0
            and not (self.onsite_enabled or self.hopping_enabled)
        ):
            raise ModelConfigError(
                "positive multipole.response_order requires onsite_enabled or "
                "hopping_enabled"
            )


@dataclass(frozen=True)
class InductionConfig:
    """One-pass field-induced charge and isotropic dipole sources."""

    enabled: bool = False
    order: InductionOrder = 0
    hidden_dim: int = 64
    initial_kappa: float = 0.1
    initial_alpha: float = 0.1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ModelConfigError("induction.enabled must be true or false")
        if isinstance(self.order, bool):
            raise ModelConfigError("induction.order must be 0 or 1")
        _one_of("induction.order", self.order, (0, 1))
        _positive_int("induction.hidden_dim", self.hidden_dim)
        _positive_float("induction.initial_kappa", self.initial_kappa)
        _positive_float("induction.initial_alpha", self.initial_alpha)


@dataclass(frozen=True)
class RmnConfig:
    """Optional real Cartesian Wannier position-matrix prediction."""

    enabled: bool = False
    output_enabled: bool = False
    hidden_dim: int = 128
    normalization: RmnNormalization = "none"
    enforce_real_symmetry: bool = False
    zero_init: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ModelConfigError("rmn.enabled must be true or false")
        if not isinstance(self.output_enabled, bool):
            raise ModelConfigError("rmn.output_enabled must be true or false")
        if self.output_enabled and not self.enabled:
            raise ModelConfigError(
                "rmn.output_enabled requires rmn.enabled=true"
            )
        _positive_int("rmn.hidden_dim", self.hidden_dim)
        _one_of("rmn.normalization", self.normalization, ("layer_norm", "none"))
        if not isinstance(self.enforce_real_symmetry, bool):
            raise ModelConfigError("rmn.enforce_real_symmetry must be true or false")
        if not isinstance(self.zero_init, bool):
            raise ModelConfigError("rmn.zero_init must be true or false")


@dataclass(frozen=True)
class CellCorrectionConfig:
    """Graph-level correction added to onsite diagonal predictions.

    The default 10-vector is the flattened minimum-cell lattice followed by
    volume. ``abc_cos_volume`` is the 7-vector already stored in each graph.
    ``volume_delta_6p289`` is the scalar minimum-cell volume minus the
    standard 8S2S2 volume (6.28902^3).
    ``volume_per_formula_unit`` is the full-cell volume divided by N_atoms/12
    for MAPbI3, evaluated separately for every graph in a mixed-size batch.
    """

    enabled: bool = True
    feature_mode: CellFeatureMode = "volume_delta_6p289"
    feature_scale: tuple[float, ...] = (1.0,)
    hidden_dim: int = 0
    output_mode: CellOutputMode = "scalar"
    zero_init: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "feature_scale",
            tuple(float(value) for value in self.feature_scale),
        )
        self.validate()

    @property
    def feature_dim(self) -> int:
        if self.feature_mode == "lattice_vectors_volume":
            return 10
        if self.feature_mode == "abc_cos_volume":
            return 7
        return 1

    def validate(self) -> None:
        _one_of(
            "cell_correction.feature_mode",
            self.feature_mode,
            (
                "lattice_vectors_volume",
                "abc_cos_volume",
                "volume_delta_6p289",
                "volume_per_formula_unit",
            ),
        )
        _one_of(
            "cell_correction.output_mode",
            self.output_mode,
            ("scalar", "orbital"),
        )
        _nonnegative_int("cell_correction.hidden_dim", self.hidden_dim)
        if len(self.feature_scale) != self.feature_dim:
            raise ModelConfigError(
                "cell_correction.feature_scale must contain "
                f"{self.feature_dim} values for {self.feature_mode}, "
                f"got {len(self.feature_scale)}"
            )
        if any(value <= 0 for value in self.feature_scale):
            raise ModelConfigError(
                "cell_correction.feature_scale entries must be positive"
            )


@dataclass(frozen=True)
class ModelConfig:
    """Complete model-only configuration and cross-module invariants."""

    schema_version: str = MODEL_CONFIG_VERSION
    input_contract_version: str = INPUT_CONTRACT_VERSION
    precision: Precision = DEFAULT_PRECISION
    atom_types: tuple[str, ...] = DEFAULT_ATOM_TYPES
    orbitals: tuple[str, ...] = DEFAULT_ORBITALS
    enforce_real_hamiltonian_symmetry: bool = False
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    ewald: EwaldConfig = field(default_factory=EwaldConfig)
    charge_transfer: ChargeTransferConfig = field(
        default_factory=ChargeTransferConfig
    )
    multipole: MultipoleResponseConfig = field(
        default_factory=MultipoleResponseConfig
    )
    induction: InductionConfig = field(default_factory=InductionConfig)
    rmn: RmnConfig = field(default_factory=RmnConfig)
    cell_correction: CellCorrectionConfig = field(
        default_factory=CellCorrectionConfig
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "atom_types", tuple(str(x) for x in self.atom_types))
        object.__setattr__(self, "orbitals", tuple(str(x) for x in self.orbitals))
        self.validate()

    @property
    def num_atom_types(self) -> int:
        return len(self.atom_types)

    @property
    def num_orbitals(self) -> int:
        return len(self.orbitals)

    @property
    def target_slots(self) -> int:
        return self.num_orbitals**2

    def validate(self) -> None:
        if self.schema_version != MODEL_CONFIG_VERSION:
            raise ModelConfigError(
                f"schema_version must be {MODEL_CONFIG_VERSION!r}, "
                f"got {self.schema_version!r}"
            )
        if self.input_contract_version != INPUT_CONTRACT_VERSION:
            raise ModelConfigError(
                f"input_contract_version must be {INPUT_CONTRACT_VERSION!r}, "
                f"got {self.input_contract_version!r}"
            )
        _one_of("precision", self.precision, ("float32", "float64"))
        if not isinstance(self.enforce_real_hamiltonian_symmetry, bool):
            raise ModelConfigError(
                "enforce_real_hamiltonian_symmetry must be true or false"
            )
        if not self.atom_types or len(set(self.atom_types)) != len(self.atom_types):
            raise ModelConfigError("atom_types must be non-empty and unique")
        if not self.orbitals or len(set(self.orbitals)) != len(self.orbitals):
            raise ModelConfigError("orbitals must be non-empty and unique")
        if self.charge_transfer.enabled:
            if len(self.charge_transfer.neutral_stoichiometry) != self.num_atom_types:
                raise ModelConfigError(
                    "charge_transfer.neutral_stoichiometry must align with atom_types"
                )
            self._validate_initial_charges()

        retain_les_architecture = (
            self.ewald.enabled
            or self.charge_transfer.enabled
            or (
                self.multipole.enabled
                and self.multipole.response_order > 0
            )
            or self.induction.enabled
        )
        if retain_les_architecture:
            if (
                self.ewald.source_mode == "charge_transfer"
                and not self.charge_transfer.enabled
            ):
                raise ModelConfigError(
                    "ewald.source_mode='charge_transfer' requires "
                    "charge_transfer.enabled=true"
                )
            if (
                self.ewald.source_mode == "node_mlp"
                and self.charge_transfer.enabled
            ):
                raise ModelConfigError(
                    "ewald.source_mode='node_mlp' requires "
                    "charge_transfer.enabled=false"
                )
        if self.charge_transfer.enabled:
            if self.charge_transfer.charge_channels != self.ewald.source_dim:
                raise ModelConfigError(
                    "charge_transfer.charge_channels must equal ewald.source_dim"
                )
            if self.charge_transfer.mode == "layerwise_edge":
                if self.ewald.update_each_layer:
                    raise ModelConfigError(
                        "layerwise charge transfer requires ewald.update_each_layer=false"
                    )
                if self.ewald.final_onsite_mode != "scalar_no_response":
                    raise ModelConfigError(
                        "layerwise charge transfer requires "
                        "ewald.final_onsite_mode='scalar_no_response'"
                    )
        if self.multipole.enabled and self.multipole.response_order > 0:
            if not self.ewald.compute_electric_field:
                raise ModelConfigError(
                    "positive multipole.response_order requires "
                    "ewald.compute_electric_field=true"
                )
        if self.induction.enabled:
            if self.ewald.source_dim != 1:
                raise ModelConfigError(
                    "one-pass induction currently requires ewald.source_dim=1"
                )
            if self.induction.order == 1 and not self.ewald.compute_electric_field:
                raise ModelConfigError(
                    "induction.order=1 requires ewald.compute_electric_field=true"
                )

    def _validate_initial_charges(self) -> None:
        charges = self.charge_transfer.initial_element_charges
        if charges is None:
            return
        if charges and isinstance(charges[0], tuple):
            shape_ok = (
                len(charges) == self.num_atom_types
                and all(
                    len(row) == self.charge_transfer.charge_channels
                    for row in charges
                )
            )
        else:
            shape_ok = (
                self.charge_transfer.charge_channels == 1
                and len(charges) == self.num_atom_types
            )
        if not shape_ok:
            raise ModelConfigError(
                "charge_transfer.initial_element_charges must have shape "
                f"[{self.num_atom_types}, "
                f"{self.charge_transfer.charge_channels}]"
            )

    def validate_graph(
        self,
        graph: Any,
        *,
        require_targets: bool = False,
    ) -> ContractSummary:
        """Validate a graph or PyG Batch against this exact model config."""
        summary = validate_model_batch(
            graph,
            require_targets=require_targets,
            precision=self.precision,
            expected_target_slots=self.target_slots,
        )
        if self.rmn.enabled and require_targets:
            # Keep the base contract independent of task heads, but make the
            # configured training dataset fail early when RMN labels are absent.
            from .batch_contract import position_targets_from_graph

            position_targets_from_graph(
                graph,
                precision=self.precision,
                expected_target_slots=self.target_slots,
            )
        return summary

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serializable nested mapping."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ModelConfig":
        """Build from a strict nested mapping; unknown keys are rejected."""
        if not isinstance(raw, Mapping):
            raise ModelConfigError(
                f"model config root must be a mapping, got {type(raw).__name__}"
            )
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ModelConfigError(f"unknown model config keys: {unknown}")

        kwargs = dict(raw)
        sections = {
            "backbone": BackboneConfig,
            "ewald": EwaldConfig,
            "charge_transfer": ChargeTransferConfig,
            "multipole": MultipoleResponseConfig,
            "induction": InductionConfig,
            "rmn": RmnConfig,
            "cell_correction": CellCorrectionConfig,
        }
        for name, section_type in sections.items():
            if name in kwargs:
                kwargs[name] = _section_from_dict(section_type, kwargs[name], name)
        try:
            return cls(**kwargs)
        except TypeError as exc:
            raise ModelConfigError(f"invalid model config: {exc}") from exc


SectionT = TypeVar(
    "SectionT",
    BackboneConfig,
    EwaldConfig,
    ChargeTransferConfig,
    MultipoleResponseConfig,
    InductionConfig,
    RmnConfig,
    CellCorrectionConfig,
)


def _section_from_dict(
    section_type: type[SectionT],
    raw: Any,
    section_name: str,
) -> SectionT:
    if not isinstance(raw, Mapping):
        raise ModelConfigError(
            f"{section_name} must be a mapping, got {type(raw).__name__}"
        )
    allowed = {item.name for item in fields(section_type)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ModelConfigError(
            f"unknown {section_name} config keys: {unknown}"
        )
    try:
        return section_type(**dict(raw))
    except TypeError as exc:
        raise ModelConfigError(f"invalid {section_name} config: {exc}") from exc


def load_model_config(path: str | Path) -> ModelConfig:
    """Load strict JSON or YAML into :class:`ModelConfig`."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"model config does not exist: {config_path}")
    suffix = config_path.suffix.lower()
    text = config_path.read_text(encoding="utf-8")
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load YAML model config") from exc
        raw = yaml.safe_load(text)
    else:
        raise ModelConfigError(
            f"model config must use .json, .yaml, or .yml, got {suffix!r}"
        )
    return ModelConfig.from_dict(raw)
