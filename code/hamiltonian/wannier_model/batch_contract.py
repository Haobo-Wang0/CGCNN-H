"""Executable contract between prepared PyG graphs and the Wannier model.

The data-preparation schema is intentionally broader than the model interface.
This module selects only model inputs, validates training targets separately,
and normalizes PyG's concatenated graph-level tensors without mutating data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch


CONTRACT_VERSION = "wannier_model_input_v1"
DEFAULT_PRECISION: Literal["float32", "float64"] = "float32"
DEFAULT_TARGET_SLOTS = 16
REFERENCE_CELL_VOLUME_A3 = 6.28902**3

MODEL_GRAPH_FIELDS = (
    "node_fea",
    "cart_coords",
    "lattice",
    "edge_index_hr",
    "edge_atom_cell_hr",
    "edge_index_mp",
    "edge_atom_cell_mp",
    "edge_index_mp_virtual",
    "edge_atom_cell_mp_virtual",
)
CELL_VOLUME_SOURCE_FIELDS = ("volume_delta_6p289", "cell_abc_volume_min")

TRAINING_TARGET_FIELDS = (
    "atom_has_wannier",
    "hr_edge_flat_re",
    "hr_edge_mask",
    "hr_edge_loss_mask",
    "hr_onsite_flat_re",
    "hr_onsite_mask",
    "hr_onsite_loss_mask",
)

# These remain useful in prepared data but are never passed to model.forward.
AUXILIARY_GRAPH_FIELDS = (
    "orb2atom",
    "orb_name_ids",
    "cell_lattice_min",
    "cell_abc_volume_min",
    "electrostatic_reference_lattice",
    "source_pbe_kgrid",
    "energy",
    "forces",
)

PROVENANCE_FIELDS = (
    "sample_id",
    "graph_schema_version",
    "graph_builder_version",
    "graph_precision",
)


class BatchContractError(ValueError):
    """Raised when a graph cannot be passed safely to the model or loss."""


@dataclass(frozen=True)
class ModelInputs:
    """Canonical tensors accepted by the Wannier model.

    ``lattice`` always uses shape ``[B, 3, 3]`` here, even though PyG stores
    a single graph as ``[3, 3]`` and collates it as ``[3 * B, 3]``. Periodic
    cell offsets remain int64 until geometry code combines them with
    floating-point lattice vectors.
    """

    pos: torch.Tensor
    atom_attr: torch.Tensor
    lattice: torch.Tensor
    batch: torch.Tensor
    edge_index_hr: torch.Tensor
    edge_atom_cell_hr: torch.Tensor
    edge_index: torch.Tensor
    edge_atom_cell: torch.Tensor
    edge_index_virtual: torch.Tensor
    edge_atom_cell_virtual: torch.Tensor
    volume_delta_6p289: torch.Tensor

    def as_kwargs(self) -> dict[str, torch.Tensor]:
        """Return the stable keyword interface used by ``model.forward``."""
        return {
            "pos": self.pos,
            "atom_attr": self.atom_attr,
            "lattice": self.lattice,
            "batch": self.batch,
            "edge_index_hr": self.edge_index_hr,
            "edge_atom_cell_hr": self.edge_atom_cell_hr,
            "edge_index": self.edge_index,
            "edge_atom_cell": self.edge_atom_cell,
            "edge_index_virtual": self.edge_index_virtual,
            "edge_atom_cell_virtual": self.edge_atom_cell_virtual,
            "volume_delta_6p289": self.volume_delta_6p289,
        }


@dataclass(frozen=True)
class WannierTargets:
    """Hamiltonian labels consumed by the training loss, not by the model."""

    atom_has_wannier: torch.Tensor
    edge_values: torch.Tensor
    edge_observed_mask: torch.Tensor
    edge_loss_mask: torch.Tensor
    onsite_values: torch.Tensor
    onsite_observed_mask: torch.Tensor
    onsite_loss_mask: torch.Tensor


@dataclass(frozen=True)
class PositionMatrixTargets:
    """Real Cartesian rmn labels and masks, with Angstrom units."""

    edge_values: torch.Tensor
    edge_observed_mask: torch.Tensor
    edge_loss_mask: torch.Tensor
    onsite_values: torch.Tensor
    onsite_observed_mask: torch.Tensor
    onsite_loss_mask: torch.Tensor


@dataclass(frozen=True)
class ContractSummary:
    """Small validation result suitable for logs and smoke tests."""

    contract_version: str
    precision: str
    num_graphs: int
    num_nodes: int
    num_hr_edges: int
    num_mp_edges: int
    num_virtual_edges: int
    target_slots: int | None


def _has(container: Any, name: str) -> bool:
    if isinstance(container, Mapping):
        return name in container and container[name] is not None
    return hasattr(container, name) and getattr(container, name) is not None


def _get(container: Any, name: str) -> Any:
    if isinstance(container, Mapping):
        return container[name]
    return getattr(container, name)


def _sample_context(container: Any) -> str:
    if not _has(container, "sample_id"):
        return ""
    sample_id = _get(container, "sample_id")
    if isinstance(sample_id, (list, tuple)):
        preview = ", ".join(str(value) for value in sample_id[:3])
        if len(sample_id) > 3:
            preview += ", ..."
        return f" | samples=[{preview}]"
    return f" | sample={sample_id}"


def _fail(container: Any, message: str) -> None:
    raise BatchContractError(message + _sample_context(container))


def _require_tensor(container: Any, name: str) -> torch.Tensor:
    value = _get(container, name)
    if not isinstance(value, torch.Tensor):
        _fail(container, f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _precision_dtype(
    container: Any,
    precision: Literal["float32", "float64"],
) -> torch.dtype:
    try:
        dtype = {"float32": torch.float32, "float64": torch.float64}[precision]
    except KeyError:
        _fail(container, f"precision must be 'float32' or 'float64', got {precision!r}")

    if _has(container, "graph_precision"):
        metadata = _get(container, "graph_precision")
        values = metadata if isinstance(metadata, (list, tuple)) else [metadata]
        mismatched = [value for value in values if str(value) != precision]
        if mismatched:
            _fail(
                container,
                "graph_precision metadata disagrees with requested precision: "
                f"requested={precision}, metadata={values}",
            )
    return dtype


def _validate_float(
    container: Any,
    name: str,
    expected_dtype: torch.dtype,
) -> torch.Tensor:
    value = _require_tensor(container, name)
    if value.dtype != expected_dtype:
        _fail(container, f"{name} must use {expected_dtype}, got {value.dtype}")
    if not bool(torch.isfinite(value).all()):
        _fail(container, f"{name} contains NaN or Inf")
    return value


def _validate_long(container: Any, name: str) -> torch.Tensor:
    value = _require_tensor(container, name)
    if value.dtype != torch.long:
        _fail(container, f"{name} must use torch.int64, got {value.dtype}")
    return value


def _batch_vector(
    container: Any,
    num_nodes: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if not _has(container, "batch"):
        return torch.zeros(num_nodes, dtype=torch.long, device=device), 1

    batch = _validate_long(container, "batch")
    if tuple(batch.shape) != (num_nodes,):
        _fail(container, f"batch must have shape ({num_nodes},), got {tuple(batch.shape)}")
    if batch.device != device:
        _fail(container, f"batch is on {batch.device}, expected {device}")
    if int(batch.min()) < 0:
        _fail(container, "batch contains a negative graph index")
    if batch.numel() > 1 and bool((batch[1:] < batch[:-1]).any()):
        _fail(container, "batch graph indices must be non-decreasing")

    num_graphs = int(batch.max()) + 1
    expected = torch.arange(num_graphs, device=device)
    if not torch.equal(torch.unique(batch), expected):
        _fail(container, "batch graph indices must be contiguous from 0")
    return batch, num_graphs


def _normalize_lattice(
    container: Any,
    name: str,
    value: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    if value.ndim == 2 and tuple(value.shape) == (3 * num_graphs, 3):
        return value.reshape(num_graphs, 3, 3)
    if value.ndim == 3 and tuple(value.shape) == (num_graphs, 3, 3):
        return value
    _fail(
        container,
        f"{name} must have shape ({3 * num_graphs}, 3) or "
        f"({num_graphs}, 3, 3), got {tuple(value.shape)}",
    )


def _validate_edge_pair(
    container: Any,
    prefix: str,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    index_name = f"edge_index_{prefix}"
    cell_name = f"edge_atom_cell_{prefix}"
    edge_index = _validate_long(container, index_name)
    edge_cell = _validate_long(container, cell_name)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        _fail(container, f"{index_name} must have shape [2, E], got {tuple(edge_index.shape)}")
    expected_cell_shape = (int(edge_index.shape[1]), 3)
    if tuple(edge_cell.shape) != expected_cell_shape:
        _fail(
            container,
            f"{cell_name} must have shape {expected_cell_shape}, got {tuple(edge_cell.shape)}",
        )
    if edge_index.numel() and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
    ):
        _fail(container, f"{index_name} contains an endpoint outside [0, {num_nodes})")
    return edge_index, edge_cell


def _validate_same_device(container: Any, tensors: dict[str, torch.Tensor]) -> None:
    devices = {value.device for value in tensors.values()}
    if len(devices) != 1:
        detail = ", ".join(f"{name}={value.device}" for name, value in tensors.items())
        _fail(container, f"all contract tensors must share one device: {detail}")


def _volume_delta_6p289(
    graph: Any,
    *,
    num_graphs: int,
    expected_dtype: torch.dtype,
) -> torch.Tensor:
    """Return the one scalar per graph consumed by the volume cell head.

    New graphs may store the scalar directly. Existing prepared graphs store
    ``[a, b, c, cos(alpha), cos(beta), cos(gamma), volume]``; only their last
    column is needed here. The model therefore never receives the redundant
    seven-dimensional representation.
    """
    has_explicit = _has(graph, "volume_delta_6p289")
    has_abc_volume = _has(graph, "cell_abc_volume_min")
    if not any(_has(graph, name) for name in CELL_VOLUME_SOURCE_FIELDS):
        _fail(
            graph,
            "missing cell-volume input: expected volume_delta_6p289 [B, 1] "
            "or cell_abc_volume_min [B, 7]",
        )

    explicit = None
    if has_explicit:
        explicit = _validate_float(graph, "volume_delta_6p289", expected_dtype)
        if explicit.ndim == 1:
            explicit = explicit.reshape(-1, 1)
        if tuple(explicit.shape) != (num_graphs, 1):
            _fail(
                graph,
                "volume_delta_6p289 must have shape "
                f"({num_graphs}, 1), got {tuple(explicit.shape)}",
            )

    derived = None
    if has_abc_volume:
        abc_volume = _validate_float(graph, "cell_abc_volume_min", expected_dtype)
        if abc_volume.ndim == 1 and num_graphs == 1:
            abc_volume = abc_volume.reshape(1, -1)
        if tuple(abc_volume.shape) != (num_graphs, 7):
            _fail(
                graph,
                "cell_abc_volume_min must contain "
                "[a, b, c, cos(alpha), cos(beta), cos(gamma), volume] with shape "
                f"({num_graphs}, 7), got {tuple(abc_volume.shape)}",
            )
        derived = (
            abc_volume[:, 6:7]
            - abc_volume.new_tensor(REFERENCE_CELL_VOLUME_A3)
        )

    if explicit is not None and derived is not None:
        if explicit.device != derived.device:
            _fail(
                graph,
                "volume_delta_6p289 and cell_abc_volume_min must share one device",
            )
        tolerance = 1e-5 if expected_dtype == torch.float32 else 1e-10
        if not torch.allclose(explicit, derived, rtol=tolerance, atol=tolerance):
            max_error = float(torch.max(torch.abs(explicit - derived)).item())
            _fail(
                graph,
                "volume_delta_6p289 disagrees with "
                f"cell_abc_volume_min[:, 6] - 6.28902^3 (max error {max_error:.6g} A^3)",
            )

    if explicit is not None:
        return explicit
    assert derived is not None
    return derived


def _validated_contract(
    graph: Any,
    *,
    require_targets: bool,
    precision: Literal["float32", "float64"],
    expected_target_slots: int,
) -> tuple[ModelInputs, WannierTargets | None, ContractSummary]:
    required = list(MODEL_GRAPH_FIELDS)
    if require_targets:
        required.extend(TRAINING_TARGET_FIELDS)
    missing = [name for name in required if not _has(graph, name)]
    if missing:
        _fail(graph, f"missing required contract fields: {missing}")
    if expected_target_slots <= 0:
        _fail(graph, f"expected_target_slots must be positive, got {expected_target_slots}")

    float_dtype = _precision_dtype(graph, precision)
    node_fea = _validate_long(graph, "node_fea")
    if node_fea.ndim != 1 or node_fea.numel() == 0:
        _fail(graph, f"node_fea must be non-empty with shape [N], got {tuple(node_fea.shape)}")
    if int(node_fea.min()) < 0:
        _fail(graph, "node_fea contains a negative atom-type index")
    num_nodes = int(node_fea.numel())

    pos = _validate_float(graph, "cart_coords", float_dtype)
    if tuple(pos.shape) != (num_nodes, 3):
        _fail(graph, f"cart_coords must have shape ({num_nodes}, 3), got {tuple(pos.shape)}")
    batch, num_graphs = _batch_vector(graph, num_nodes, pos.device)

    lattice_raw = _validate_float(graph, "lattice", float_dtype)
    lattice = _normalize_lattice(graph, "lattice", lattice_raw, num_graphs)

    volume_delta = _volume_delta_6p289(
        graph,
        num_graphs=num_graphs,
        expected_dtype=float_dtype,
    )

    edge_index_hr, edge_cell_hr = _validate_edge_pair(graph, "hr", num_nodes)
    edge_index_mp, edge_cell_mp = _validate_edge_pair(graph, "mp", num_nodes)
    edge_index_virtual, edge_cell_virtual = _validate_edge_pair(
        graph, "mp_virtual", num_nodes
    )

    model_tensors = {
        "node_fea": node_fea,
        "cart_coords": pos,
        "lattice": lattice,
        "batch": batch,
        "edge_index_hr": edge_index_hr,
        "edge_atom_cell_hr": edge_cell_hr,
        "edge_index_mp": edge_index_mp,
        "edge_atom_cell_mp": edge_cell_mp,
        "edge_index_mp_virtual": edge_index_virtual,
        "edge_atom_cell_mp_virtual": edge_cell_virtual,
        "volume_delta_6p289": volume_delta,
    }
    _validate_same_device(graph, model_tensors)

    inputs = ModelInputs(
        pos=pos,
        atom_attr=node_fea,
        lattice=lattice,
        batch=batch,
        edge_index_hr=edge_index_hr,
        edge_atom_cell_hr=edge_cell_hr,
        edge_index=edge_index_mp,
        edge_atom_cell=edge_cell_mp,
        edge_index_virtual=edge_index_virtual,
        edge_atom_cell_virtual=edge_cell_virtual,
        volume_delta_6p289=volume_delta,
    )

    targets = None
    target_slots = None
    if require_targets:
        atom_has = _require_tensor(graph, "atom_has_wannier")
        if atom_has.dtype != torch.bool or tuple(atom_has.shape) != (num_nodes,):
            _fail(
                graph,
                f"atom_has_wannier must be bool with shape ({num_nodes},), "
                f"got dtype={atom_has.dtype}, shape={tuple(atom_has.shape)}",
            )

        edge_values = _validate_float(graph, "hr_edge_flat_re", float_dtype)
        onsite_values = _validate_float(graph, "hr_onsite_flat_re", float_dtype)
        expected_edge_shape = (int(edge_index_hr.shape[1]), expected_target_slots)
        expected_onsite_shape = (num_nodes, expected_target_slots)
        if tuple(edge_values.shape) != expected_edge_shape:
            _fail(
                graph,
                f"hr_edge_flat_re must have shape {expected_edge_shape}, "
                f"got {tuple(edge_values.shape)}",
            )
        if tuple(onsite_values.shape) != expected_onsite_shape:
            _fail(
                graph,
                f"hr_onsite_flat_re must have shape {expected_onsite_shape}, "
                f"got {tuple(onsite_values.shape)}",
            )
        orbital_types = math.isqrt(expected_target_slots)
        if orbital_types * orbital_types != expected_target_slots:
            _fail(
                graph,
                f"expected_target_slots={expected_target_slots} is not a square matrix size",
            )

        masks: dict[str, torch.Tensor] = {}
        for name, expected_shape in (
            ("hr_edge_mask", expected_edge_shape),
            ("hr_edge_loss_mask", expected_edge_shape),
            ("hr_onsite_mask", expected_onsite_shape),
            ("hr_onsite_loss_mask", expected_onsite_shape),
        ):
            mask = _require_tensor(graph, name)
            if mask.dtype != torch.bool or tuple(mask.shape) != expected_shape:
                _fail(
                    graph,
                    f"{name} must be bool with shape {expected_shape}, "
                    f"got dtype={mask.dtype}, shape={tuple(mask.shape)}",
                )
            masks[name] = mask

        target_tensors = {
            "atom_has_wannier": atom_has,
            "hr_edge_flat_re": edge_values,
            "hr_onsite_flat_re": onsite_values,
            **masks,
        }
        _validate_same_device(graph, {**model_tensors, **target_tensors})
        if bool((masks["hr_edge_loss_mask"] & ~masks["hr_edge_mask"]).any()):
            _fail(graph, "hr_edge_loss_mask selects entries absent from hr_edge_mask")
        if bool((masks["hr_onsite_loss_mask"] & ~masks["hr_onsite_mask"]).any()):
            _fail(graph, "hr_onsite_loss_mask selects entries absent from hr_onsite_mask")

        targets = WannierTargets(
            atom_has_wannier=atom_has,
            edge_values=edge_values,
            edge_observed_mask=masks["hr_edge_mask"],
            edge_loss_mask=masks["hr_edge_loss_mask"],
            onsite_values=onsite_values,
            onsite_observed_mask=masks["hr_onsite_mask"],
            onsite_loss_mask=masks["hr_onsite_loss_mask"],
        )
        target_slots = expected_target_slots

    summary = ContractSummary(
        contract_version=CONTRACT_VERSION,
        precision=precision,
        num_graphs=num_graphs,
        num_nodes=num_nodes,
        num_hr_edges=int(edge_index_hr.shape[1]),
        num_mp_edges=int(edge_index_mp.shape[1]),
        num_virtual_edges=int(edge_index_virtual.shape[1]),
        target_slots=target_slots,
    )
    return inputs, targets, summary


def validate_model_batch(
    graph: Any,
    *,
    require_targets: bool = False,
    precision: Literal["float32", "float64"] = DEFAULT_PRECISION,
    expected_target_slots: int = DEFAULT_TARGET_SLOTS,
) -> ContractSummary:
    """Validate one PyG ``Data``/``Batch`` or compatible mapping.

    Set ``require_targets=True`` for training and labeled evaluation. Inference
    only checks fields consumed by the model. The function never mutates,
    casts, transfers, or fills missing graph fields.
    """
    _, _, summary = _validated_contract(
        graph,
        require_targets=require_targets,
        precision=precision,
        expected_target_slots=expected_target_slots,
    )
    return summary


def model_inputs_from_graph(
    graph: Any,
    *,
    precision: Literal["float32", "float64"] = DEFAULT_PRECISION,
) -> ModelInputs:
    """Validate and adapt graph field names to the fixed model interface."""
    inputs, _, _ = _validated_contract(
        graph,
        require_targets=False,
        precision=precision,
        expected_target_slots=DEFAULT_TARGET_SLOTS,
    )
    return inputs


def wannier_targets_from_graph(
    graph: Any,
    *,
    precision: Literal["float32", "float64"] = DEFAULT_PRECISION,
    expected_target_slots: int = DEFAULT_TARGET_SLOTS,
) -> WannierTargets:
    """Validate and extract labels for the Hamiltonian loss."""
    _, targets, _ = _validated_contract(
        graph,
        require_targets=True,
        precision=precision,
        expected_target_slots=expected_target_slots,
    )
    assert targets is not None
    return targets


def position_targets_from_graph(
    graph: Any,
    *,
    precision: Literal["float32", "float64"] = DEFAULT_PRECISION,
    expected_target_slots: int = DEFAULT_TARGET_SLOTS,
) -> PositionMatrixTargets:
    """Validate and extract real Cartesian rmn labels from Model_V2 fields."""
    inputs, _, _ = _validated_contract(
        graph,
        require_targets=False,
        precision=precision,
        expected_target_slots=expected_target_slots,
    )
    if expected_target_slots <= 0:
        _fail(graph, "expected_target_slots must be positive")
    dtype = _precision_dtype(graph, precision)
    num_nodes = int(inputs.pos.shape[0])
    num_edges = int(inputs.edge_index_hr.shape[1])
    edge_shape = (num_edges, expected_target_slots, 3)
    onsite_shape = (num_nodes, expected_target_slots, 3)
    edge_values = _validate_float(graph, "r_edge_flat_re", dtype)
    onsite_values = _validate_float(graph, "r_onsite_flat_re", dtype)
    for name, value, expected in (
        ("r_edge_flat_re", edge_values, edge_shape),
        ("r_onsite_flat_re", onsite_values, onsite_shape),
    ):
        if tuple(value.shape) != expected:
            _fail(graph, f"{name} must have shape {expected}, got {tuple(value.shape)}")
    masks: dict[str, torch.Tensor] = {}
    for name, expected in (
        ("r_edge_mask", edge_shape[:2]),
        ("r_edge_loss_mask", edge_shape[:2]),
        ("r_onsite_mask", onsite_shape[:2]),
        ("r_onsite_loss_mask", onsite_shape[:2]),
    ):
        value = _require_tensor(graph, name)
        if value.dtype != torch.bool or tuple(value.shape) != expected:
            _fail(
                graph,
                f"{name} must be bool with shape {expected}, "
                f"got dtype={value.dtype}, shape={tuple(value.shape)}",
            )
        masks[name] = value
    if bool((masks["r_edge_loss_mask"] & ~masks["r_edge_mask"]).any()):
        _fail(graph, "r_edge_loss_mask selects entries absent from r_edge_mask")
    if bool((masks["r_onsite_loss_mask"] & ~masks["r_onsite_mask"]).any()):
        _fail(graph, "r_onsite_loss_mask selects entries absent from r_onsite_mask")
    _validate_same_device(
        graph,
        {
            "r_edge_flat_re": edge_values,
            "r_onsite_flat_re": onsite_values,
            **masks,
        },
    )
    return PositionMatrixTargets(
        edge_values=edge_values,
        edge_observed_mask=masks["r_edge_mask"],
        edge_loss_mask=masks["r_edge_loss_mask"],
        onsite_values=onsite_values,
        onsite_observed_mask=masks["r_onsite_mask"],
        onsite_loss_mask=masks["r_onsite_loss_mask"],
    )
