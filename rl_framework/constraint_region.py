"""Configuration, layout, costs, and diagnostics for regional constraints.

This module contains no learning code.  It defines the environment/learner
contract so reward-only DDPG and constrained DDPG cannot silently disagree
about distance, cost meaning, or replay schemas.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


OPTICS_KEYS = ("alphax", "betax", "alphay", "betay")
OPTICS_LOG_FIELDS = tuple(
    f"{key}_{field}"
    for key in OPTICS_KEYS
    for field in ("measured", "target", "tolerance", "error_in_tolerances", "passes")
)
CONSTRAINT_SCHEMA_VERSION = 1
REPLAY_SCHEMA_VERSION = "constraint_region_replay_v1"
DEFAULT_OPTICS_COST = "normalized_absolute_error"
OPTICS_COST_BUDGETS = {
    DEFAULT_OPTICS_COST: 1.0,
    "legacy_log_hinge": 0.0,
    "normalized_squared_error": 1.0,
}


def survivor_particle_optics(
    particles: Sequence[Sequence[float]],
    *,
    corrected: bool = True,
    max_condition: float = 1e10,
):
    """Calculate alpha/beta from surviving x,xp,y,yp,p coordinates.

    This is the framework-local form of the already validated LK6 endpoint
    convention.  Keeping it here prevents run-directory changes from affecting
    imports while retaining the independent SDDS comparison in the wrapper.
    """

    values = np.asarray(particles, dtype=float)
    if values.ndim != 2 or values.shape[1] != 5 or len(values) < 4:
        raise ValueError("insufficient_coordinates")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite_coordinates")
    coordinates = values[:, :4] - values[:, :4].mean(axis=0)
    momentum = values[:, 4]
    if abs(momentum.mean()) < 1e-15:
        raise ValueError("zero_mean_momentum")
    delta = (momentum - momentum.mean()) / momentum.mean()
    dispersion = np.zeros(4)
    variance = np.mean(delta ** 2)
    if corrected and variance > 1e-24:
        dispersion = np.mean(coordinates * delta[:, None], axis=0) / variance
        coordinates = coordinates - delta[:, None] * dispersion
    optics, conditions, emittances = [], [], []
    for indices in ((0, 1), (2, 3)):
        covariance = coordinates[:, indices].T @ coordinates[:, indices] / len(coordinates)
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[0] <= 0:
            raise ValueError("singular_covariance")
        condition = float(eigenvalues[-1] / eigenvalues[0])
        if condition > max_condition:
            raise ValueError("ill_conditioned_covariance")
        emittance = float(np.sqrt(np.linalg.det(covariance)))
        if not math.isfinite(emittance) or emittance <= 0:
            raise ValueError("invalid_emittance")
        optics.extend(
            [-covariance[0, 1] / emittance, covariance[0, 0] / emittance]
        )
        conditions.append(condition)
        emittances.append(emittance)
    return np.asarray(optics), conditions, emittances, dispersion.tolist()


@dataclass(frozen=True)
class ConstraintSpec:
    """Validated user configuration for one four-component optics boundary."""

    enabled: bool
    mode: str
    target_element: str | None = None
    target_occurrence: int | None = None
    measurement_side: str | None = None
    target_watch_name: str | None = None
    region_size: int = 0
    keys: tuple[str, ...] = OPTICS_KEYS
    targets: tuple[float, ...] = ()
    tolerances: tuple[float, ...] = ()
    minimum_surviving_particles: int = 1
    corrected: bool = True
    max_covariance_condition: float = 1e10
    learning_signal: str = DEFAULT_OPTICS_COST
    budgets: tuple[float, ...] = ()
    invalid_sentinel: tuple[float, ...] = ()
    cost_discount: float = 1.0
    preview_enabled: bool = False
    preview_usage: str = "logging_diagnostics_only"

    @property
    def specification_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ConstraintLayout:
    """Resolved position in controllable-decision rather than element units."""

    enabled: bool
    target_element: str | None
    target_occurrence: int | None
    target_watch_name: str | None
    total_controllable_decisions: int
    controls_before_constraint: int | None
    constraint_region_size: int
    controllable_names: tuple[str, ...] = ()

    @property
    def layout_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def controls_to_constraint(self, step_index: int) -> int | None:
        if not self.enabled or self.controls_before_constraint is None:
            return None
        return int(self.controls_before_constraint - int(step_index))

    def is_active(self, step_index: int) -> bool:
        distance = self.controls_to_constraint(step_index)
        return bool(
            distance is not None
            and 0 < distance <= self.constraint_region_size
        )

    def normalized_distance(self, step_index: int) -> float:
        distance = self.controls_to_constraint(step_index)
        if distance is None:
            return 0.0
        denominator = max(int(self.controls_before_constraint or 0), 1)
        return float(distance / denominator)


def _float_vector(section: Mapping[str, Any], name: str) -> tuple[float, ...]:
    value = section.get(name)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"optimization.{name} must be a list")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"optimization.{name} must contain numbers") from exc
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"optimization.{name} must contain only finite numbers")
    return result


def parse_constraint_spec(
    config: Mapping[str, Any] | ConstraintSpec | None,
) -> ConstraintSpec:
    """Validate the optional ``optimization`` section.

    A missing section and explicit ``mode=reward_only`` are both disabled and
    preserve the original 59-value environment contract.
    """

    if isinstance(config, ConstraintSpec):
        return config
    raw = dict(config or {})
    mode = str(raw.get("mode", "reward_only")).strip().lower()
    if mode not in {"reward_only", "lagrangian"}:
        raise ValueError("optimization.mode must be 'reward_only' or 'lagrangian'")
    if mode == "reward_only":
        return ConstraintSpec(enabled=False, mode=mode)

    location = raw.get("measurement_location")
    if not isinstance(location, Mapping):
        raise ValueError("optimization.measurement_location is required")
    target = str(location.get("element", "")).strip()
    if not target:
        raise ValueError("optimization.measurement_location.element is required")
    occurrence = location.get("occurrence", 1)
    if isinstance(occurrence, bool) or not isinstance(occurrence, int) or occurrence < 1:
        raise ValueError("measurement_location.occurrence must be a positive integer")
    side = str(location.get("side", "after")).strip().lower()
    if side != "after":
        raise ValueError("constraint-region version 1 supports only side='after'")

    region = raw.get("constraint_region")
    if not isinstance(region, Mapping):
        raise ValueError("optimization.constraint_region is required")
    region_size = region.get("size_in_controllable_decisions")
    if isinstance(region_size, bool) or not isinstance(region_size, int) or region_size < 0:
        raise ValueError("constraint region size must be a non-negative integer")

    features = raw.get("observation_features", {})
    if not isinstance(features, Mapping):
        raise ValueError("optimization.observation_features must be an object")
    if not bool(features.get("include_normalized_distance", True)):
        raise ValueError("version 1 requires include_normalized_distance=true")
    if not bool(features.get("include_active_flag", True)):
        raise ValueError("version 1 requires include_active_flag=true")

    optics = raw.get("optics_constraints")
    if not isinstance(optics, Mapping):
        raise ValueError("optimization.optics_constraints is required")
    keys = tuple(str(item) for item in optics.get("keys", ()))
    if keys != OPTICS_KEYS:
        raise ValueError(f"optics_constraints.keys must be {list(OPTICS_KEYS)}")
    targets = _float_vector(optics, "targets")
    if "relative_tolerance" in optics:
        if "tolerances" in optics:
            raise ValueError("specify either relative_tolerance or absolute tolerances")
        fraction = optics["relative_tolerance"]
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or fraction <= 0:
            raise ValueError("relative_tolerance must be a positive finite fraction")
        if any(t == 0 for t in targets):
            raise ValueError("relative_tolerance requires nonzero targets; supply absolute tolerances for a zero target")
        tolerances = tuple(abs(t) * fraction for t in targets)
    else:
        tolerances = _float_vector(optics, "tolerances")
    minimum = optics.get("minimum_surviving_particles", 1)
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
        raise ValueError("minimum_surviving_particles must be a positive integer")
    if any(not math.isfinite(value) or value <= 0 for value in tolerances):
        raise ValueError("all optics tolerances must be positive")

    cost = raw.get("cost")
    if not isinstance(cost, Mapping):
        raise ValueError("optimization.cost is required")
    signal = str(cost.get("learning_signal", DEFAULT_OPTICS_COST))
    if signal not in OPTICS_COST_BUDGETS:
        raise ValueError(f"optimization.cost.learning_signal must be one of {list(OPTICS_COST_BUDGETS)}")
    budgets = (
        (OPTICS_COST_BUDGETS[signal],) * len(OPTICS_KEYS)
        if cost.get("budgets") is None else _float_vector(cost, "budgets")
    )
    sentinel = _float_vector(cost, "invalid_sentinel")
    discount = float(cost.get("discount", 1.0))
    if not math.isfinite(discount) or not 0 <= discount <= 1:
        raise ValueError("optimization.cost.discount must be in [0, 1]")

    lengths = {len(keys), len(targets), len(tolerances), len(budgets), len(sentinel)}
    if lengths != {4}:
        raise ValueError("keys, targets, tolerances, budgets, and sentinel must have length 4")
    if any(value < 0 for value in budgets + sentinel):
        raise ValueError("cost budgets and invalid sentinel values must be non-negative")

    preview = raw.get("preview", {})
    if not isinstance(preview, Mapping):
        raise ValueError("optimization.preview must be an object")
    preview_enabled = bool(preview.get("enabled", True))
    preview_usage = str(preview.get("usage", "logging_diagnostics_only"))
    if preview_usage != "logging_diagnostics_only":
        raise ValueError("version 1 previews must be logging_diagnostics_only")

    safe_target = "".join(char if char.isalnum() or char == "_" else "_" for char in target)
    watch_name = f"constraint_WP_{safe_target}_{occurrence}"
    return ConstraintSpec(
        enabled=True,
        mode=mode,
        target_element=target,
        target_occurrence=occurrence,
        measurement_side=side,
        target_watch_name=watch_name,
        region_size=region_size,
        keys=keys,
        targets=targets,
        tolerances=tolerances,
        minimum_surviving_particles=minimum,
        corrected=bool(optics.get("corrected", True)),
        max_covariance_condition=float(optics.get("max_covariance_condition", 1e10)),
        learning_signal=signal,
        budgets=budgets,
        invalid_sentinel=sentinel,
        cost_discount=discount,
        preview_enabled=preview_enabled,
        preview_usage=preview_usage,
    )


def resolve_constraint_layout(
    graph: Sequence[Mapping[str, Any]], spec: ConstraintSpec
) -> ConstraintLayout:
    """Resolve target position using controllable occurrences only."""

    controllable = tuple(
        str(node.get("name"))
        for node in graph
        if node.get("controllable") or node.get("controllable_parameters")
    )
    if not spec.enabled:
        return ConstraintLayout(False, None, None, None, len(controllable), None, 0, controllable)

    matches = [
        index for index, node in enumerate(graph)
        if str(node.get("name", "")).casefold() == str(spec.target_element).casefold()
    ]
    occurrence = int(spec.target_occurrence or 1)
    if len(matches) < occurrence:
        raise ValueError(
            f"constraint target {spec.target_element!r} occurrence {occurrence} "
            f"was not found (found {len(matches)})"
        )
    target_index = matches[occurrence - 1]
    # The WATCH is after this occurrence. Count decisions through it, stopping
    # before the next controllable element even when passive elements intervene.
    controls_before = sum(
        1 for node in graph[:target_index + 1]
        if node.get("controllable") or node.get("controllable_parameters")
    )
    if controls_before <= 0:
        raise ValueError("no controllable decisions occur before the constraint target")
    if spec.region_size > controls_before:
        raise ValueError(
            f"constraint region size {spec.region_size} exceeds the "
            f"{controls_before} controls before the target"
        )
    return ConstraintLayout(
        True,
        spec.target_element,
        occurrence,
        spec.target_watch_name,
        len(controllable),
        controls_before,
        spec.region_size,
        controllable,
    )


def cost_components(optics: Sequence[float], spec: ConstraintSpec) -> dict[str, list[float]]:
    """Compute the selected learning cost and retain the physical error for reporting."""

    values = np.asarray(optics, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("authoritative optics must contain four finite values")
    target = np.asarray(spec.targets, dtype=np.float64)
    tolerance = np.asarray(spec.tolerances, dtype=np.float64)
    normalized_error = np.abs(values - target) / tolerance
    violation = np.maximum(0.0, normalized_error - 1.0)
    legacy_log_hinge = np.log1p(violation)
    squared_error = np.square(normalized_error)
    learning_cost = {
        DEFAULT_OPTICS_COST: normalized_error,
        "legacy_log_hinge": legacy_log_hinge,
        "normalized_squared_error": squared_error,
    }[spec.learning_signal]
    return {
        "learning_cost": learning_cost.tolist(),
        "normalized_error": normalized_error.tolist(),
        "violation": violation.tolist(),
        "legacy_log_hinge": legacy_log_hinge.tolist(),
        "normalized_squared_error": squared_error.tolist(),
    }


def zero_immediate(reason: str = "not_evaluated") -> dict[str, Any]:
    return {
        "evaluated": False,
        "optics_valid": False,
        "cost_is_sentinel": False,
        "learning_cost": [0.0] * 4,
        "normalized_error": None,
        "violation": None,
        "legacy_log_hinge": None,
        "normalized_squared_error": None,
        "authoritative_optics": None,
        "reason": reason,
    }


def sentinel_immediate(spec: ConstraintSpec, reason: str) -> dict[str, Any]:
    return {
        "evaluated": True,
        "optics_valid": False,
        "cost_is_sentinel": True,
        "learning_cost": list(spec.invalid_sentinel),
        "normalized_error": None,
        "violation": None,
        "legacy_log_hinge": None,
        "normalized_squared_error": None,
        "authoritative_optics": None,
        "reason": str(reason),
    }


def measured_immediate(optics: Sequence[float], spec: ConstraintSpec) -> dict[str, Any]:
    components = cost_components(optics, spec)
    return {
        "evaluated": True,
        "optics_valid": True,
        "cost_is_sentinel": False,
        **components,
        "authoritative_optics": [float(value) for value in optics],
        "reason": None,
    }


def optics_log_values(immediate, targets, tolerances):
    """Expose the four endpoint measurements and their bands independently."""
    measured = immediate.get("authoritative_optics") if immediate["optics_valid"] else None
    row = {}
    for index, key in enumerate(OPTICS_KEYS):
        value = None if measured is None else measured[index]
        target, tolerance = targets[index], tolerances[index]
        error = None if value is None else abs(value - target) / tolerance
        row.update({
            f"{key}_measured": value,
            f"{key}_target": target,
            f"{key}_tolerance": tolerance,
            f"{key}_error_in_tolerances": error,
            f"{key}_passes": None if error is None else error <= 1.0,
        })
    return row


class ConstraintDiagnosticsLogger:
    """Durable transition CSV plus complete episode JSONL and summary CSV."""

    TRANSITION_FIELDS = (
        "run_id", "episode_id", "step_index", "current_control", "action",
        "reward", "terminated", "truncated", "controls_to_constraint",
        "next_controls_to_constraint", "constraint_active", "next_constraint_active",
        "target_reached", "preview_available", "preview_optics_valid",
        "preview_alphax", "preview_betax", "preview_alphay", "preview_betay",
        "preview_normalized_error_alphax", "preview_normalized_error_betax",
        "preview_normalized_error_alphay", "preview_normalized_error_betay",
        "cost_evaluated", "optics_valid", "cost_is_sentinel",
        "immediate_cost_alphax", "immediate_cost_betax", "immediate_cost_alphay",
        "immediate_cost_betay", "authoritative_alphax", "authoritative_betax",
        "authoritative_alphay", "authoritative_betay", "failure_reason",
        "number_of_particles",
    )
    SUMMARY_FIELDS = (
        "run_id", "episode_id", "total_reward", "steps", "terminated", "truncated",
        "target_reached", "optics_valid", "cost_is_sentinel", "max_learning_cost",
        "max_violation", "failure_reason", "number_of_particles",
        "behavior_lagrange_multipliers",
    )

    def __init__(self, directory: str | Path, run_id: str):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.run_id = str(run_id)
        self._episodes: dict[str, list[dict[str, Any]]] = {}
        self._transition_file, self._transition_writer = self._open_csv(
            self.directory / "constraint_transitions.csv", self.TRANSITION_FIELDS
        )
        self._summary_file, self._summary_writer = self._open_csv(
            self.directory / "constraint_episodes.csv", self.SUMMARY_FIELDS
        )
        self._jsonl = (self.directory / "constraint_episodes.jsonl").open("a", encoding="utf-8")

    @staticmethod
    def _open_csv(path: Path, fields: Sequence[str]):
        exists = path.exists() and path.stat().st_size > 0
        stream = path.open("a", newline="", encoding="utf-8")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
            stream.flush()
        return stream, writer

    @staticmethod
    def _at(values: Any, index: int) -> Any:
        return values[index] if isinstance(values, (list, tuple)) and len(values) > index else None

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """Convert numpy/path values without hiding non-finite diagnostics."""

        if isinstance(value, Mapping):
            return {
                str(key): ConstraintDiagnosticsLogger._json_safe(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [ConstraintDiagnosticsLogger._json_safe(item) for item in value]
        if isinstance(value, np.ndarray):
            return ConstraintDiagnosticsLogger._json_safe(value.tolist())
        if isinstance(value, np.generic):
            return ConstraintDiagnosticsLogger._json_safe(value.item())
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def log_transition(self, info: Mapping[str, Any], action: Sequence[float], reward: float,
                       terminated: bool, truncated: bool, current_control: str | None) -> None:
        constraint = dict(info["constraint"])
        preview = dict(constraint["preview"])
        immediate = dict(constraint["immediate"])
        preview_optics = preview.get("optics")
        preview_error = preview.get("normalized_error")
        authoritative = immediate.get("authoritative_optics")
        costs = immediate.get("learning_cost")
        row = {
            "run_id": self.run_id,
            "episode_id": constraint["episode_id"],
            "step_index": constraint["step_index"],
            "current_control": current_control,
            "action": json.dumps(np.asarray(action, dtype=float).tolist()),
            "reward": float(reward), "terminated": bool(terminated), "truncated": bool(truncated),
            "controls_to_constraint": constraint["controls_to_constraint"],
            "next_controls_to_constraint": constraint["next_controls_to_constraint"],
            "constraint_active": constraint["constraint_active"],
            "next_constraint_active": constraint["next_constraint_active"],
            "target_reached": constraint["target_reached"],
            "preview_available": preview["available"],
            "preview_optics_valid": preview["optics_valid"],
            "cost_evaluated": immediate["evaluated"], "optics_valid": immediate["optics_valid"],
            "cost_is_sentinel": immediate["cost_is_sentinel"],
            "failure_reason": immediate.get("reason") or preview.get("reason"),
            "number_of_particles": info.get("number_of_particles"),
        }
        for index, key in enumerate(OPTICS_KEYS):
            row[f"preview_{key}"] = self._at(preview_optics, index)
            row[f"preview_normalized_error_{key}"] = self._at(preview_error, index)
            row[f"immediate_cost_{key}"] = self._at(costs, index)
            row[f"authoritative_{key}"] = self._at(authoritative, index)
        self._transition_writer.writerow(row)
        self._transition_file.flush()
        self._episodes.setdefault(str(constraint["episode_id"]), []).append(
            {"row": row, "constraint": constraint}
        )

    def finish_episode(self, info: Mapping[str, Any], specification: Mapping[str, Any]) -> None:
        constraint = dict(info["constraint"])
        episode_id = str(constraint["episode_id"])
        rows = self._episodes.pop(episode_id, [])
        if not rows:
            return
        final = rows[-1]["constraint"]
        immediate = final["immediate"]
        costs = immediate.get("learning_cost") or []
        violations = immediate.get("violation") or []
        summary = {
            "run_id": self.run_id, "episode_id": episode_id,
            "total_reward": sum(float(item["row"]["reward"]) for item in rows),
            "steps": len(rows), "terminated": rows[-1]["row"]["terminated"],
            "truncated": rows[-1]["row"]["truncated"],
            "target_reached": final["target_reached"], "optics_valid": immediate["optics_valid"],
            "cost_is_sentinel": immediate["cost_is_sentinel"],
            "max_learning_cost": max(costs) if costs else None,
            "max_violation": max(violations) if violations else None,
            "failure_reason": immediate.get("reason"),
            "number_of_particles": info.get("number_of_particles"),
            "behavior_lagrange_multipliers": json.dumps(
                final.get("behavior_lagrange_multipliers")
            ),
        }
        self._summary_writer.writerow(summary)
        self._summary_file.flush()
        payload = {
            "schema_version": CONSTRAINT_SCHEMA_VERSION,
            "run_id": self.run_id,
            "episode_id": episode_id,
            "specification": dict(specification),
            "summary": summary,
            "transitions": [item["constraint"] for item in rows],
            "final_environment_info": {
                "number_of_particles": info.get("number_of_particles"),
                "initial_number_of_particles": info.get("initial_number_of_particles"),
                "dict_vars": info.get("dict_vars"),
            },
        }
        self._jsonl.write(
            json.dumps(self._json_safe(payload), allow_nan=False, sort_keys=True) + "\n"
        )
        self._jsonl.flush()

    def close(self) -> None:
        for stream in (self._transition_file, self._summary_file, self._jsonl):
            if not stream.closed:
                stream.flush()
                stream.close()

