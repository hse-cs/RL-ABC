"""Constraint-region extension of the unchanged reward-only environment."""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from gymnasium import spaces

from rl_framework.Environment import ACCElegantEnvironment
from rl_framework.Elegant_edited import ElegantWrapper
from rl_framework.Utils import nn_observation_size
from rl_framework.constraint_region import (
    CONSTRAINT_SCHEMA_VERSION,
    ConstraintDiagnosticsLogger,
    OPTICS_LOG_FIELDS,
    cost_components,
    measured_immediate,
    optics_log_values,
    parse_constraint_spec,
    sentinel_immediate,
    zero_immediate,
)


class ConstraintRegionEnvironment(ACCElegantEnvironment):
    """Add regional state and sparse physical costs without shaping reward.

    The parent environment still computes all original 59 beam/lattice features
    and the original reward.  This subclass appends only normalized distance and
    an active flag.  It deliberately keeps preview optics out of the observation
    and out of every learning target.
    """

    TERMINAL_LOG_FIELDS = ("episode_id", "elegant_bunch_seed", "lk6_particles", "lk6_optics_valid", *OPTICS_LOG_FIELDS)
    BUNCH_SEED_OFFSET = 1_000_001
    BUNCH_SEED_PERIOD = 2**27

    def __init__(
        self,
        *args,
        optimization_config: Mapping[str, Any],
        constraint_log_dir: str | Path | None = None,
        constraint_run_id: str | None = None,
        randomize_bunch_on_reset: bool = False,
        **kwargs,
    ):
        self.constraint_spec = parse_constraint_spec(optimization_config)
        if not self.constraint_spec.enabled:
            raise ValueError(
                "ConstraintRegionEnvironment requires optimization.mode='lagrangian'"
            )
        self._episode_serial = 0
        self._episode_id = ""
        self._authoritative_cost_emitted = False
        self._invalid_cost_emitted = False
        self._constraint_logger = None
        self._constraint_log_dir = constraint_log_dir
        if type(randomize_bunch_on_reset) is not bool:
            raise ValueError("bunch_sampling.randomize_on_reset must be boolean")
        if randomize_bunch_on_reset and not kwargs.get("set_initial_particles", True):
            raise ValueError("Randomized bunches require a generated bunched_beam")
        self.randomize_bunch_on_reset = randomize_bunch_on_reset
        self.bunch_reset_count = 0
        self._initialize_bunch_sequence(int(kwargs.get("seed", 0)))
        run_prefix = str(constraint_run_id or "constraint")
        self._constraint_run_id = (
            f"{run_prefix}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        )
        super().__init__(*args, **kwargs)
        self.constraint_layout = self.wrapper.constraint_layout
        self.observation_shape = nn_observation_size(self.n_bins) + 2
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_shape,),
            dtype=np.float32,
        )
        if constraint_log_dir is not None:
            self._constraint_logger = ConstraintDiagnosticsLogger(
                constraint_log_dir, self._constraint_run_id
            )

    def _make_wrapper(self):
        """Build the normal wrapper with the validated constraint specification."""

        storage_options = {}
        if getattr(self, "episode_artifact_dir", None) is not None:
            storage_options["artifact_dir"] = str(self.episode_artifact_dir)
        return ElegantWrapper(
            self.input_file_path,
            self.input_beam_file,
            self.beamline_name,
            self.output_file,
            elegant_path=self.elegantPath,
            sddsPath=self.sddsPath,
            results_path=self.results_path,
            elegant_input_filename=self.elegant_input_filename,
            overrid_dynmaic_commnad=self.override_dynamic_command,
            overrideen_command=self.overridden_command,
            seed=self.seed,
            n_bins=self.n_bins,
            reset_specific_keys_bool=self.reset_specific_keys_bool,
            reset_keys=self.reset_keys,
            validate_generated_lattice=self.validate_generated_lattice,
            optimization_config=self.constraint_spec,
            **storage_options,
        )

    def _fallback_observation(self):
        # Parent step() must continue receiving a base-width vector.  The two
        # regional features are appended only after it returns.
        return np.zeros(nn_observation_size(self.n_bins), dtype=np.float32)

    def _regional_observation(self, base_observation, step_index: int):
        base = np.asarray(base_observation, dtype=np.float32).reshape(-1)
        expected = nn_observation_size(self.n_bins)
        if base.size != expected:
            raise RuntimeError(
                f"base environment produced {base.size} values; expected {expected}"
            )
        regional = np.asarray(
            [
                self.constraint_layout.normalized_distance(step_index),
                float(self.constraint_layout.is_active(step_index)),
            ],
            dtype=np.float32,
        )
        result = np.concatenate((base, regional)).astype(np.float32, copy=False)
        if not np.isfinite(result).all():
            raise RuntimeError("constraint-region observation is non-finite")
        return result

    def _initialize_bunch_sequence(self, seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 537843]))
        self._bunch_offset = int(rng.integers(self.BUNCH_SEED_PERIOD))
        # An odd stride is coprime to this power-of-two period.
        self._bunch_stride = 2 * int(rng.integers(self.BUNCH_SEED_PERIOD // 2)) + 1
        self.bunch_reset_count = 0

    def bunch_sequence_state(self):
        return (self._bunch_offset, self._bunch_stride, self.bunch_reset_count)

    def restore_bunch_sequence_state(self, state):
        self._bunch_offset, self._bunch_stride, self.bunch_reset_count = state

    def reset(self, seed=None, options=None):
        options = dict(options or {})
        if self.randomize_bunch_on_reset and "bunch_seed" not in options:
            if seed is not None:
                self._initialize_bunch_sequence(int(seed))
            draw = (self._bunch_offset + self.bunch_reset_count * self._bunch_stride) % self.BUNCH_SEED_PERIOD
            options["bunch_seed"] = self.BUNCH_SEED_OFFSET + 2 * draw
            self.bunch_reset_count += 1
        self._episode_serial += 1
        self._episode_id = f"{self._episode_serial:07d}_{uuid.uuid4().hex[:8]}"
        self._authoritative_cost_emitted = False
        self._invalid_cost_emitted = False
        self._endpoint_log_info = None
        base_observation, info = super().reset(seed=seed, options=options)
        self.constraint_layout = self.wrapper.constraint_layout
        self.observation = self._regional_observation(base_observation, 0)
        self.observation_shape = self.observation.size
        reset_info = dict(info)
        reset_info["elegant_bunch_seed"] = self.bunch_seed
        reset_info["constraint"] = self._constraint_info(
            step_index=0,
            next_step_index=0,
            target_reached=False,
            preview=self._empty_preview("reset_not_measured"),
            immediate=zero_immediate("reset"),
        )
        return self.observation, reset_info

    @staticmethod
    def _empty_preview(reason: str):
        return {
            "available": False,
            "optics_valid": False,
            "optics": None,
            "normalized_error": None,
            "reason": str(reason),
        }

    def _read_preview(self, *, authoritative=False):
        if not authoritative and not self.constraint_spec.preview_enabled:
            return self._empty_preview("preview_disabled")
        measurement = self.wrapper.read_constraint_optics()
        preview = {
            "available": bool(measurement.get("available")),
            "optics_valid": bool(measurement.get("optics_valid")),
            "optics": measurement.get("optics"),
            "number_of_particles": measurement.get("number_of_particles"),
            "normalized_error": None,
            "reason": measurement.get("reason"),
        }
        if preview["optics_valid"]:
            preview["normalized_error"] = cost_components(
                preview["optics"], self.constraint_spec
            )["normalized_error"]
        return preview

    def _constraint_info(
        self,
        *,
        step_index: int,
        next_step_index: int,
        target_reached: bool,
        preview: Mapping[str, Any],
        immediate: Mapping[str, Any],
    ):
        layout = self.constraint_layout
        return {
            "schema_version": CONSTRAINT_SCHEMA_VERSION,
            "enabled": True,
            "rollout_kind": getattr(self, "constraint_rollout_kind", None)
            or ("evaluation" if getattr(self, "eval_mode", False) else "training"),
            "episode_id": self._episode_id,
            "elegant_bunch_seed": self.bunch_seed,
            "step_index": int(step_index),
            "next_step_index": int(next_step_index),
            "total_controllable_decisions": layout.total_controllable_decisions,
            "controls_before_constraint": layout.controls_before_constraint,
            "controls_to_constraint": layout.controls_to_constraint(step_index),
            "next_controls_to_constraint": layout.controls_to_constraint(next_step_index),
            "constraint_region_size": layout.constraint_region_size,
            "constraint_active": layout.is_active(step_index),
            "next_constraint_active": layout.is_active(next_step_index),
            "target_reached": bool(target_reached),
            "target_watch_name": layout.target_watch_name,
            "target_number_of_particles": preview.get("number_of_particles") if target_reached else None,
            "initial_number_of_particles": self.initial_number_of_particles,
            "optics_learning_signal": self.constraint_spec.learning_signal,
            "specification_hash": self.constraint_spec.specification_hash,
            "layout_hash": layout.layout_hash,
            # These are the multipliers that generated this behavior.  The
            # terminal observation updates the dual variables only afterward in
            # the agent, so the distinction is explicit in the log.
            "behavior_lagrange_multipliers": getattr(
                self, "current_lagrange_multipliers", None
            ),
            "preview": dict(preview),
            "immediate": dict(immediate),
        }

    def _log_episode(self, info):
        # Parent step() reaches this hook before the constraint payload exists.
        # Logging is deliberately deferred until this subclass has completed it.
        return None

    def step(self, action, convert=True):
        step_index = int(self.iteration)
        current_spec = self.magnet_action_registry.spec_for_iteration(step_index)
        current_control = None if current_spec is None else current_spec.element_name

        base_observation, reward, terminated, truncated, info = super().step(
            action, convert
        )
        # Failed simulations do not increment the legacy iteration.  The action
        # was still attempted, so its terminal transition advances one decision.
        next_step_index = max(int(self.iteration), step_index + 1)
        next_step_index = min(
            next_step_index, self.constraint_layout.total_controllable_decisions
        )
        boundary = int(self.constraint_layout.controls_before_constraint)
        target_reached = bool(step_index < boundary <= next_step_index)
        preview = self._read_preview(authoritative=target_reached)

        if target_reached and not self._authoritative_cost_emitted:
            if preview["optics_valid"]:
                immediate = measured_immediate(
                    preview["optics"], self.constraint_spec
                )
            else:
                immediate = sentinel_immediate(
                    self.constraint_spec,
                    preview.get("reason") or "invalid_authoritative_optics",
                )
                self._invalid_cost_emitted = True
            self._authoritative_cost_emitted = True
        elif (terminated or truncated) and not self._authoritative_cost_emitted and not self._invalid_cost_emitted:
            reason = (
                getattr(self.wrapper, "last_elegant_error", None)
                or preview.get("reason")
                or "absorbing_failure_before_constraint"
            )
            immediate = sentinel_immediate(self.constraint_spec, reason)
            self._invalid_cost_emitted = True
        else:
            immediate = zero_immediate(
                "already_emitted" if self._authoritative_cost_emitted or self._invalid_cost_emitted
                else "not_at_authoritative_boundary"
            )

        self.observation = self._regional_observation(
            base_observation, next_step_index
        )
        info = dict(info)
        info["constraint"] = self._constraint_info(
            step_index=step_index,
            next_step_index=next_step_index,
            target_reached=target_reached,
            preview=preview,
            immediate=immediate,
        )
        # The custom agent consumes this immediately after env.step().  It is
        # transient transport, not persistent storage; durable copies live in
        # replay and the diagnostic logs below.
        self.last_constraint_info = info["constraint"]
        if target_reached:
            self._endpoint_log_info = info["constraint"]

        if self._constraint_logger is not None:
            self._constraint_logger.log_transition(
                info,
                info.get("returned_action", action),
                reward,
                terminated,
                truncated,
                current_control,
            )
            if terminated or truncated:
                specification = {
                    "constraint_spec": asdict(self.constraint_spec),
                    "constraint_layout": asdict(self.constraint_layout),
                }
                self._constraint_logger.finish_episode(info, specification)

        # Match the original environment CSV: one terminal row per training
        # rollout. Evaluation and probes already have constraint diagnostics.
        if (
            (terminated or truncated)
            and self.logger is not None
            and info["constraint"]["rollout_kind"] == "training"
        ):
            constraint = self._endpoint_log_info or info["constraint"]
            ACCElegantEnvironment._log_episode(self, info, {
                "episode_id": constraint["episode_id"],
                "elegant_bunch_seed": constraint["elegant_bunch_seed"],
                "lk6_particles": constraint["target_number_of_particles"],
                "lk6_optics_valid": constraint["immediate"]["optics_valid"],
                **optics_log_values(
                    constraint["immediate"], self.constraint_spec.targets, self.constraint_spec.tolerances,
                ),
            })
        return self.observation, reward, terminated, truncated, info

    def close(self):
        if self._constraint_logger is not None:
            self._constraint_logger.close()
        parent_close = getattr(super(), "close", None)
        if callable(parent_close):
            parent_close()

