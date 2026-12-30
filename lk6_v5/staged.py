"""Staged LK6 training with measured endpoint costs and optional full release."""
from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rl_framework.Agents.DDPG import device
from .environment import ConstraintRegionEnvironment
from .rl import CostCritic, DDPGLagrangianAgent, LagrangianReplayBuffer, LagrangianTransition, _batch

logger = logging.getLogger(__name__)


def configured_transmission_floor(settings):
    """Use a configured count before considering a percentage of the input bunch."""
    count = settings.get("minimum_transmission_particles")
    if count is not None:
        if type(count) is not int or count < 1:
            raise ValueError("staged.minimum_transmission_particles must be a positive integer or null")
        return "particles", count
    percent = settings.get("minimum_transmission_percent")
    if type(percent) not in (int, float) or not 0 < percent <= 100:
        raise ValueError("Set staged.minimum_transmission_particles or a staged.minimum_transmission_percent in (0, 100]")
    return "percent", percent


def _transmission_threshold(settings, constraint):
    unit, amount = configured_transmission_floor(settings)
    if unit == "particles":
        return amount
    initial = constraint.get("initial_number_of_particles")
    if isinstance(initial, bool) or not isinstance(initial, (int, np.integer)) or initial < 1:
        raise ValueError("A percentage transmission floor requires the actual positive input particle count")
    return math.ceil(Fraction(str(amount)) * int(initial) / 100)


def configured_failure_handling(settings):
    mode = settings.get("failure_handling", "transmission_critic")
    if mode not in ("transmission_critic", "optics_cost", "filter_only"):
        raise ValueError("staged.failure_handling must be transmission_critic, optics_cost or filter_only")
    weight = settings.get("transmission_weight", 0)
    if mode != "transmission_critic" and weight != 0:
        raise ValueError("staged.transmission_weight must be zero when the transmission critic is disabled")
    return mode


def _matching_staged_settings(saved, current):
    if saved == current:
        return True
    floor_keys = {"minimum_transmission_particles", "minimum_transmission_percent"}
    return (
        configured_transmission_floor(saved) == configured_transmission_floor(current)
        and {k: v for k, v in saved.items() if k not in floor_keys}
        == {k: v for k, v in current.items() if k not in floor_keys}
    )


def _critic_replay_threshold(staged, batch_size, capacity):
    schedule = staged.get("training_schedule")
    if schedule is not None and not isinstance(schedule, dict):
        raise ValueError("staged.training_schedule must be an object")
    minimum = (schedule or {}).get("critic_min_replay_transitions")
    if minimum is not None and (type(minimum) is not int or minimum < 1):
        raise ValueError("staged.training_schedule.critic_min_replay_transitions must be a positive integer or null")
    threshold = max(batch_size, minimum or 0)
    if threshold > capacity:
        raise ValueError(f"Critic replay minimum {threshold} exceeds replay capacity {capacity}")
    return threshold


def _fraction_of_budget(fraction, budget, key):
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError(f"{key} must be a fraction between 0 and 1")
    return math.ceil(Fraction(str(fraction)) * budget)


def resolve_training_schedule(staged, budget):
    """Resolve the schedule once against the original cumulative episode target."""
    schedule = staged.get("training_schedule")
    resolved = {
        "budget_episodes": budget,
        "critic_start_after_episodes": 0,
        "actor_start_after_episodes": 0,
        "ramp_episodes": None,
    }
    if schedule is not None:
        if not isinstance(schedule, dict):
            raise ValueError("staged.training_schedule must be an object")
        use_overrides = schedule.get("use_episode_overrides", False)
        if type(use_overrides) is not bool:
            raise ValueError("staged.training_schedule.use_episode_overrides must be boolean")
        for network, default in (("critic", 0.10), ("actor", 0.25)):
            key = f"{network}_start_after_episodes"
            override = schedule.get(key) if use_overrides else None
            if override is not None:
                if type(override) is not int or override < 0:
                    raise ValueError(f"staged.training_schedule.{key} must be a nonnegative integer")
                resolved[key] = override
            else:
                fraction_key = f"{network}_start_fraction"
                resolved[key] = _fraction_of_budget(
                    schedule.get(fraction_key, default), budget, f"staged.training_schedule.{fraction_key}"
                )
    release = staged.get("full_release")
    if release is not None:
        ramp = release.get("ramp_episodes")
        if ramp is None:
            ramp = max(1, _fraction_of_budget(
                release.get("ramp_fraction", 0.60), budget, "staged.full_release.ramp_fraction"
            ))
        resolved["ramp_episodes"] = ramp
    return resolved


@dataclass
class StagedTransition(LagrangianTransition):
    transmission_failure: float | None = None

    def validate(self, observation_dim, action_dim, cost_dim=4):
        super().validate(observation_dim, action_dim, cost_dim)
        if self.transmission_failure not in (None, 0.0, 1.0):
            raise ValueError("transmission failure target must be zero or one")


class StagedReplay(LagrangianReplayBuffer):
    SCHEMA = "lk6_staged_transmission_replay_v1"
    TRANSITION_TYPE = StagedTransition
    ALL_DECISIONS = False

    def label_episode(self, episode_id, failure, measured_cost, discount):
        if not self.buffer:
            return
        terminal_step = self.buffer[-1].step_index
        for row in reversed(self.buffer):
            if row.episode_id != episode_id:
                break
            row.transmission_failure = float(failure)
            if self.ALL_DECISIONS and measured_cost is not None:
                row.terminal_cost_return = measured_cost * discount ** (terminal_step - row.step_index)
        if not self.ALL_DECISIONS and measured_cost is not None:
            self.assign_terminal_cost(episode_id, measured_cost, discount)

    def sample_transmission(self, batch_size):
        rows = [row for row in self.buffer if row.transmission_failure is not None]
        return self._sample(rows, batch_size)


class FullReleaseReplay(StagedReplay):
    """Valid endpoint observations supervise the cost critic at all decisions."""

    SCHEMA = "lk6_full_release_transmission_replay_v1"
    ALL_DECISIONS = True

    def sample_cost(self, batch_size):
        return self._sample(
            [row for row in self.buffer if row.terminal_cost_return is not None], batch_size
        )


class UnrestrictedReplay(FullReleaseReplay):
    """All-decision replay collected with the constraint window disabled."""

    SCHEMA = "lk6_unrestricted_replay_v1"


class StagedLagrangianAgent(DDPGLagrangianAgent):
    CHECKPOINT_SCHEMA = "ddpg_lagrangian_lk6_staged_v1"
    DUAL_PHASES = {"dual_updates", "full_release_ramp", "full_actor"}

    def __init__(self, *args, lagrangian_config, **kwargs):
        self.settings = dict(lagrangian_config["staged"])
        floor = configured_transmission_floor(self.settings)
        failure_handling = configured_failure_handling(self.settings)
        self._validate_bunch_sampling()
        if type(self.settings.get("dual_reset_batch_on_failure", True)) is not bool:
            raise ValueError("staged.dual_reset_batch_on_failure must be boolean")
        self.resolved_training_schedule = None
        release = self.settings.get("full_release")
        full_actor_from_start = self.settings.get("full_actor_from_start", False)
        if type(full_actor_from_start) is not bool:
            raise ValueError("staged.full_actor_from_start must be a boolean")
        if full_actor_from_start and release is not None:
            raise ValueError("staged.full_actor_from_start cannot be combined with a release ramp")
        freeze_episodes = self.settings.get("actor_freeze_episodes", 0)
        if type(freeze_episodes) is not int or freeze_episodes < 0:
            raise ValueError("staged.actor_freeze_episodes must be a nonnegative integer")
        if freeze_episodes and not full_actor_from_start:
            raise ValueError("staged.actor_freeze_episodes requires full_actor_from_start")
        if release is not None:
            if type(release.get("safe_evaluations")) is not int or release["safe_evaluations"] < 1:
                raise ValueError("staged.full_release.safe_evaluations must be a positive integer")
            ramp = release.get("ramp_episodes")
            if ramp is not None and (type(ramp) is not int or ramp < 1):
                raise ValueError("staged.full_release.ramp_episodes must be a positive integer")
        super().__init__(*args, lagrangian_config=lagrangian_config, **kwargs)
        sampling = self.settings.get("bunch_sampling") or {}
        if sampling.get("fixed_seed_episodes", 0) or "fixed_bunch_seed" in sampling:
            fixed_seed = sampling.get("fixed_bunch_seed", self.seed)
            if type(fixed_seed) is not int or not 1 <= fixed_seed < 2**31:
                raise ValueError("Fixed-bunch training requires a positive Elegant seed")
            if fixed_seed in sampling["holdout_seeds"]:
                raise ValueError("The fixed training bunch seed must be separate from holdout seeds")
        layout = self.env.constraint_layout
        if not layout.total_controllable_decisions:
            raise ValueError("Staged training requires at least one controllable magnet")
        if layout.controls_before_constraint != layout.total_controllable_decisions:
            raise ValueError("Staged training requires the constraint after the last controllable magnet")
        if full_actor_from_start != (layout.constraint_region_size == 0):
            raise ValueError(
                "Full-actor training requires the constraint window disabled; "
                "regional training requires a positive constraint window"
            )
        self.actor_update_interval = self.settings.get("actor_update_interval", 1)
        if type(self.actor_update_interval) is not int or self.actor_update_interval < 1:
            raise ValueError("staged.actor_update_interval must be a positive integer")
        self.reference_actor_settings_file = self.settings.get("reference_actor_settings_file")
        if self.reference_actor_settings_file is not None:
            if not full_actor_from_start:
                raise ValueError("Reference actor initialization requires full-actor training")
            from .reference_actor import build_reference_actor

            self.actor = build_reference_actor(self.env, self.input_dims, self.reference_actor_settings_file).to(device)
            self.actor_target = copy.deepcopy(self.actor)
            self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.base_actor_lr)
        self.optimization_phase = "full_actor" if full_actor_from_start else "critic_warmup"
        self.safe_evaluations = 0
        self.last_gate_episode = None
        self.last_probe_episode = None
        self.optics_updates = 0
        self.transmission_updates = 0
        self.pending_dual_costs = []
        self.anchor = None
        self.release_safe_evaluations = 0
        self.release_started_episode = None
        self.locked_release_fraction = None
        if full_actor_from_start:
            replay_type = UnrestrictedReplay
        else:
            replay_type = FullReleaseReplay if release is not None else StagedReplay
        self.buffer = replay_type(
            self.buffer.capacity, self.input_dims, self.n_actions,
            learning_signal=self.env.constraint_spec.learning_signal,
            transmission_floor=floor,
            allow_legacy_transmission_floor=bool(kwargs.get("load") and kwargs.get("load_tag", "last") == "last"),
            failure_cost=self.env.constraint_spec.invalid_sentinel if failure_handling == "optics_cost" else None,
            exclude_failed_costs=failure_handling == "filter_only",
        )
        self.critic_replay_threshold = _critic_replay_threshold(
            self.settings, self.batch_size, self.buffer.capacity
        )
        if type(self.eval_interval) is not int or self.eval_interval < 1:
            raise ValueError("agent.eval_interval must be a positive integer")
        if not full_actor_from_start:
            probe_interval = self.settings["probe_interval"]
            if type(probe_interval) is not int or probe_interval < 1:
                raise ValueError("staged.probe_interval must be a positive integer")
        self.transmission_critic = None
        self.transmission_optimizer = None
        if failure_handling == "transmission_critic":
            self.transmission_critic = CostCritic(self.input_dims, self.n_actions, 1).to(device)
            self.transmission_critic.network[-1] = nn.Identity()
            self.transmission_optimizer = torch.optim.Adam(
                self.transmission_critic.parameters(), lr=float(lagrangian_config["cost_learning_rate"])
            )

    def _validate_bunch_sampling(self):
        sampling = self.settings.get("bunch_sampling")
        if sampling is None:
            return
        if not isinstance(sampling, dict):
            raise ValueError("staged.bunch_sampling must be an object")
        fixed_episodes = sampling.get("fixed_seed_episodes", 0)
        if type(fixed_episodes) is not int or fixed_episodes < 0:
            raise ValueError("staged.bunch_sampling.fixed_seed_episodes must be a nonnegative integer")
        seeds = []
        for key in ("selection_seeds", "holdout_seeds"):
            group = sampling.get(key)
            if not isinstance(group, list) or not group or any(
                type(seed) is not int or not 1 <= seed < 2**31 for seed in group
            ):
                raise ValueError(f"staged.bunch_sampling.{key} needs a nonempty list of positive Elegant seeds")
            seeds.extend(group)
        if len(set(seeds)) != len(seeds):
            raise ValueError("Selection and holdout bunch seeds must be distinct")
        offset = ConstraintRegionEnvironment.BUNCH_SEED_OFFSET
        limit = offset + 2 * ConstraintRegionEnvironment.BUNCH_SEED_PERIOD
        if sampling.get("randomize_on_reset", False) and any(offset <= seed < limit for seed in seeds):
            raise ValueError("Fixed evaluation seeds must be outside the randomized training seed range")

    def _anchor(self):
        # The trainer loads warm-start weights after constructing the agent.
        if self.anchor is None:
            self.anchor = copy.deepcopy(self.actor).eval().requires_grad_(False)
        return self.anchor

    def _ramp_episodes(self):
        return (
            self.settings["full_release"]["ramp_episodes"]
            if self.resolved_training_schedule is None
            else self.resolved_training_schedule["ramp_episodes"]
        )

    def _release_fraction(self):
        if self.settings.get("full_actor_from_start", False):
            return 1.0
        if self.settings.get("full_release") is None:
            return 0.0
        if self.locked_release_fraction is not None:
            return self.locked_release_fraction
        if self.release_started_episode is None:
            return 0.0
        elapsed = self.episodes - self.release_started_episode
        return min(1.0, max(0.0, elapsed / self._ramp_episodes()))

    def _policy_action(self, state, actor):
        fraction = self._release_fraction()
        raw_action = actor(state)
        if fraction == 1.0:
            return raw_action
        base = self._anchor()(state)
        radius = self.settings["action_radius"]
        correction = radius * torch.tanh((raw_action - base) / radius)
        protected = torch.where(state[..., -1:] > 0.5, (base + correction).clamp(-1, 1), base)
        # Blend the actual protected action with full DDPG. Starting at zero
        # smoothly bypasses the saturated residual as the coefficient grows.
        return protected.lerp(raw_action, fraction)

    @torch.no_grad()
    def choose_action(self, state, greedy=0.0, log_source="train"):
        state = torch.as_tensor(state, dtype=torch.float32, device=device)
        action = self._policy_action(state, self.actor).cpu().numpy()
        active = state[-1].item() > 0.5
        fraction = self._release_fraction()
        exploration = greedy * (1.0 if active else fraction)
        if exploration > 0:
            action = action + exploration * self.noise.sample()
            if fraction < 1.0:
                base = self._anchor()(state).cpu().numpy()
                radius = self.settings["action_radius"] if active else 0.0
                lower = (1 - fraction) * np.maximum(base - radius, -1) - fraction
                upper = (1 - fraction) * np.minimum(base + radius, 1) + fraction
                action = np.clip(action, lower, upper)
        return np.clip(action, -1, 1)

    def _outcome(self, constraint):
        immediate = constraint["immediate"]
        count = constraint.get("target_number_of_particles")
        particles = int(count) if constraint["target_reached"] and count is not None else 0
        cost = (
            np.asarray(immediate["learning_cost"], dtype=np.float32)
            if immediate["evaluated"] and immediate["optics_valid"] and not immediate["cost_is_sentinel"]
            else None
        )
        failure = cost is None or particles < _transmission_threshold(self.settings, constraint)
        return particles, cost, failure

    def _audit_log(self, name, record):
        directory = self.dual_update_log_path.parent
        with (directory / f"{name}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def _actor_is_frozen(self):
        return self.episodes < self.settings.get("actor_freeze_episodes", 0)

    def remember(self, s, a, r, s2, d, action_mask, next_action_mask):
        constraint = self.env.last_constraint_info
        particles, cost, failure = self._outcome(constraint)
        mode = self.settings.get("failure_handling", "transmission_critic")
        replay_cost = cost
        if d and failure and mode != "transmission_critic":
            replay_cost = (np.asarray(self.buffer.failure_cost, dtype=np.float32)
                           if mode == "optics_cost" else None)
        transition = self._record_transition(
            s, a, r, s2, d, action_mask, next_action_mask, constraint,
            replay_cost if replay_cost is not None else np.zeros(self.cost_dim, dtype=np.float32),
        )
        if not d:
            return
        self.buffer.label_episode(transition.episode_id, failure, replay_cost, self.cost_discount)
        before = self.lagrange_multipliers.detach().cpu().tolist()
        dual_target = None
        dual_status = "phase_frozen"
        actor_frozen = self._actor_is_frozen()
        if self.optimization_phase in self.DUAL_PHASES and not actor_frozen:
            if failure:
                if self.settings.get("dual_reset_batch_on_failure", True):
                    self.pending_dual_costs.clear()
                    dual_status = "failed_rollout_batch_reset"
                else:
                    dual_status = "failed_rollout_excluded"
            else:
                self.pending_dual_costs.append(cost.tolist())
                dual_status = "waiting_for_batch"
                if len(self.pending_dual_costs) >= self.settings["dual_batch_episodes"]:
                    dual_target = np.mean(self.pending_dual_costs, axis=0)
                    self.update_lagrange_multipliers(dual_target)
                    self.pending_dual_costs.clear()
                    dual_status = "update_applied"
        after = self.lagrange_multipliers.detach().cpu().tolist()
        self._log_dual_update(
            constraint, dict(constraint["immediate"], learning_cost=None if cost is None else cost),
            before, after,
            update_input=dual_target, status=dual_status,
        )
        self._audit_log("staged_training", {
            "episode": self.episodes + 1,
            "episode_id": transition.episode_id,
            "elegant_bunch_seed": constraint.get("elegant_bunch_seed"),
            "phase": self.optimization_phase,
            "actor_frozen": actor_frozen,
            "release_fraction": self._release_fraction(),
            "endpoint_particles": particles,
            "initial_number_of_particles": constraint.get("initial_number_of_particles"),
            "minimum_transmission_particles": _transmission_threshold(self.settings, constraint),
            "transmission_failure": bool(failure),
            "optics_learning_signal": constraint.get("optics_learning_signal"),
            "optics_costs": None if cost is None else cost.tolist(),
            "synthetic_failure_costs": (replay_cost.tolist() if failure and mode == "optics_cost" else None),
            "dual_batch_mean": None if dual_target is None else dual_target.tolist(),
        })

    def update_reward_critic(self, batch):
        with torch.no_grad():
            action = self._policy_action(batch["next_observation"], self.actor_target)
            target = batch["reward"] + (1 - batch["done"]) * self.gamma * self.critic_target(
                batch["next_observation"], action * batch["next_action_mask"]
            )
        prediction = self.critic(batch["observation"], batch["action"] * batch["action_mask"])
        loss = F.mse_loss(prediction, target)
        self.critic_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5)
        self.critic_optimizer.step()
        return loss.item()

    def _update_transmission(self):
        try:
            rows = self.buffer.sample_transmission(self.batch_size)
        except ValueError:
            # A very small replay minimum can be met before the first episode
            # ends and attaches the terminal transmission label.
            return None
        batch = _batch(rows)
        target = torch.tensor(
            [[row.transmission_failure] for row in rows], dtype=torch.float32, device=device
        )
        logits = self.transmission_critic(batch["observation"], batch["action"] * batch["action_mask"])
        loss = F.binary_cross_entropy_with_logits(logits, target)
        self.transmission_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.transmission_critic.parameters(), 5)
        self.transmission_optimizer.step()
        self.transmission_updates += 1
        return loss.item()

    def _update_actor_policy(self, batch):
        active = batch["constraint_active"].squeeze(-1).bool()
        learnable = torch.ones_like(active) if self._release_fraction() > 0 else active
        if not learnable.any():
            return None
        state = batch["observation"][learnable]
        action = self._policy_action(state, self.actor) * batch["action_mask"][learnable]
        networks = (self.critic, self.cost_critic)
        if self.transmission_critic is not None:
            networks += (self.transmission_critic,)
        for model in networks:
            model.requires_grad_(False)
        try:
            reward = self.critic(state, action).squeeze(-1)
            optics = (self.cost_critic(state, action) * self.lagrange_multipliers).sum(-1)
            loss = -reward + optics
            if self.transmission_critic is not None:
                risk = self.transmission_critic(state, action).squeeze(-1).sigmoid()
                loss = loss + self.settings["transmission_weight"] * risk
            loss = loss.mean()
            self.actor_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1)
            self.actor_optimizer.step()
        finally:
            for model in networks:
                model.requires_grad_(True)
        self.actor_updates += 1
        return loss.item()

    def _critic_data_ready(self):
        schedule = self.resolved_training_schedule
        episode_ready = schedule is None or self.episodes >= schedule["critic_start_after_episodes"]
        return episode_ready and len(self.buffer) >= self.critic_replay_threshold

    def update(self):
        # Replay still records and labels transitions while all optimizers wait.
        if not self._critic_data_ready():
            return
        batch = _batch(self.buffer.sample_reward(self.batch_size))
        reward_loss = self.update_reward_critic(batch)
        cost_loss = self.update_cost_critic()
        self.optics_updates += int(cost_loss is not None)
        transmission_loss = self._update_transmission() if self.transmission_critic is not None else None
        self.critic_updates += 1
        phase = self.optimization_phase
        self.actor_protection_phase = phase
        train_actor = ((phase == "regional_actor" or phase in self.DUAL_PHASES)
                       and not self._actor_is_frozen()
                       and self.critic_updates % self.actor_update_interval == 0)
        actor_loss = self._update_actor_policy(batch) if train_actor else None
        self.soft_update_targets(update_actor=actor_loss is not None, update_cost=cost_loss is not None)
        if self.critic_updates % self.log_interval == 0:
            for name, value in (
                ("reward_critic", reward_loss), ("optics_critic", cost_loss),
                ("transmission_critic", transmission_loss), ("actor", actor_loss),
            ):
                if value is not None:
                    self.writer.add_scalar(f"staged_losses/{name}", value, self.steps)

    def _constraint_rank(self, info):
        constraint = info["constraint"]
        particles, costs, failure = self._outcome(constraint)
        if failure:
            return (0, -1e30, particles)
        worst_error = max(constraint["immediate"].get("normalized_error", costs))
        return (2 if worst_error <= 1 else 1, -float(np.float32(worst_error)), particles)

    def _evaluation_values(self, info):
        particles, cost, _ = self._outcome(info["constraint"])
        return particles, [None] * self.cost_dim if cost is None else cost.tolist()

    @torch.no_grad()
    def _probe_action(self, step, sign, channel):
        sampling = self.settings.get("bunch_sampling")
        if sampling is None:
            state, _ = self.env.reset()
        else:
            state, _ = self.env.reset(options={"bunch_seed": sampling["selection_seeds"][0]})
        prediction = None
        for decision in range(self.env.max_num_of_vars):
            action = self.choose_action(state)
            if decision == step:
                action[channel] = np.clip(action[channel] + sign * self.settings["probe_delta"], -1, 1)
            next_state, _, terminated, truncated, info = self.env.step(action, self.convert)
            if decision == step:
                s = torch.as_tensor(state, dtype=torch.float32, device=device)
                applied = torch.as_tensor(info["returned_action"], dtype=torch.float32, device=device)
                prediction = float(self.cost_critic(s, applied).sum().item())
            state = next_state
            if terminated or truncated:
                break
        particles, cost, failure = self._outcome(info["constraint"])
        return dict(particles=particles, predicted=prediction,
                    elegant_bunch_seed=info["constraint"].get("elegant_bunch_seed"),
                    measured=None if cost is None else float(cost.sum()), usable=not failure)

    def _probe_critics(self):
        layout = self.env.constraint_layout
        # Preserve the last-five-decision probe used on LK6 while deriving its
        # position from the actual constraint boundary and configured window.
        stop = layout.controls_before_constraint
        start = stop - min(layout.constraint_region_size, 5)
        previous_eval_mode = self.env.eval_mode
        self.env.eval_mode = True
        self.env.constraint_rollout_kind = "critic_probe"
        pairs = []
        try:
            for step in range(start, min(start + 4, stop)):
                channels = np.flatnonzero(self.env.magnet_action_registry.policy_mask(
                    step, self.env.reset_specific_keys_bool, reset_keys=self.env.reset_keys,
                ))
                if not channels.size:
                    continue
                channel = int(channels[0])
                minus = self._probe_action(step, -1, channel)
                plus = self._probe_action(step, 1, channel)
                usable = all(row["usable"] and row["predicted"] is not None for row in (minus, plus))
                agreement = None
                if usable:
                    observed_delta = plus["measured"] - minus["measured"]
                    predicted_delta = plus["predicted"] - minus["predicted"]
                    if abs(observed_delta) > 1e-6:
                        agreement = bool(observed_delta * predicted_delta > 0)
                pairs.append(dict(decision=step + 1, action_channel=channel, minus=minus,
                                  plus=plus, agreement=agreement))
        finally:
            self.env.eval_mode = previous_eval_mode
            self.env.constraint_rollout_kind = None
        comparisons = [pair["agreement"] for pair in pairs if pair["agreement"] is not None]
        passed = (bool(comparisons) and len(comparisons) >= min(3, len(pairs))
                  and sum(comparisons) / len(comparisons) >= 2 / 3)
        self._audit_log("critic_probes", {
            "episode": self.episodes, "pairs": pairs, "usable_pairs": len(comparisons),
            "passed": passed,
        })
        return passed

    def _probe_due(self):
        interval = self.settings["probe_interval"]
        if self.settings.get("training_schedule") is None:
            return self.episodes % interval == 0
        # A regular evaluation must still pass before we attempt the probe.
        # Retry after the interval even if it is not divisible by eval_interval.
        return self.last_probe_episode is None or self.episodes - self.last_probe_episode >= interval

    def _after_evaluation(self, observations):
        if self.last_gate_episode == self.episodes:
            return
        self.last_gate_episode = self.episodes
        outcomes = [self._outcome(info["constraint"]) for info in observations]
        safe = all(not failure for _, _, failure in outcomes)
        before = self.optimization_phase
        evaluated_fraction = self._release_fraction()
        release = self.settings.get("full_release")
        if before == "critic_warmup":
            schedule = self.resolved_training_schedule
            actor_start = 0 if schedule is None else schedule["actor_start_after_episodes"]
            if (self.episodes >= actor_start and safe
                    and self._critic_data_ready()
                    and self.optics_updates >= max(1, self.settings["warmup_optics_updates"])
                    and (self.settings.get("failure_handling", "transmission_critic") != "transmission_critic"
                         or self.transmission_updates > 0)
                    and self._probe_due()):
                self.last_probe_episode = self.episodes
                if self._probe_critics():
                    self.optimization_phase = "regional_actor"
        elif before == "regional_actor":
            # Evaluations control entry into the next phase. An unsafe result
            # leaves the live learner running in its current phase.
            self.safe_evaluations = self.safe_evaluations + 1 if safe else 0
            if self.safe_evaluations >= self.settings["safe_evaluations"]:
                self.optimization_phase = "dual_updates"
        elif before == "dual_updates" and release is not None:
            self.release_safe_evaluations = self.release_safe_evaluations + 1 if safe else 0
            if self.release_safe_evaluations >= release["safe_evaluations"]:
                self.release_started_episode = self.episodes
                self.optimization_phase = "full_release_ramp"
        elif before == "full_release_ramp" and evaluated_fraction == 1.0:
            self.optimization_phase = "full_actor"
        self.actor_protection_phase = self.optimization_phase
        self._audit_log("stage_evaluations", {
            "episode": self.episodes, "phase_before": before, "phase_after": self.optimization_phase,
            "safe": safe, "minimum_endpoint_particles": min(count for count, _, _ in outcomes),
            "minimum_transmission_particles_by_bunch": [
                _transmission_threshold(self.settings, info["constraint"]) for info in observations
            ],
            "passing_bunches": sum(not failure for _, _, failure in outcomes),
            "evaluated_release_fraction": evaluated_fraction,
            "release_fraction_after_gate": self._release_fraction(),
            "optics_updates": self.optics_updates, "transmission_updates": self.transmission_updates,
            "last_probe_episode": self.last_probe_episode,
            "elegant_bunch_seeds": [info["constraint"].get("elegant_bunch_seed") for info in observations],
        })
        print(f"Staged LK6 episode {self.episodes}: {before} -> {self.optimization_phase}, "
              f"endpoint safe={safe}, full-actor fraction={self._release_fraction():.3f}", flush=True)

    def _resume_legacy_pause(self):
        # Older checkpoints saved rolled-back actor weights alongside Adam
        # moments from the rejected actor. Start fresh moments just for that actor.
        fraction = self._release_fraction()
        if self.release_started_episode is not None:
            elapsed = round(fraction * self._ramp_episodes())
            self.release_started_episode = self.episodes - elapsed
            self.optimization_phase = "full_actor" if fraction == 1.0 else "full_release_ramp"
        elif self.safe_evaluations >= self.settings["safe_evaluations"]:
            self.release_safe_evaluations = 0
            self.optimization_phase = "dual_updates"
        else:
            self.safe_evaluations = 0
            self.optimization_phase = "regional_actor"
        self.locked_release_fraction = None
        self.actor_optimizer.state.clear()
        self.actor_protection_phase = self.optimization_phase
        logger.info("Resumed legacy paused actor in %s at blend %.3f with fresh actor Adam moments",
                    self.optimization_phase, fraction)

    def train(self, n_episodes=1000, max_steps=None, greedy=0.5, greedy_end=0.05, start=None):
        if max_steps is None:
            max_steps = self.env.max_num_of_vars
        if max_steps != self.env.max_num_of_vars:
            raise ValueError("Staged training requires the full decision horizon")
        n_episodes = int(n_episodes)
        if self.resolved_training_schedule is None:
            self.resolved_training_schedule = resolve_training_schedule(self.settings, n_episodes)
        schedule = {
            **self.resolved_training_schedule,
            "critic_min_replay_transitions": self.critic_replay_threshold,
        }
        self._audit_log("training_schedule", schedule)
        print(f"Staged LK6 training schedule {schedule}", flush=True)
        start_episode = self.episodes if start is None else int(start)
        remaining = n_episodes - start_episode
        if remaining > 0 and self.optimization_phase == "paused":
            self._resume_legacy_pause()
        if remaining > 0 and self.settings.get("training_schedule") is not None:
            if (n_episodes <= schedule["critic_start_after_episodes"]
                    or len(self.buffer) + remaining * max_steps < self.critic_replay_threshold):
                logger.warning("This episode budget cannot reach the critic start and replay thresholds. "
                               "The run can collect replay for a later extension.")
            elif (n_episodes <= schedule["actor_start_after_episodes"]
                  and self.optimization_phase == "critic_warmup"):
                logger.warning("This episode budget ends before the first possible actor update.")
        if self.episodes == 0 and not self.evaluation_count:
            self.evaluate()
        return super().train(n_episodes, max_steps, greedy, greedy_end, start)

    def _reset_training_episode(self, completed_episodes):
        sampling = self.settings.get("bunch_sampling") or {}
        if (completed_episodes < sampling.get("fixed_seed_episodes", 0)
                or ("fixed_bunch_seed" in sampling and not sampling.get("randomize_on_reset", False))):
            return self.env.reset(options={"bunch_seed": sampling.get("fixed_bunch_seed", self.seed)})
        return super()._reset_training_episode(completed_episodes)

    def evaluate(self, episodes=1):
        evaluation_only = getattr(self, "checkpoint_evaluation_only", False)
        if not evaluation_only and self.last_gate_episode == self.episodes:
            return
        sampling = self.settings.get("bunch_sampling")
        seeds = None if sampling is None else sampling["holdout_seeds" if evaluation_only else "selection_seeds"]
        super().evaluate(episodes, bunch_seeds=seeds)

    def save_models(self, tag="last"):
        if tag != "best":
            return super().save_models(tag)
        payload = {
            "schema": self.CHECKPOINT_SCHEMA, "settings": self.settings,
            "actor": self.actor.state_dict(),
            "anchor": None if self.settings.get("full_actor_from_start", False) else self._anchor().state_dict(),
            "release_fraction": self._release_fraction(),
            "episodes": self.episodes, "steps": self.steps,
        }
        self._atomic_torch_save(payload, str(Path(self.models_dir) / "ddpg_actor_best.pth"))

    def load_models(self, tag="last"):
        if tag != "best":
            return super().load_models(tag)
        path = Path(self.models_dir) / "ddpg_actor_best.pth"
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint.get("schema") != self.CHECKPOINT_SCHEMA or not _matching_staged_settings(
            checkpoint["settings"], self.settings
        ):
            raise ValueError("Incompatible staged actor checkpoint")
        self.actor.load_state_dict(checkpoint["actor"])
        if checkpoint["anchor"] is not None:
            self._anchor().load_state_dict(checkpoint["anchor"])
        self.locked_release_fraction = checkpoint.get("release_fraction", 0.0)
        if getattr(self, "checkpoint_evaluation_only", False):
            self.episodes = checkpoint.get("episodes", self.episodes)
            self.steps = checkpoint.get("steps", self.steps)

    def _extra_checkpoint_state(self):
        return {"staged": {
            "settings": self.settings, "phase": self.optimization_phase,
            "bunch_sequence": self.env.bunch_sequence_state(),
            "anchor": None if self.settings.get("full_actor_from_start", False) else self._anchor().state_dict(),
            "safe_evaluations": self.safe_evaluations,
            "last_gate_episode": self.last_gate_episode, "optics_updates": self.optics_updates,
            "last_probe_episode": self.last_probe_episode,
            "transmission_updates": self.transmission_updates, "pending_dual_costs": self.pending_dual_costs,
            "release_safe_evaluations": self.release_safe_evaluations,
            "release_started_episode": self.release_started_episode,
            "locked_release_fraction": self.locked_release_fraction,
            "resolved_training_schedule": self.resolved_training_schedule,
            "transmission_critic": None if self.transmission_critic is None else self.transmission_critic.state_dict(),
            "transmission_optimizer": None if self.transmission_optimizer is None else self.transmission_optimizer.state_dict(),
        }}

    def _restore_extra_checkpoint_state(self, checkpoint):
        staged = checkpoint["staged"]
        if not _matching_staged_settings(staged["settings"], self.settings):
            raise ValueError("Resume requires matching staged training settings")
        if staged["anchor"] is not None:
            self._anchor().load_state_dict(staged["anchor"])
        sequence = staged.get("bunch_sequence")
        if sequence is None:
            self.env.bunch_reset_count = staged.get("bunch_reset_count", 0)
        else:
            self.env.restore_bunch_sequence_state(sequence)
        self.optimization_phase = staged["phase"]
        self.safe_evaluations = staged["safe_evaluations"]
        self.last_gate_episode = staged["last_gate_episode"]
        self.last_probe_episode = staged.get("last_probe_episode")
        self.optics_updates = staged["optics_updates"]
        self.transmission_updates = staged["transmission_updates"]
        self.pending_dual_costs = staged["pending_dual_costs"]
        self.release_safe_evaluations = staged.get("release_safe_evaluations", 0)
        self.release_started_episode = staged.get("release_started_episode")
        self.locked_release_fraction = staged.get("locked_release_fraction")
        self.resolved_training_schedule = staged.get("resolved_training_schedule")
        if self.transmission_critic is not None:
            self.transmission_critic.load_state_dict(staged["transmission_critic"])
            self.transmission_optimizer.load_state_dict(staged["transmission_optimizer"])
