"""Commented DDPG-Lagrangian implementation for constraint-region version 1."""
from __future__ import annotations

import copy
import csv
import os
import pickle
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_framework.Agents.DDPG import DDPGAgent, device
from rl_framework.constraint_region import (
    DEFAULT_OPTICS_COST, OPTICS_KEYS, OPTICS_LOG_FIELDS, REPLAY_SCHEMA_VERSION, optics_log_values,
)


COEFFICIENT_LOG_FIELDS = (
    "training_episode", "episode_id", "constraint", "phase", "update_status",
    "lk6_particles", "episode_error_in_tolerances", "dual_update_input",
    "budget", "lambda_before", "lambda_after", "lambda_change",
)


@dataclass
class LagrangianTransition:
    """One numerical training transition; previews are deliberately absent."""

    observation: np.ndarray
    action: np.ndarray
    reward: float
    immediate_cost: np.ndarray
    next_observation: np.ndarray
    terminated: bool
    truncated: bool
    action_mask: np.ndarray
    next_action_mask: np.ndarray
    constraint_active: bool
    episode_id: str
    step_index: int
    terminal_cost_return: np.ndarray | None = None

    def validate(self, observation_dim: int, action_dim: int, cost_dim: int = 4) -> None:
        expected = {
            "observation": (self.observation, observation_dim),
            "next_observation": (self.next_observation, observation_dim),
            "action": (self.action, action_dim),
            "action_mask": (self.action_mask, action_dim),
            "next_action_mask": (self.next_action_mask, action_dim),
            "immediate_cost": (self.immediate_cost, cost_dim),
        }
        for name, (value, width) in expected.items():
            array = np.asarray(value, dtype=np.float32).reshape(-1)
            if array.shape != (width,):
                raise ValueError(f"{name} must have shape ({width},), got {array.shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} contains non-finite values")
        if self.terminal_cost_return is not None:
            value = np.asarray(self.terminal_cost_return, dtype=np.float32).reshape(-1)
            if value.shape != (cost_dim,) or not np.isfinite(value).all():
                raise ValueError("terminal_cost_return must contain four finite values")


class LagrangianReplayBuffer:
    """Typed, versioned replay with an explicit regional-cost sampling view."""

    SCHEMA = REPLAY_SCHEMA_VERSION
    TRANSITION_TYPE = LagrangianTransition

    def __init__(self, capacity: int, observation_dim: int, action_dim: int, cost_dim: int = 4,
                 *, learning_signal=DEFAULT_OPTICS_COST, transmission_floor=None,
                 allow_legacy_transmission_floor=False, failure_cost=None, exclude_failed_costs=False):
        self.capacity = int(capacity)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.cost_dim = int(cost_dim)
        self.learning_signal = learning_signal
        self.transmission_floor = transmission_floor
        self.allow_legacy_transmission_floor = allow_legacy_transmission_floor
        self.failure_cost = failure_cost
        self.exclude_failed_costs = exclude_failed_costs
        self.buffer: deque[LagrangianTransition] = deque(maxlen=self.capacity)

    def push(self, transition: LagrangianTransition) -> None:
        transition.validate(self.observation_dim, self.action_dim, self.cost_dim)
        self.buffer.append(transition)

    def __len__(self):
        return len(self.buffer)

    def _sample(self, rows: list[LagrangianTransition], batch_size: int):
        if not rows:
            raise ValueError("no eligible replay transitions")
        return random.sample(rows, min(int(batch_size), len(rows)))

    def sample_reward(self, batch_size: int):
        return self._sample(list(self.buffer), batch_size)

    def sample_cost(self, batch_size: int):
        # Cost supervision is regional.  Early terminal failure remains eligible
        # even if it happened before the region because it is an absorbing unsafe
        # outcome that the policy must not learn to exploit.
        rows = [
            transition for transition in self.buffer
            if transition.terminal_cost_return is not None
            and (transition.constraint_active or transition.terminated or transition.truncated)
        ]
        return self._sample(rows, batch_size)

    def assign_terminal_cost(self, episode_id: str, cost: np.ndarray, discount: float) -> None:
        """Label active transitions with endpoint return-to-go.

        Immediate physical cost remains sparse in storage.  This extra target is
        the explicitly selected propagation mechanism from the implementation
        plan: an active state learns the eventual authoritative outcome rather
        than being trained only against upstream zeros.
        """

        episode = [row for row in self.buffer if row.episode_id == episode_id]
        if not episode:
            return
        endpoint_step = max(row.step_index for row in episode)
        terminal_cost = np.asarray(cost, dtype=np.float32).reshape(self.cost_dim)
        for row in episode:
            if row.constraint_active or row.terminated or row.truncated:
                exponent = max(endpoint_step - row.step_index, 0)
                row.terminal_cost_return = terminal_cost * (float(discount) ** exponent)

    def save(self, filepath) -> None:
        payload = {
            "schema": self.SCHEMA,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "cost_dim": self.cost_dim,
            "capacity": self.capacity,
            "learning_signal": self.learning_signal,
            "transmission_floor": self.transmission_floor,
            "failure_cost": self.failure_cost,
            "exclude_failed_costs": self.exclude_failed_costs,
            "transitions": list(self.buffer),
        }
        path = os.path.abspath(os.fspath(filepath))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temporary = f"{path}.tmp-{os.getpid()}"
        try:
            with open(temporary, "wb") as stream:
                pickle.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def load(self, filepath, expected_obs_dim=None) -> None:
        with open(filepath, "rb") as stream:
            payload = pickle.load(stream)
        if not isinstance(payload, Mapping) or payload.get("schema") != self.SCHEMA:
            raise ValueError("incompatible replay schema; collect or explicitly migrate replay")
        expected = self.observation_dim if expected_obs_dim is None else int(expected_obs_dim)
        widths = (payload.get("observation_dim"), payload.get("action_dim"), payload.get("cost_dim"))
        if widths != (expected, self.action_dim, self.cost_dim):
            raise ValueError(
                f"replay dimensions {widths} are incompatible with "
                f"{(expected, self.action_dim, self.cost_dim)}"
            )
        if payload.get("learning_signal", DEFAULT_OPTICS_COST) != self.learning_signal:
            raise ValueError("Replay optics cost differs from the configured learning signal")
        if (payload.get("failure_cost") != self.failure_cost
                or payload.get("exclude_failed_costs", False) != self.exclude_failed_costs):
            raise ValueError("Replay failure-cost labels differ from the configured labels")
        if self.transmission_floor is not None:
            if "transmission_floor" in payload:
                if payload["transmission_floor"] != self.transmission_floor:
                    raise ValueError("Replay transmission floor differs from the configured floor")
            elif not self.allow_legacy_transmission_floor or self.transmission_floor[0] != "particles":
                raise ValueError("Replay has no recorded transmission floor; resume from its matching legacy checkpoint")
        rows = payload.get("transitions", [])
        for row in rows:
            if not isinstance(row, self.TRANSITION_TYPE):
                raise ValueError("replay contains an incompatible transition")
            row.validate(expected, self.action_dim, self.cost_dim)
        self.buffer = deque(rows, maxlen=self.capacity)


class CostCritic(nn.Module):
    """Predict four non-negative normalized endpoint errors from state/action."""

    def __init__(self, observation_dim: int, action_dim: int, cost_dim: int = 4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dim + action_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, cost_dim),
            nn.Softplus(),
        )

    def forward(self, observation, action):
        return self.network(torch.cat((observation, action), dim=-1))


def _batch(rows: list[LagrangianTransition]):
    """Convert typed rows to tensors while preserving [batch, feature] shapes."""

    def tensor(values):
        return torch.as_tensor(np.stack(values), dtype=torch.float32, device=device)

    return {
        "observation": tensor([row.observation for row in rows]),
        "action": tensor([row.action for row in rows]),
        "reward": tensor([[row.reward] for row in rows]),
        "immediate_cost": tensor([row.immediate_cost for row in rows]),
        "next_observation": tensor([row.next_observation for row in rows]),
        "done": tensor([[float(row.terminated or row.truncated)] for row in rows]),
        "action_mask": tensor([row.action_mask for row in rows]),
        "next_action_mask": tensor([row.next_action_mask for row in rows]),
        "constraint_active": tensor([[float(row.constraint_active)] for row in rows]),
        "terminal_cost_return": tensor([row.terminal_cost_return for row in rows])
        if all(row.terminal_cost_return is not None for row in rows)
        else None,
    }


class DDPGLagrangianAgent(DDPGAgent):
    """DDPG plus four regional cost critics and projected dual variables.

    Reward learning remains ordinary DDPG.  A separate cost critic predicts the
    four normalized authoritative errors.  The actor sees this penalty only for
    replay states marked ``constraint_active``.  Non-negative multipliers adapt
    the strength of each constraint relative to its configured budget.
    """

    CHECKPOINT_SCHEMA = "ddpg_lagrangian_constraint_region_v1"

    def __init__(self, *args, lagrangian_config: Mapping[str, Any], **kwargs):
        super().__init__(*args, **kwargs)
        config = dict(lagrangian_config)
        self.cost_dim = 4
        self.cost_discount = float(config.get("cost_discount", 1.0))
        self.cost_budgets = torch.as_tensor(
            config.get("budgets", self.env.constraint_spec.budgets or [1.0] * self.cost_dim),
            dtype=torch.float32, device=device,
        )
        if self.cost_budgets.shape != (self.cost_dim,):
            raise ValueError("lagrangian budgets must contain four values")
        self.dual_learning_rate = float(config.get("dual_learning_rate", 0.01))
        # A JSON null leaves the nonnegative dual domain unbounded above.
        cap = config.get("lambda_max", 30.0)
        self.lambda_max = float("inf") if cap is None else float(cap)
        if not self.lambda_max >= 0:
            raise ValueError("lambda_max must be nonnegative or null")
        initial = float(config.get("initial_multiplier", 0.1))
        self.lagrange_multipliers = torch.full((self.cost_dim,), initial, device=device)
        if hasattr(self, "env"):
            self.env.current_lagrange_multipliers = (
                self.lagrange_multipliers.detach().cpu().tolist()
            )
        if not kwargs.get("load", False):
            for index, key in enumerate(("alphax", "betax", "alphay", "betay")):
                self.writer.add_scalar(
                    f"lagrange/{key}",
                    float(self.lagrange_multipliers[index].detach().cpu()),
                    self.steps,
                )
        self.buffer = LagrangianReplayBuffer(
            int(config.get("replay_capacity", kwargs.get("max_size", 1_000_000))),
            self.input_dims,
            self.n_actions,
            self.cost_dim,
            learning_signal=self.env.constraint_spec.learning_signal,
        )
        self.cost_critic = CostCritic(self.input_dims, self.n_actions, self.cost_dim).to(device)
        self.cost_critic_target = copy.deepcopy(self.cost_critic)
        self.cost_optimizer = torch.optim.Adam(
            self.cost_critic.parameters(), lr=float(config.get("cost_learning_rate", 3e-4))
        )
        self.last_lagrangian_losses: dict[str, Any] = {}
        self.best_constraint_rank = None
        self._prepare_dual_update_log(load=bool(kwargs.get("load", False)))

    def _prepare_dual_update_log(self, load: bool) -> None:
        """Create the direct cost-to-multiplier audit requested for campaigns."""

        diagnostics = getattr(self.env, "_constraint_logger", None)
        directory = (
            diagnostics.directory if diagnostics is not None
            else Path(self.logs_dir)
        )
        directory.mkdir(parents=True, exist_ok=True)
        self.dual_update_log_path = directory / "lagrange_dual_updates.csv"
        exists = self.dual_update_log_path.exists() and self.dual_update_log_path.stat().st_size > 0
        self._dual_log_file = self.dual_update_log_path.open(
            "a" if load else "w", newline="", encoding="utf-8"
        )
        fields = ["episode_id", "training_episode", "global_step", "optics_valid", "cost_is_sentinel", "reason"]
        for key in ("alphax", "betax", "alphay", "betay"):
            fields.extend((f"cost_{key}", f"budget_{key}", f"lambda_before_{key}", f"lambda_after_{key}"))
        self._dual_log_writer = csv.DictWriter(self._dual_log_file, fieldnames=fields)
        if not load or not exists:
            self._dual_log_writer.writeheader()
            self._dual_log_file.flush()
        env_log = getattr(getattr(self.env, "file_handler", None), "name", None)
        run_dir = Path(env_log).parent if isinstance(env_log, str) else directory
        path = run_dir / "lagrange_coefficients.csv"
        append = load and path.exists() and path.stat().st_size > 0
        self._coefficient_log_file = path.open("a" if append else "w", newline="", encoding="utf-8")
        self._coefficient_log_writer = csv.DictWriter(self._coefficient_log_file, COEFFICIENT_LOG_FIELDS)
        if not append:
            self._coefficient_log_writer.writeheader()
            self._coefficient_log_file.flush()

    def _log_dual_update(self, constraint, immediate, before, after,
                         *, update_input=None, status="update_applied") -> None:
        row = {
            "episode_id": constraint["episode_id"],
            "training_episode": self.episodes + 1,
            "global_step": self.steps,
            "optics_valid": immediate["optics_valid"],
            "cost_is_sentinel": immediate["cost_is_sentinel"],
            "reason": immediate.get("reason"),
        }
        costs = immediate["learning_cost"]
        normalized_error = immediate.get("normalized_error", costs)
        budgets = self.cost_budgets.detach().cpu().tolist()
        for index, key in enumerate(("alphax", "betax", "alphay", "betay")):
            row[f"cost_{key}"] = None if costs is None else float(costs[index])
            row[f"budget_{key}"] = float(budgets[index])
            row[f"lambda_before_{key}"] = float(before[index])
            row[f"lambda_after_{key}"] = float(after[index])
        self._dual_log_writer.writerow(row)
        self._dual_log_file.flush()
        if not hasattr(self, "_coefficient_log_writer"):
            return
        for index, key in enumerate(OPTICS_KEYS):
            self._coefficient_log_writer.writerow({
                "training_episode": row["training_episode"],
                "episode_id": row["episode_id"],
                "constraint": key,
                "phase": getattr(self, "optimization_phase", "joint_training"),
                "update_status": status,
                "lk6_particles": constraint.get("target_number_of_particles"),
                "episode_error_in_tolerances": None if normalized_error is None or not immediate["optics_valid"]
                else float(normalized_error[index]),
                "dual_update_input": None if update_input is None else float(update_input[index]),
                "budget": float(budgets[index]),
                "lambda_before": before[index],
                "lambda_after": after[index],
                "lambda_change": after[index] - before[index],
            })
        self._coefficient_log_file.flush()

    def _record_transition(self, s, a, r, s2, d, action_mask, next_action_mask, constraint, cost):
        transition = self.buffer.TRANSITION_TYPE(
            observation=np.asarray(s, np.float32).copy(),
            action=np.asarray(a, np.float32).reshape(-1) * np.asarray(action_mask, np.float32),
            reward=float(r),
            immediate_cost=np.asarray(cost, np.float32),
            next_observation=np.asarray(s2, np.float32).copy(),
            terminated=bool(d),
            truncated=False,
            action_mask=np.asarray(action_mask, np.float32).copy(),
            next_action_mask=np.asarray(next_action_mask, np.float32).copy(),
            constraint_active=bool(constraint["constraint_active"]),
            episode_id=str(constraint["episode_id"]),
            step_index=int(constraint["step_index"]),
        )
        self.buffer.push(transition)
        return transition

    def remember(self, s, a, r, s2, d, action_mask, next_action_mask):
        """Copy only the compact training fields from the environment contract."""

        constraint = getattr(self.env, "last_constraint_info", None)
        if not isinstance(constraint, Mapping):
            raise RuntimeError("constraint environment did not publish last_constraint_info")
        immediate = constraint["immediate"]
        transition = self._record_transition(
            s, a, r, s2, d, action_mask, next_action_mask, constraint, immediate["learning_cost"]
        )
        if bool(immediate["evaluated"]):
            observed = np.asarray(immediate["learning_cost"], np.float32)
            self.buffer.assign_terminal_cost(
                transition.episode_id, observed, self.cost_discount
            )
            before = self.lagrange_multipliers.detach().cpu().tolist()
            self.update_lagrange_multipliers(observed)
            after = self.lagrange_multipliers.detach().cpu().tolist()
            self._log_dual_update(constraint, immediate, before, after, update_input=observed)

    def learn(self):
        """Compatibility entry point used by the existing training loop."""

        return self.update()

    def update(self):
        """Run one reward, cost, actor, and target update when replay is ready."""

        if len(self.buffer) < self.batch_size:
            return None
        reward_batch = _batch(self.buffer.sample_reward(self.batch_size))
        reward_loss = self.update_reward_critic(reward_batch)
        cost_loss = self.update_cost_critic()

        self.critic_updates += 1
        update_actor, actor_lr, phase = self.actor_protection.decision(
            self.critic_updates, self.base_actor_lr
        )
        self.actor_protection_phase = phase
        actor_loss = None
        if update_actor:
            for group in self.actor_optimizer.param_groups:
                group["lr"] = actor_lr
            actor_loss = self.update_actor(reward_batch)
            self.actor_updates += 1
        self.soft_update_targets(update_actor=update_actor, update_cost=cost_loss is not None)
        self.last_lagrangian_losses = {
            "reward_critic": float(reward_loss),
            "cost_critic": None if cost_loss is None else float(cost_loss),
            "actor": None if actor_loss is None else float(actor_loss),
            "multipliers": self.lagrange_multipliers.detach().cpu().tolist(),
        }
        return self.last_lagrangian_losses

    def update_reward_critic(self, batch):
        """Fit scalar Qr with the standard masked DDPG Bellman target.

        Shapes are observation ``[B,61]``, action ``[B,4]``, and Q ``[B,1]``.
        Target networks and next actions are evaluated without gradients.
        """

        action = batch["action"] * batch["action_mask"]
        with torch.no_grad():
            next_action = self.actor_target(batch["next_observation"]) * batch["next_action_mask"]
            target = batch["reward"] + (1 - batch["done"]) * self.gamma * self.critic_target(
                batch["next_observation"], next_action
            )
        prediction = self.critic(batch["observation"], action)
        loss = F.mse_loss(prediction, target)
        self.critic_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.critic_optimizer.step()
        return loss.detach().item()

    def update_cost_critic(self):
        """Fit Qc only on active-region/absorbing transitions.

        The selected v1 target is the four-component endpoint return-to-go
        ``[B,4]`` assigned after the authoritative result arrives.  Preview
        optics cannot enter this buffer and therefore cannot enter this loss.
        """

        try:
            rows = self.buffer.sample_cost(self.batch_size)
        except ValueError:
            return None
        batch = _batch(rows)
        target = batch["terminal_cost_return"]
        prediction = self.cost_critic(
            batch["observation"], batch["action"] * batch["action_mask"]
        )
        loss = F.smooth_l1_loss(prediction, target)
        self.cost_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.cost_critic.parameters(), 5.0)
        self.cost_optimizer.step()
        return loss.detach().item()

    def update_actor(self, batch):
        """Maximize reward and penalize predicted costs only in the region.

        Q networks are frozen so gradients flow through their action inputs into
        the actor, not into critic parameters.  ``constraint_active`` has shape
        ``[B,1]`` and broadcasts across the four costs.  Outside the region its
        exact zero removes the Lagrangian branch from the actor objective.
        """

        for model in (self.critic, self.cost_critic):
            model.requires_grad_(False)
        policy_action = self.actor(batch["observation"]) * batch["action_mask"]
        reward_value = self.critic(batch["observation"], policy_action)
        predicted_cost = self.cost_critic(batch["observation"], policy_action)
        weighted_cost = (
            predicted_cost * self.lagrange_multipliers[None, :]
        ).sum(dim=-1, keepdim=True)
        loss = (
            -reward_value + batch["constraint_active"] * weighted_cost
        ).mean()
        self.actor_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        for model in (self.critic, self.cost_critic):
            model.requires_grad_(True)
        return loss.detach().item()

    def update_lagrange_multipliers(self, evaluated_cost):
        """Projected dual ascent from current evaluated physical outcomes only."""

        observed = torch.as_tensor(evaluated_cost, dtype=torch.float32, device=device)
        if observed.shape != (self.cost_dim,) or not torch.isfinite(observed).all():
            raise ValueError("evaluated cost must contain four finite values")
        with torch.no_grad():
            self.lagrange_multipliers.add_(
                self.dual_learning_rate * (observed - self.cost_budgets)
            ).clamp_(0.0, self.lambda_max)
        if hasattr(self, "env"):
            self.env.current_lagrange_multipliers = (
                self.lagrange_multipliers.detach().cpu().tolist()
            )
        if hasattr(self, "writer"):
            for index, key in enumerate(("alphax", "betax", "alphay", "betay")):
                self.writer.add_scalar(
                    f"lagrange/{key}",
                    float(self.lagrange_multipliers[index].detach().cpu()),
                    self.steps,
                )

    def soft_update_targets(self, *, update_actor: bool, update_cost: bool):
        """Polyak-average only networks whose online counterparts were updated."""

        self.soft_update(self.critic, self.critic_target)
        if update_actor:
            self.soft_update(self.actor, self.actor_target)
        if update_cost:
            self.soft_update(self.cost_critic, self.cost_critic_target)

    @staticmethod
    def _constraint_rank(info):
        """Rank evaluated policies by feasibility, violation, then survival."""

        immediate = info["constraint"]["immediate"]
        particles = int(info.get("number_of_particles", 0))
        if not immediate["evaluated"] or not immediate["optics_valid"]:
            return (0, -1e30, particles)
        errors = immediate.get("normalized_error", immediate["learning_cost"])
        worst_error = max(errors)
        return (2 if worst_error <= 1.0 else 1, -float(worst_error), particles)

    def _evaluation_values(self, info):
        return info.get("number_of_particles", 0), info["constraint"]["immediate"]["learning_cost"]

    def evaluate(self, episodes=1, *, bunch_seeds=None):
        """Evaluate without exploration and select checkpoints by constraints.

        The historical DDPG implementation selected "best" solely by surviving
        particles.  For this campaign authoritative constraint feasibility must
        dominate, followed by smaller worst normalized error and then survival.
        Preview values are never considered.
        """

        self.evaluation_count += 1
        path = Path(self.logs_dir) / (
            f"lagrangian_eval_episode_{self.episodes:04d}_"
            f"step_{self.steps:07d}_eval_{self.evaluation_count:03d}.csv"
        )
        fields = [
            "evaluation_episode", "training_episode", "reward", "particles",
            "target_reached", "optics_valid", "cost_is_sentinel", "max_cost",
            "alphax_cost", "betax_cost", "alphay_cost", "betay_cost",
            "lambda_alphax", "lambda_betax", "lambda_alphay", "lambda_betay",
            "episode_id", "elegant_bunch_seed", *OPTICS_LOG_FIELDS,
        ]
        ranks, observations = [], []
        self.actor.eval()
        previous_eval_mode = getattr(self.env, "eval_mode", False)
        self.env.eval_mode = True
        try:
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                seeds = [None] * int(episodes) if bunch_seeds is None else bunch_seeds
                for evaluation_episode, bunch_seed in enumerate(seeds, start=1):
                    if bunch_seed is None:
                        state, _ = self.env.reset()
                    else:
                        state, _ = self.env.reset(options={"bunch_seed": bunch_seed})
                    info = None
                    for _ in range(int(self.env.max_num_of_vars)):
                        action = self.choose_action(state, greedy=0.0, log_source="eval")
                        state, _, terminated, truncated, info = self.env.step(
                            action, self.convert
                        )
                        if terminated or truncated:
                            break
                    if info is None:
                        raise RuntimeError("evaluation produced no environment transition")
                    rank = self._constraint_rank(info)
                    ranks.append(rank)
                    observations.append(info)
                    immediate = info["constraint"]["immediate"]
                    particles, costs = self._evaluation_values(info)
                    multipliers = self.lagrange_multipliers.detach().cpu().tolist()
                    writer.writerow({
                        "evaluation_episode": evaluation_episode,
                        "training_episode": self.episodes,
                        "reward": info["reward"],
                        "episode_id": info["constraint"]["episode_id"],
                        "elegant_bunch_seed": info["constraint"].get("elegant_bunch_seed"),
                        "particles": particles,
                        "target_reached": info["constraint"]["target_reached"],
                        "optics_valid": immediate["optics_valid"],
                        "cost_is_sentinel": immediate["cost_is_sentinel"],
                        "max_cost": max(costs) if costs[0] is not None else None,
                        "alphax_cost": costs[0], "betax_cost": costs[1],
                        "alphay_cost": costs[2], "betay_cost": costs[3],
                        "lambda_alphax": multipliers[0], "lambda_betax": multipliers[1],
                        "lambda_alphay": multipliers[2], "lambda_betay": multipliers[3],
                        **optics_log_values(
                            immediate, self.env.constraint_spec.targets, self.env.constraint_spec.tolerances,
                        ),
                    })
                    stream.flush()
        finally:
            self.env.eval_mode = previous_eval_mode
            self.actor.train()

        # Select against the worst evaluated bunch so one unsafe rollout cannot
        # be hidden by stronger performance on the other bunches.
        policy_rank = min(ranks)
        if not getattr(self, "checkpoint_evaluation_only", False):
            if self.best_constraint_rank is None or policy_rank > tuple(self.best_constraint_rank):
                self.best_constraint_rank = tuple(policy_rank)
                self.best_eval_particles = min(rank[2] for rank in ranks)
                self.save_models(tag="best")
            self._after_evaluation(observations)
            if self.replay_buffer_path:
                self.buffer.save(self.replay_buffer_path)
            self.save_models(tag="last")
        print(
            f"Lagrangian evaluation episode={self.episodes} rank={policy_rank} log={path}",
            flush=True,
        )

    def _after_evaluation(self, observations):
        """Hook for training schedules driven by fixed-seed evaluations."""

    def _extra_checkpoint_state(self):
        return {}

    def _restore_extra_checkpoint_state(self, checkpoint):
        pass

    def save_models(self, tag="last"):
        os.makedirs(self.models_dir, exist_ok=True)
        if tag == "best":
            return super().save_models(tag=tag)
        payload = {
            "schema": self.CHECKPOINT_SCHEMA,
            "steps": self.steps,
            "episodes": self.episodes,
            "evaluation_count": self.evaluation_count,
            "run_id": self.run_id,
            "best_eval_particles": self.best_eval_particles,
            "best_constraint_rank": self.best_constraint_rank,
            "last_greedy": self.last_greedy,
            "critic_updates": self.critic_updates,
            "actor_updates": self.actor_updates,
            "actor_protection_phase": self.actor_protection_phase,
            "replay_buffer_size": len(self.buffer),
            "input_dims": self.input_dims,
            "cost_dim": self.cost_dim,
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "cost_critic": self.cost_critic.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "cost_critic_target": self.cost_critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "cost_optimizer": self.cost_optimizer.state_dict(),
            "lagrange_multipliers": self.lagrange_multipliers,
            "cost_budgets": self.cost_budgets,
            "cost_discount": self.cost_discount,
            "dual_learning_rate": self.dual_learning_rate,
            "lambda_max": self.lambda_max,
            "constraint_specification_hash": self.env.constraint_spec.specification_hash,
            "constraint_layout_hash": self.env.constraint_layout.layout_hash,
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            **self._extra_checkpoint_state(),
        }
        self._atomic_torch_save(
            payload, os.path.join(self.models_dir, "ddpg_lagrangian_checkpoint_last.pth")
        )

    def load_models(self, tag="last"):
        if tag == "best":
            return super().load_models(tag=tag)
        path = os.path.join(self.models_dir, "ddpg_lagrangian_checkpoint_last.pth")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Requested checkpoint not found: {path}")
        # This local continuation checkpoint includes NumPy RNG state in
        # addition to tensors. Load only checkpoints from this trusted run.
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if checkpoint.get("schema") != self.CHECKPOINT_SCHEMA:
            raise ValueError("incompatible DDPG-Lagrangian checkpoint schema")
        if checkpoint.get("input_dims") != self.input_dims or checkpoint.get("cost_dim") != self.cost_dim:
            raise ValueError("checkpoint observation/cost dimensions are incompatible")
        if checkpoint.get("constraint_specification_hash") != self.env.constraint_spec.specification_hash:
            raise ValueError("checkpoint constraint specification is incompatible")
        if checkpoint.get("constraint_layout_hash") != self.env.constraint_layout.layout_hash:
            raise ValueError("checkpoint controllable-decision layout is incompatible")
        saved_budgets = checkpoint["cost_budgets"].detach().cpu()
        if not torch.equal(saved_budgets, self.cost_budgets.detach().cpu()):
            raise ValueError("checkpoint cost budgets are incompatible")
        for key in ("cost_discount", "dual_learning_rate", "lambda_max"):
            if checkpoint[key] != getattr(self, key):
                raise ValueError(f"checkpoint {key} is incompatible")
        expected_replay_size = checkpoint["replay_buffer_size"]
        if (
            not getattr(self, "checkpoint_evaluation_only", False)
            and len(self.buffer) != expected_replay_size
        ):
            raise ValueError(
                f"Checkpoint expects {expected_replay_size} replay transitions, "
                f"but {len(self.buffer)} were loaded. Resume with its matching replay buffer."
            )
        for name in (
            "actor", "critic", "cost_critic", "actor_target", "critic_target",
            "cost_critic_target",
        ):
            getattr(self, name).load_state_dict(checkpoint[name])
        for name in ("actor_optimizer", "critic_optimizer", "cost_optimizer"):
            getattr(self, name).load_state_dict(checkpoint[name])
        self.lagrange_multipliers.copy_(checkpoint["lagrange_multipliers"].to(device))
        self.env.current_lagrange_multipliers = (
            self.lagrange_multipliers.detach().cpu().tolist()
        )
        self.steps = int(checkpoint["steps"])
        self.episodes = int(checkpoint.get("episodes", 0))
        self.evaluation_count = int(checkpoint.get("evaluation_count", 0))
        self.best_eval_particles = int(checkpoint.get("best_eval_particles", -1))
        saved_rank = checkpoint.get("best_constraint_rank")
        self.best_constraint_rank = None if saved_rank is None else tuple(saved_rank)
        self.last_greedy = checkpoint.get("last_greedy")
        self.critic_updates = int(checkpoint.get("critic_updates", 0))
        self.actor_updates = int(checkpoint.get("actor_updates", 0))
        self.actor_protection_phase = checkpoint.get("actor_protection_phase", "joint_training")
        self._restore_extra_checkpoint_state(checkpoint)
        random.setstate(checkpoint["python_random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.set_rng_state(checkpoint["torch_random_state"].cpu())

