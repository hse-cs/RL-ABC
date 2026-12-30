"""Initialize a trainable feedback actor from a per-lattice settings vector."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl_framework.Agents.DDPG import Actor
from rl_framework.Utils_magnet_actions import ACTION_CHANNEL_INDEX, split_control_variable


class ReferenceInitializedActor(Actor):
    """Use a trainable per-decision bias plus an unrestricted state-dependent logit."""

    def __init__(self, observation_size, target_actions):
        horizon, action_size = target_actions.shape
        super().__init__(observation_size, action_size)
        self.horizon = horizon
        # Leave room for finite logits when a reference is on a control bound.
        bounded = torch.as_tensor(np.clip(target_actions, -.9999999, .9999999), dtype=torch.float32)
        self.decision_logits = nn.Parameter(torch.atanh(bounded))
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)

    def forward(self, state):
        distance = state[..., -2]
        decision = (self.horizon * (1 - distance)).round().long().clamp(0, self.horizon - 1)
        return torch.tanh(self.decision_logits[decision] + self.logits(state))


def build_reference_actor(env, observation_size, reference_file):
    path = Path(reference_file)
    values = json.loads(path.read_text())
    if not isinstance(values, dict):
        raise ValueError("Reference settings must map control names to physical values")
    registry = env.magnet_action_registry
    if len(registry) != env.constraint_layout.total_controllable_decisions:
        raise ValueError("Reference control order must match the configured constraint horizon")
    if set(values).difference(registry.variable_names):
        raise ValueError("Reference file contains controls absent from the lattice")
    target_actions = np.zeros((len(registry), env.action_space.shape[0]), dtype=np.float64)
    low, high = map(lambda value: np.asarray(value, dtype=np.float64), (env.action_space.low, env.action_space.high))
    for step, magnet in enumerate(registry.specs):
        mask = registry.policy_mask(step, env.reset_specific_keys_bool, reset_keys=env.reset_keys)
        for key in magnet.variable_names:
            channel = ACTION_CHANNEL_INDEX[split_control_variable(key)[1]]
            if not mask[channel]:
                if key in values and values[key] != 0:
                    raise ValueError(f"Reference contains a nonzero disabled control {key}")
                continue
            if key not in values:
                raise ValueError(f"Missing enabled control {key} in reference settings")
            value = float(values[key])
            if not low[channel] <= value <= high[channel]:
                raise ValueError(f"Reference control {key} is outside the configured bounds")
            target_actions[step, channel] = (2 * value - low[channel] - high[channel]) / (high[channel] - low[channel])
    return ReferenceInitializedActor(observation_size, target_actions)
