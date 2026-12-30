import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lk6_v5.reference_actor import ReferenceInitializedActor, build_reference_actor
from rl_framework.Utils_magnet_actions import build_magnet_action_registry


@pytest.mark.parametrize("horizon", [3, 7, 14])
def test_reference_policy_starts_exact_and_keeps_trainable_feedback(horizon):
    torch.manual_seed(42)
    target = np.tile(np.linspace(-.75, .75, horizon)[:, None], (1, 4))
    actor = ReferenceInitializedActor(61, target)
    states = torch.randn(horizon, 61)
    states[:, -2] = 1 - torch.arange(horizon, dtype=torch.float32) / horizon
    expected = torch.as_tensor(target, dtype=torch.float32)
    torch.testing.assert_close(actor(states), expected)
    torch.testing.assert_close(actor(states[0]), expected[0])

    learning = torch.optim.SGD(actor.parameters(), lr=.005)
    learning.zero_grad()
    (-actor(states)[0, 0]).backward()
    assert actor.decision_logits.grad[0, 0] != 0
    assert torch.count_nonzero(actor.mu.weight.grad) > 0
    learning.step()
    assert actor(states)[0, 0] > expected[0, 0]


def test_reference_file_respects_occurrence_order_and_action_mask(tmp_path):
    graph = [{"name": "Q2", "type": "QUAD", "attributes": {"K1": 0, "FSE": 0}},
             {"name": "Q1", "type": "QUAD", "attributes": {"K1": 0}}]
    registry = build_magnet_action_registry(graph, ["Q1K1", "Q2FSE", "Q2K1"])
    env = SimpleNamespace(
        magnet_action_registry=registry, constraint_layout=SimpleNamespace(total_controllable_decisions=2),
        reset_specific_keys_bool=True, reset_keys=["FSE"],
        action_space=SimpleNamespace(low=np.array([-20, -.005, -.005, -.005]),
                                     high=np.array([20, .005, .005, .005]), shape=(4,)),
    )
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"Q1K1": -10, "Q2K1": 5}))
    actor = build_reference_actor(env, 61, path)
    states = torch.zeros((2, 61))
    states[:, -2] = torch.tensor([1., .5])
    torch.testing.assert_close(actor(states), torch.tensor([[.25, 0., 0., 0.], [-.5, 0., 0., 0.]]))
    path.write_text(json.dumps({"Q1K1": -10, "Q2K1": 5, "Q2FSE": .001}))
    with pytest.raises(ValueError, match="nonzero disabled control"):
        build_reference_actor(env, 61, path)
