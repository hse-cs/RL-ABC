from copy import deepcopy
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from lk6_v5.staged import (
    DDPGLagrangianAgent, FullReleaseReplay, StagedLagrangianAgent, StagedReplay, StagedTransition,
    _critic_replay_threshold, _matching_staged_settings, configured_transmission_floor,
    resolve_training_schedule,
)
from rl_framework.Utils_magnet_actions import build_magnet_action_registry
from rl_framework.constraint_region import ConstraintSpec, resolve_constraint_layout


def test_transmission_floor_uses_the_explicit_count_or_actual_bunch_size():
    agent = object.__new__(StagedLagrangianAgent)
    count_floor = {"minimum_transmission_particles": 200}
    both = {**count_floor, "minimum_transmission_percent": 20}
    assert _matching_staged_settings(count_floor, both)
    constraint = {
        "target_reached": True, "target_number_of_particles": 200,
        "initial_number_of_particles": 1001,
        "immediate": {"evaluated": True, "optics_valid": True, "cost_is_sentinel": False,
                      "learning_cost": [0, 0, 0, 0]},
    }
    for settings in (count_floor, both):
        agent.settings = settings
        assert not agent._outcome(constraint)[2]
    agent.settings = {"minimum_transmission_particles": None, "minimum_transmission_percent": 20}
    assert agent._outcome(constraint)[2]
    constraint["target_number_of_particles"] = 201
    assert not agent._outcome(constraint)[2]
    constraint["immediate"]["optics_valid"] = False
    assert agent._outcome(constraint)[2]
    with pytest.raises(ValueError, match="minimum_transmission_percent"):
        configured_transmission_floor({})


@pytest.mark.parametrize(("horizon", "before_target", "window"), ((1, 1, 0), (10, 10, 0), (15, 15, 3), (10, 8, 0)))
def test_staged_training_derives_its_horizon_from_the_layout(monkeypatch, horizon, before_target, window):
    def base_init(agent, *args, **kwargs):
        agent.env = SimpleNamespace(
            constraint_layout=SimpleNamespace(
                total_controllable_decisions=horizon, controls_before_constraint=before_target,
                constraint_region_size=window,
            ),
            constraint_spec=SimpleNamespace(learning_signal="legacy_log_hinge"),
        )
        agent.buffer = SimpleNamespace(capacity=512)
        agent.input_dims, agent.n_actions, agent.batch_size, agent.eval_interval = 61, 4, 128, 10

    monkeypatch.setattr(DDPGLagrangianAgent, "__init__", base_init)
    config = {"staged": {"minimum_transmission_particles": 200, "failure_handling": "filter_only",
                         "full_actor_from_start": window == 0, "probe_interval": 10}}
    if horizon != before_target:
        with pytest.raises(ValueError, match="after the last controllable magnet"):
            StagedLagrangianAgent(lagrangian_config=config)
    else:
        StagedLagrangianAgent(lagrangian_config=config)


@pytest.mark.parametrize(("count", "window", "expected"), [
    (12, 5, [(7, 0), (8, 0), (9, 0), (10, 0)]),
    (10, 5, [(5, 0), (6, 0), (7, 0), (8, 0)]),
    (2, 2, [(0, 0), (1, 3)]),
])
def test_probe_uses_layout_and_enabled_channels(count, window, expected):
    graph = [
        {"name": f"Q{i}", "type": "QUAD", "controllable": True,
         "attributes": {"K1": 0, "HKICK": 0} if i == 0 else {"K1": 0}}
        for i in range(count - 1)
    ]
    graph += [
        {"name": "B", "type": "CSBEND", "controllable": True, "attributes": {"FSE": 0}},
        {"name": "Target", "type": "MARK", "attributes": {}},
    ]
    variables = [f"{node['name']}{key}" for node in graph for key in node["attributes"]]
    layout = resolve_constraint_layout(
        graph, ConstraintSpec(enabled=True, mode="lagrangian", target_element="Target", region_size=window),
    )
    registry = build_magnet_action_registry(graph, variables)
    assert len(variables) == count + 1 and len(registry) == layout.controls_before_constraint == count
    np.testing.assert_array_equal(registry.policy_mask(0, False), [1, 1, 0, 0])
    agent = object.__new__(StagedLagrangianAgent)
    agent.env = SimpleNamespace(constraint_layout=layout, magnet_action_registry=registry, eval_mode=False,
                                reset_specific_keys_bool=False, reset_keys=[])
    agent.episodes = 42
    agent._audit_log = lambda *args: None
    calls = []

    def probe(step, sign, channel):
        calls.append((step, channel, sign))
        return dict(usable=True, predicted=sign, measured=sign)

    agent._probe_action = probe
    assert agent._probe_critics()
    assert calls == [(step, channel, sign) for step, channel in expected for sign in (-1, 1)]
    assert not agent.env.eval_mode


def test_replay_rejects_different_transmission_labels(tmp_path):
    path = tmp_path / "replay.pkl"
    StagedReplay(10, 61, 4, transmission_floor=("particles", 400)).save(path)
    with pytest.raises(ValueError, match="transmission floor differs"):
        StagedReplay(10, 61, 4, transmission_floor=("percent", 20)).load(path)


def test_replay_rejects_different_failure_cost_labels(tmp_path):
    path = tmp_path / "replay.pkl"
    StagedReplay(10, 61, 4, failure_cost=(10, 10, 10, 10)).save(path)
    StagedReplay(10, 61, 4, failure_cost=(10, 10, 10, 10)).load(path)
    with pytest.raises(ValueError, match="failure-cost labels differ"):
        StagedReplay(10, 61, 4, exclude_failed_costs=True).load(path)


def test_training_resets_switch_bunch_after_configured_episode_count():
    agent = object.__new__(StagedLagrangianAgent)
    sampling = {
        "randomize_on_reset": True, "fixed_bunch_seed": 42, "fixed_seed_episodes": 50,
    }
    agent.settings = {"bunch_sampling": sampling}
    agent.seed = 123
    agent.env = SimpleNamespace(reset=lambda **kwargs: kwargs)

    assert agent._reset_training_episode(0) == {"options": {"bunch_seed": 42}}
    assert agent._reset_training_episode(49) == {"options": {"bunch_seed": 42}}
    assert agent._reset_training_episode(50) == {}
    assert agent._reset_training_episode(51) == {}
    sampling["randomize_on_reset"] = False
    assert agent._reset_training_episode(50) == {"options": {"bunch_seed": 42}}


def test_training_schedule_defaults_and_absolute_actor_override():
    settings = {"training_schedule": {}, "full_release": {"ramp_fraction": 0.6}}
    assert resolve_training_schedule(settings, 1000) == {
        "budget_episodes": 1000,
        "critic_start_after_episodes": 100,
        "actor_start_after_episodes": 250,
        "ramp_episodes": 600,
    }
    assert resolve_training_schedule(settings, 101)["actor_start_after_episodes"] == 26
    settings["training_schedule"].update(actor_start_after_episodes=1000)
    assert resolve_training_schedule(settings, 2000)["actor_start_after_episodes"] == 500
    settings["training_schedule"]["use_episode_overrides"] = True
    settings["full_release"]["ramp_episodes"] = 400
    resolved = resolve_training_schedule(settings, 2000)
    assert resolved["critic_start_after_episodes"] == 200
    assert resolved["actor_start_after_episodes"] == 1000
    assert resolved["ramp_episodes"] == 400
    assert resolve_training_schedule({}, 1000)["critic_start_after_episodes"] == 0


def test_budget_schedule_blocks_critic_updates_until_configured_episode():
    agent = object.__new__(StagedLagrangianAgent)
    agent.resolved_training_schedule = resolve_training_schedule({"training_schedule": {}}, 1000)
    agent.critic_replay_threshold = 1024
    agent.buffer = [None] * 1024
    agent.episodes = 99
    # A full replay target alone cannot trigger the optimizer early.
    agent.update()
    agent.buffer = [None] * 1023
    agent.episodes = 100
    agent.update()


def test_replay_threshold_respects_batch_and_capacity():
    settings = {"training_schedule": {"critic_min_replay_transitions": None}}
    assert _critic_replay_threshold(settings, 128, 4096) == 128
    settings["training_schedule"]["critic_min_replay_transitions"] = 32
    assert _critic_replay_threshold(settings, 128, 4096) == 128
    settings["training_schedule"]["critic_min_replay_transitions"] = 4096
    assert _critic_replay_threshold(settings, 128, 4096) == 4096
    with pytest.raises(ValueError, match="exceeds replay capacity"):
        _critic_replay_threshold(settings, 128, 4095)


def test_transmission_waits_for_first_terminal_label():
    agent = object.__new__(StagedLagrangianAgent)
    agent.buffer = StagedReplay(10, 61, 4)
    agent.batch_size = 1
    agent.transmission_updates = 0
    assert agent._update_transmission() is None
    assert agent.transmission_updates == 0


def test_actor_updates_with_only_reward_and_optics_critics():
    agent = object.__new__(StagedLagrangianAgent)
    agent.settings = {"full_actor_from_start": True, "actor_freeze_episodes": 200}
    agent.episodes = 199
    assert agent._actor_is_frozen()
    assert agent._release_fraction() == 1.0
    agent.episodes = 200
    assert not agent._actor_is_frozen()
    agent.actor = nn.Linear(2, 4)
    agent.critic = nn.Bilinear(2, 4, 1, bias=False)
    agent.cost_critic = nn.Bilinear(2, 4, 4, bias=False)
    agent.transmission_critic = None
    agent.lagrange_multipliers = torch.full((4,), 0.1)
    agent.actor_optimizer = torch.optim.SGD(agent.actor.parameters(), lr=0.1)
    agent._anchor = lambda: pytest.fail("Full actor from start should bypass the anchor")
    with torch.no_grad():
        agent.critic.weight.fill_(1.0)
        agent.cost_critic.weight.fill_(1.0)
    agent.actor_updates = 0
    before = agent.actor.weight.detach().clone()
    batch = {"observation": torch.ones(1, 2), "action_mask": torch.ones(1, 4),
             "constraint_active": torch.zeros(1, 1)}

    assert agent._release_fraction() == 1.0
    assert np.isfinite(agent._update_actor_policy(batch))
    assert agent.actor_updates == 1
    assert not torch.equal(agent.actor.weight, before)
    assert agent.critic.weight.grad is None
    assert agent.cost_critic.weight.grad is None


def test_staged_replay_learns_failure_without_fabricated_optics(tmp_path):
    replay = StagedReplay(10, 61, 4)
    zeros = np.zeros(61, dtype=np.float32)
    action = np.zeros(4, dtype=np.float32)
    for episode_id in ("early_failure", "valid"):
        for step in (0, 7):
            replay.push(StagedTransition(
                zeros, action, 0.0, action, zeros, step == 7, False,
                action, action, step == 7, episode_id, step,
            ))
        cost = None if episode_id == "early_failure" else [25., 30., 5., 47.]
        replay.label_episode(episode_id, cost is None, cost, 1)

    assert [row.transmission_failure for row in replay.buffer] == [1, 1, 0, 0]
    assert replay.buffer[1].terminal_cost_return is None
    assert replay.sample_cost(10)[0].terminal_cost_return.tolist() == [25., 30., 5., 47.]
    path = tmp_path / "replay.pkl"
    replay.save(path)
    loaded = StagedReplay(10, 61, 4)
    loaded.load(path)
    assert len(loaded.sample_transmission(10)) == 4
    assert len(loaded.sample_cost(10)) == 1


def test_composite_policy_preserves_upstream_actions_and_bounds_downstream():
    agent = object.__new__(StagedLagrangianAgent)
    agent.settings = {"action_radius": 0.01}
    agent.anchor = nn.Linear(2, 4)
    actor = nn.Linear(2, 4)
    with torch.no_grad():
        agent.anchor.weight.zero_()
        agent.anchor.bias.fill_(0.25)
        actor.weight.zero_()
        actor.bias.fill_(0.75)
    output = agent._policy_action(torch.tensor([[0., 0.], [0., 1.]]), actor)
    assert output[0].detach().tolist() == [0.25] * 4
    assert output[1].detach().tolist() == pytest.approx([0.26] * 4)


@pytest.mark.parametrize("mode", ["transmission_critic", "optics_cost", "filter_only"])
def test_initial_gates_require_probe_and_consecutive_safe_evaluations(mode):
    agent = object.__new__(StagedLagrangianAgent)
    agent.settings = {
        "minimum_transmission_particles": 400, "warmup_optics_updates": 1200,
        "probe_interval": 45, "safe_evaluations": 2, "training_schedule": {},
        "failure_handling": mode,
    }
    agent.last_gate_episode = None
    agent.last_probe_episode = None
    agent.resolved_training_schedule = {
        "critic_start_after_episodes": 100, "actor_start_after_episodes": 150,
    }
    agent.critic_replay_threshold = 1
    agent.buffer = [None]
    agent.safe_evaluations = 0
    agent.optics_updates = 1200
    agent.transmission_updates = 1230 if mode == "transmission_critic" else 0
    agent.optimization_phase = "critic_warmup"
    agent.pending_dual_costs = []
    agent._audit_log = lambda *args: None
    probes = []
    agent._probe_critics = lambda: probes.append(agent.episodes)
    agent.load_models = lambda tag: pytest.fail("A failed evaluation must not load a policy")
    info = {"constraint": {
        "target_reached": True, "target_number_of_particles": 542,
        "immediate": {"evaluated": True, "optics_valid": True, "cost_is_sentinel": False,
                      "learning_cost": [20, 10, 10, 40]},
    }}
    agent.episodes = 100
    agent._after_evaluation([info])
    assert probes == []
    agent.episodes = 150
    agent._after_evaluation([info])
    assert probes == [150]
    assert agent.optimization_phase == "critic_warmup"
    agent.episodes = 190
    agent._after_evaluation([info])
    assert probes == [150]
    other_bunch = deepcopy(info)
    other_bunch["constraint"]["target_number_of_particles"] = 399
    agent.episodes = 195
    agent._after_evaluation([info, info, info, other_bunch])
    assert probes == [150]
    assert agent.optimization_phase == "critic_warmup"
    agent._probe_critics = lambda: True
    agent.episodes = 200
    agent._after_evaluation([info])
    assert agent.optimization_phase == "regional_actor"
    agent.episodes = 210
    agent._after_evaluation([info])
    agent.episodes = 220
    info["constraint"]["target_number_of_particles"] = 399
    agent._after_evaluation([info])
    assert agent.safe_evaluations == 0
    assert agent.optimization_phase == "regional_actor"
    info["constraint"]["target_number_of_particles"] = 542
    for episode in (230, 230, 240):
        agent.episodes = episode
        agent._after_evaluation([info])
    assert agent.safe_evaluations == 2
    assert agent.optimization_phase == "dual_updates"
    info["constraint"]["target_number_of_particles"] = 399
    agent.episodes = 250
    agent._after_evaluation([info])
    assert agent.optimization_phase == "dual_updates"


@pytest.mark.parametrize("reset_on_failure", [True, False])
@pytest.mark.parametrize("mode", ["transmission_critic", "optics_cost", "filter_only"])
def test_staged_dual_updates_require_safe_batch_and_leave_missing_costs_blank(reset_on_failure, mode):
    agent = object.__new__(StagedLagrangianAgent)
    agent.settings = {
        "minimum_transmission_particles": 400, "dual_batch_episodes": 2,
        "dual_reset_batch_on_failure": reset_on_failure, "failure_handling": mode,
    }
    agent.cost_dim = 4
    agent.cost_discount = 1.0
    agent.cost_budgets = torch.ones(4)
    agent.dual_learning_rate = 0.001
    agent.lambda_max = 0.25
    agent.lagrange_multipliers = torch.full((4,), 0.01)
    agent.pending_dual_costs = []
    sentinel = (10, 10, 10, 10) if mode == "optics_cost" else None
    agent.buffer = StagedReplay(10, 61, 4, failure_cost=sentinel)
    agent.episodes = agent.steps = 0
    agent.optimization_phase = "critic_warmup"
    agent._audit_log = lambda *args: None
    rows = []
    agent._dual_log_writer = SimpleNamespace(writerow=rows.append)
    agent._dual_log_file = io.StringIO()
    coefficient_rows = []
    agent._coefficient_log_writer = SimpleNamespace(writerow=coefficient_rows.append)
    agent._coefficient_log_file = io.StringIO()
    agent.env = SimpleNamespace(last_constraint_info={
        "episode_id": "ep", "step_index": 11, "constraint_active": True,
        "target_reached": True, "target_number_of_particles": 500,
        "immediate": {"evaluated": True, "optics_valid": True,
                      "cost_is_sentinel": False, "learning_cost": [5, 5, 5, 5]},
    })
    state, action = np.zeros(61), np.zeros(4)
    mask = np.ones(4)
    agent.remember(state, action, 0, state, True, mask, mask)
    assert agent.lagrange_multipliers.tolist() == pytest.approx([0.01] * 4)
    agent.optimization_phase = "dual_updates"
    agent.env.last_constraint_info["episode_id"] = "valid_before_failure"
    agent.remember(state, action, 0, state, True, mask, mask)
    immediate = agent.env.last_constraint_info["immediate"]
    immediate.update(optics_valid=False, cost_is_sentinel=True)
    agent.env.last_constraint_info["episode_id"] = "invalid"
    agent.remember(state, action, 0, state, True, mask, mask)
    failed_target = agent.buffer.buffer[-1].terminal_cost_return
    if sentinel is None:
        assert failed_target is None
    else:
        assert failed_target.tolist() == list(sentinel)
    assert rows[-1]["cost_alphax"] is None
    assert rows[-1]["lambda_after_alphax"] == rows[-1]["lambda_before_alphax"]
    assert coefficient_rows[-1]["episode_error_in_tolerances"] is None
    assert coefficient_rows[-1]["update_status"] == (
        "failed_rollout_batch_reset" if reset_on_failure else "failed_rollout_excluded"
    )
    assert len(agent.pending_dual_costs) == (0 if reset_on_failure else 1)
    immediate.update(optics_valid=True, cost_is_sentinel=False)
    for episode in (("valid_1", "valid_2") if reset_on_failure else ("valid_1",)):
        agent.env.last_constraint_info["episode_id"] = episode
        agent.remember(state, action, 0, state, True, mask, mask)
    assert agent.lagrange_multipliers.tolist() == pytest.approx([0.014] * 4)
    assert [row["constraint"] for row in coefficient_rows[-4:]] == ["alphax", "betax", "alphay", "betay"]
    assert coefficient_rows[-1]["update_status"] == "update_applied"
    assert coefficient_rows[-1]["dual_update_input"] == 5
    assert coefficient_rows[-1]["lambda_change"] == pytest.approx(0.004)


def test_full_release_blends_both_regions_then_uses_raw_actor():
    agent = object.__new__(StagedLagrangianAgent)
    agent.settings = {"action_radius": 0.01, "full_release": {"ramp_episodes": 100}}
    agent.release_started_episode = 200
    agent.locked_release_fraction = None
    agent.resolved_training_schedule = None
    agent.anchor = nn.Linear(2, 4)
    actor = nn.Linear(2, 4)
    with torch.no_grad():
        agent.anchor.weight.zero_()
        agent.anchor.bias.fill_(0.25)
        actor.weight.zero_()
        actor.bias.fill_(0.75)
    states = torch.tensor([[0., 0.], [0., 1.]])
    for episode, expected in ((200, [0.25, 0.26]), (250, [0.5, 0.505]), (300, [0.75, 0.75])):
        agent.episodes = episode
        output = agent._policy_action(states, actor)
        assert output[:, 0].tolist() == pytest.approx(expected)
    # At full release the frozen policy is bypassed entirely.
    agent.anchor = None
    assert torch.equal(agent._policy_action(states, actor), actor(states))
    assert agent.anchor is None


def test_best_actor_holdout_load_retains_the_selection_episode(tmp_path):
    agent = object.__new__(StagedLagrangianAgent)
    agent.models_dir = tmp_path
    agent.settings = {"full_release": {"ramp_episodes": 600}}
    agent.actor = nn.Linear(2, 4)
    agent.anchor = deepcopy(agent.actor)
    agent.locked_release_fraction = 0.25
    agent.episodes, agent.steps = 370, 4440
    agent.save_models(tag="best")

    agent.checkpoint_evaluation_only = True
    agent.episodes = agent.steps = 0
    agent.load_models(tag="best")

    assert (agent.episodes, agent.steps, agent._release_fraction()) == (370, 4440, 0.25)


def test_full_release_keeps_learner_running_when_evaluation_fails():
    agent = object.__new__(StagedLagrangianAgent)
    agent.settings = {
        "minimum_transmission_particles": 400,
        "full_release": {"ramp_episodes": 20, "safe_evaluations": 2},
    }
    agent.optimization_phase = "dual_updates"
    agent.last_gate_episode = None
    agent.last_probe_episode = None
    agent.release_started_episode = None
    agent.locked_release_fraction = None
    agent.resolved_training_schedule = None
    agent.release_safe_evaluations = 0
    agent.optics_updates = agent.transmission_updates = 1500
    agent.load_models = lambda tag: pytest.fail("A failed evaluation must not load a policy")
    agent._audit_log = lambda *args: None
    info = {"constraint": {
        "target_reached": True, "target_number_of_particles": 500,
        "immediate": {"evaluated": True, "optics_valid": True, "cost_is_sentinel": False,
                      "learning_cost": [10, 5, 3, 5]},
    }}
    for episode in (210, 210):
        agent.episodes = episode
        agent._after_evaluation([info])
    agent.episodes = 220
    info["constraint"]["target_number_of_particles"] = 399
    agent._after_evaluation([info])
    assert agent.release_safe_evaluations == 0
    assert agent.optimization_phase == "dual_updates"
    info["constraint"]["target_number_of_particles"] = 500
    for episode in (230, 240):
        agent.episodes = episode
        agent._after_evaluation([info])
    assert agent.optimization_phase == "full_release_ramp"
    assert agent._release_fraction() == 0
    info["constraint"]["target_number_of_particles"] = 399
    agent.episodes = 250
    agent._after_evaluation([info])
    assert agent.optimization_phase == "full_release_ramp"
    assert agent._release_fraction() == 0.5
    agent.episodes = 260
    agent._after_evaluation([info])
    assert agent.optimization_phase == "full_actor"
    assert agent._release_fraction() == 1

    agent.episodes = 270
    agent._after_evaluation([info])
    assert agent.optimization_phase == "full_actor"
    assert agent._release_fraction() == 1


def test_resume_legacy_paused_actor_continues_from_saved_fraction():
    agent = object.__new__(StagedLagrangianAgent)
    agent.settings = {"full_release": {"ramp_episodes": 600}}
    agent.resolved_training_schedule = None
    agent.optimization_phase = "paused"
    agent.episodes = 1000
    agent.release_started_episode = 220
    agent.locked_release_fraction = 130 / 600
    agent.actor_optimizer = SimpleNamespace(state={"old_moments": True})

    agent._resume_legacy_pause()

    assert agent.optimization_phase == "full_release_ramp"
    assert agent._release_fraction() == 130 / 600
    assert agent.actor_optimizer.state == {}
    agent.episodes += 1
    assert agent._release_fraction() == 131 / 600


def test_full_release_optics_replay_includes_upstream_observations(tmp_path):
    replay = FullReleaseReplay(10, 61, 4)
    obs = np.zeros(61, dtype=np.float32)
    action = np.zeros(4, dtype=np.float32)
    for episode_id in ("valid", "failed"):
        for step in (0, 7):
            replay.push(StagedTransition(
                obs, action, 0.0, action, obs, step == 7, False,
                action, action, step == 7, episode_id, step,
            ))
        cost = np.array([3, 4, 5, 6], np.float32) if episode_id == "valid" else None
        replay.label_episode(episode_id, cost is None, cost, discount=1.0)
    assert {row.step_index for row in replay.sample_cost(10)} == {0, 7}
    assert all(row.transmission_failure == 0 for row in replay.sample_cost(10))
    path = tmp_path / "full-release.pkl"
    replay.save(path)
    with pytest.raises(ValueError, match="incompatible replay schema"):
        StagedReplay(10, 61, 4).load(path)
