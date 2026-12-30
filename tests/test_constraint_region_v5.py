import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl_framework.Agents.DDPG import Actor, Critic
from rl_framework.Environment import ACCElegantEnvironment
from rl_framework.Utils import (
    add_constraint_watch_point,
    add_watch_points,
    process_lte_file_to_graph,
    set_elegant_bunch_seed,
)
from rl_framework.constraint_region import (
    ConstraintDiagnosticsLogger,
    cost_components,
    measured_immediate,
    parse_constraint_spec,
    resolve_constraint_layout,
    sentinel_immediate,
    survivor_particle_optics,
)
from lk6_v5.rl import (
    DDPGLagrangianAgent,
    LagrangianReplayBuffer,
    LagrangianTransition,
)
from lk6_endpoint import particle_optics
from lk6_v5.warm_start import migrate_reward_critic_state
from lk6_v5.diagnostics import generate_report
from rl_framework.actor_transfer import migrate_actor_state


ROOT = Path(__file__).resolve().parents[1]


def test_elegant_bunch_seed_only_updates_active_run_setup(tmp_path):
    tracking = tmp_path / "tracking.ele"
    tracking.write_text(
        "&run_setup\n! random_number_seed = 10,\n"
        "    random_number_seed = 42,\n    lattice = original.lte\n&end\n"
    )
    set_elegant_bunch_seed(tracking, 105001)
    assert tracking.read_text().splitlines() == [
        "&run_setup", "! random_number_seed = 10,", "    random_number_seed = 105001,",
        "    lattice = original.lte", "&end",
    ]


def test_reset_retries_when_the_current_bunch_has_no_particles():
    env = object.__new__(ACCElegantEnvironment)
    env.seed, env.initial_number_of_particles = 42, 1000
    env._sync_action_registry = lambda: None
    env._log_simulation_error = lambda context, message: pytest.fail(f"{context}: {message}")
    results = iter(((np.zeros(1), 0, None, True), (np.ones(1), 900, "first", False)))
    wrapper = SimpleNamespace(
        chroneological_variables=("K1",), max_itteration=1,
        run_elegant_simulation=lambda values: (None, True, None),
        get_results=lambda particles: next(results),
    )
    env._make_wrapper = lambda: wrapper
    observation, particles = env._run_reset_simulation()
    assert particles == 900
    assert observation.tolist() == [1]


def configured_spec():
    config = json.loads((ROOT / "configs/lk6_constraint_region.json").read_text())
    return parse_constraint_spec(config["optimization"])


def transition(step, active, terminal=False, cost=None):
    return LagrangianTransition(
        observation=np.zeros(61, np.float32),
        action=np.zeros(4, np.float32),
        reward=0.0,
        immediate_cost=np.zeros(4, np.float32) if cost is None else np.asarray(cost, np.float32),
        next_observation=np.zeros(61, np.float32),
        terminated=terminal,
        truncated=False,
        action_mask=np.ones(4, np.float32),
        next_action_mask=np.ones(4, np.float32),
        constraint_active=active,
        episode_id="episode",
        step_index=step,
    )


def test_missing_optimization_preserves_reward_only_contract():
    spec = parse_constraint_spec(None)
    assert not spec.enabled
    assert spec.mode == "reward_only"


def test_config_and_current_lattice_resolve_five_control_region():
    spec = configured_spec()
    graph = process_lte_file_to_graph(ROOT / "machine_full_nextcloud.lte", "machine")
    layout = resolve_constraint_layout(graph, spec)
    assert layout.total_controllable_decisions == 12
    assert layout.controls_before_constraint == 12
    assert [layout.is_active(step) for step in range(13)] == [
        False, False, False, False, False, False, False,
        True, True, True, True, True, False,
    ]
    assert layout.controls_to_constraint(0) == 12
    assert layout.controls_to_constraint(12) == 0


@pytest.mark.parametrize(("element", "occurrence", "boundary"), [
    ("Q", 1, 1), ("M", 1, 1), ("D", 1, 1),
    ("Q", 2, 2), ("M", 2, 2),
    ("Q3", 1, 3), ("END", 1, 3),
])
def test_after_location_includes_its_own_control(element, occurrence, boundary):
    graph = [
        {"name": "Q", "controllable_parameters": ["K1", "FSE"]},
        {"name": "M"}, {"name": "D"},
        {"name": "Q", "controllable": True}, {"name": "M"},
        {"name": "Q3", "controllable": True}, {"name": "END"},
    ]
    spec = replace(configured_spec(), target_element=element,
                   target_occurrence=occurrence, region_size=1)
    layout = resolve_constraint_layout(graph, spec)
    assert layout.controls_before_constraint == boundary
    assert layout.total_controllable_decisions == 3
    assert layout.is_active(boundary - 1)
    assert layout.controls_to_constraint(boundary) == 0
    assert not layout.is_active(boundary)


def test_constraint_watch_is_structurally_inserted_after_lk6(tmp_path):
    flattened = tmp_path / "flattened.lte"
    constrained = tmp_path / "constrained.lte"
    add_watch_points(
        ROOT / "machine_full_nextcloud.lte",
        flattened,
        str(tmp_path / "results"),
        beamline_name="machine",
    )
    add_constraint_watch_point(
        flattened, constrained, "machine", "LK6", 1,
        "constraint_WP_LK6_1", str(tmp_path / "results"),
    )
    # Reapplying the same request must not duplicate the WATCH.
    add_constraint_watch_point(
        constrained, constrained, "machine", "LK6", 1,
        "constraint_WP_LK6_1", str(tmp_path / "results"),
    )
    graph = process_lte_file_to_graph(constrained, "machine")
    lk6 = next(index for index, node in enumerate(graph) if node["name"] == "LK6")
    assert graph[lk6 + 1]["name"] == "constraint_WP_LK6_1"
    assert sum(node["name"] == "constraint_WP_LK6_1" for node in graph) == 1


def test_cost_meaning_and_invalid_sentinel_are_distinct():
    spec = configured_spec()
    optics = np.asarray(spec.targets) + np.asarray(spec.tolerances) * [0.5, 1.0, 2.0, 3.0]
    components = cost_components(optics, spec)
    assert components["learning_cost"] == pytest.approx([0.5, 1.0, 2.0, 3.0])
    assert components["violation"] == pytest.approx([0.0, 0.0, 1.0, 2.0])
    measured = measured_immediate(optics, spec)
    invalid = sentinel_immediate(spec, "missing_watch")
    assert measured["optics_valid"] and not measured["cost_is_sentinel"]
    assert invalid["learning_cost"] == [10.0] * 4
    assert not invalid["optics_valid"] and invalid["cost_is_sentinel"]


@pytest.mark.parametrize(("mode", "budget", "costs"), [
    ("normalized_absolute_error", 1.0, [0.5, 1.0, 2.0, 3.0]),
    ("legacy_log_hinge", 0.0, [0, 0, np.log(2), np.log(3)]),
    ("normalized_squared_error", 1.0, [0.25, 1.0, 4.0, 9.0]),
])
def test_cost_modes_share_physical_errors_and_acceptance_bands(mode, budget, costs):
    config = json.loads((ROOT / "configs/lk6_constraint_region.json").read_text())["optimization"]
    config["cost"].update(learning_signal=mode, budgets=None)
    spec = parse_constraint_spec(config)
    assert spec.budgets == (budget,) * 4
    measured = measured_immediate(np.asarray(spec.targets) + np.asarray(spec.tolerances) * [0.5, 1, 2, 3], spec)
    assert measured["learning_cost"] == pytest.approx(costs)
    assert measured["normalized_error"] == pytest.approx([0.5, 1, 2, 3])
    info = {"number_of_particles": 500, "constraint": {"immediate": measured}}
    assert DDPGLagrangianAgent._constraint_rank(info) == pytest.approx((1, -3, 500))


def test_replay_rejects_different_optics_learning_cost(tmp_path):
    path = tmp_path / "replay.pkl"
    LagrangianReplayBuffer(20, 61, 4).save(path)
    with pytest.raises(ValueError, match="Replay optics cost differs"):
        LagrangianReplayBuffer(20, 61, 4, learning_signal="normalized_squared_error").load(path)


def test_replay_labels_only_active_region_and_terminal_failure():
    replay = LagrangianReplayBuffer(20, 61, 4)
    for row in (
        transition(0, False),
        transition(7, True),
        transition(8, True),
        transition(9, False, terminal=True, cost=[2, 3, 4, 5]),
    ):
        replay.push(row)
    replay.assign_terminal_cost("episode", np.array([2, 3, 4, 5]), discount=1.0)
    assert replay.buffer[0].terminal_cost_return is None
    assert replay.buffer[1].terminal_cost_return.tolist() == [2, 3, 4, 5]
    assert replay.buffer[2].terminal_cost_return.tolist() == [2, 3, 4, 5]
    assert replay.buffer[3].terminal_cost_return.tolist() == [2, 3, 4, 5]
    assert len(replay.sample_cost(20)) == 3


def test_replay_schema_rejects_legacy_payload(tmp_path):
    path = tmp_path / "legacy.pkl"
    import pickle
    path.write_bytes(pickle.dumps({"transitions": []}))
    replay = LagrangianReplayBuffer(20, 61, 4)
    with pytest.raises(ValueError, match="incompatible replay schema"):
        replay.load(path)


def test_actor_and_reward_critic_zero_column_warm_start_are_equivalent():
    old_actor = Actor(59, 4)
    new_actor, target_actor = Actor(61, 4), Actor(61, 4)
    actor_report = migrate_actor_state(
        old_actor.state_dict(), new_actor, target_actor,
        old_observation_size=59, copy_action_indices=(0, 1, 2, 3),
    )
    assert actor_report["max_abs_equivalence_error"] <= 1e-6
    assert torch.count_nonzero(new_actor.fc1.weight[:, 59:]) == 0

    old_critic = Critic(59, 4)
    new_critic, target_critic = Critic(61, 4), Critic(61, 4)
    critic_report = migrate_reward_critic_state(
        old_critic.state_dict(), new_critic, target_critic,
        old_observation_size=59,
    )
    assert critic_report["max_abs_equivalence_error"] <= 1e-6
    assert torch.count_nonzero(new_critic.fc1.weight[:, 59:]) == 0


def test_diagnostics_write_transition_and_episode_records(tmp_path):
    logger = ConstraintDiagnosticsLogger(tmp_path, "run")
    immediate = measured_immediate(configured_spec().targets, configured_spec())
    immediate.update(normalized_error=[2.0] * 4, learning_cost=[4.0] * 4)
    constraint = {
        "episode_id": "ep", "step_index": 11,
        "controls_to_constraint": 1, "next_controls_to_constraint": 0,
        "constraint_region_size": 1,
        "constraint_active": True, "next_constraint_active": False,
        "target_reached": True,
        "preview": {
            "available": True, "optics_valid": True,
            "optics": list(configured_spec().targets),
            "normalized_error": [0.0] * 4, "reason": None,
        },
        "immediate": immediate,
    }
    info = {
        "constraint": constraint, "number_of_particles": 900,
        "initial_number_of_particles": 1000, "dict_vars": {"Q1L0K1": 1.0},
    }
    logger.log_transition(info, np.zeros(4), 1.0, True, False, "Q2L5")
    logger.finish_episode(info, {"test": True})
    logger.close()
    assert len((tmp_path / "constraint_transitions.csv").read_text().splitlines()) == 2
    assert len((tmp_path / "constraint_episodes.csv").read_text().splitlines()) == 2
    payload = json.loads((tmp_path / "constraint_episodes.jsonl").read_text())
    assert payload["summary"]["target_reached"] is True
    metrics = generate_report(tmp_path)
    assert metrics["valid_authoritative_costs"] == 1
    assert metrics["region_entry_max_cost_mae"] == 2.0
    assert (tmp_path / "constraint_diagnostics.png").is_file()


def test_invalid_configurations_fail_before_training():
    raw = json.loads((ROOT / "configs/lk6_constraint_region.json").read_text())["optimization"]
    bad = json.loads(json.dumps(raw))
    bad["preview"]["usage"] = "training_target"
    with pytest.raises(ValueError, match="logging_diagnostics_only"):
        parse_constraint_spec(bad)
    bad = json.loads(json.dumps(raw))
    bad["optics_constraints"]["tolerances"][0] = 0
    with pytest.raises(ValueError, match="positive"):
        parse_constraint_spec(bad)


def test_framework_particle_optics_matches_validated_endpoint_convention():
    rng = np.random.default_rng(42)
    particles = rng.normal(size=(500, 5))
    particles[:, 4] += 800.0
    expected = particle_optics(particles, corrected=True)
    actual = survivor_particle_optics(particles, corrected=True)
    assert actual[0] == pytest.approx(expected[0])
    assert actual[1] == pytest.approx(expected[1])
    assert actual[2] == pytest.approx(expected[2])
    assert actual[3] == pytest.approx(expected[3])


def test_dual_update_can_increase_and_decrease_multipliers():
    agent = object.__new__(DDPGLagrangianAgent)
    agent.cost_dim = 4
    agent.dual_learning_rate = 0.1
    agent.lambda_max = 30.0
    agent.cost_budgets = torch.ones(4)
    agent.lagrange_multipliers = torch.ones(4)
    agent.update_lagrange_multipliers([2.0, 0.0, 1.5, 0.5])
    assert agent.lagrange_multipliers.tolist() == pytest.approx(
        [1.1, 0.9, 1.05, 0.95]
    )


def test_campaign_configs_form_a_safe_cumulative_resume_pair():
    first = json.loads((ROOT / "tests/fixtures/lk6_cr_warmstart_seed42_500.json").read_text())
    continued = json.loads(
        (ROOT / "tests/fixtures/lk6_cr_warmstart_seed42_continue_to1000.json").read_text()
    )
    assert first["experiment"]["id"] == continued["experiment"]["id"]
    assert first["training"]["n_episodes"] == 500
    assert continued["training"]["n_episodes"] == 1000
    assert first["transfer"]["enabled"] is True
    assert first["training"]["load_model"] is False
    assert first["buffer"]["load_buffer_bool"] is False
    assert continued["transfer"]["enabled"] is False
    assert continued["training"]["load_model"] is True
    assert continued["buffer"]["load_buffer_bool"] is True
    for section in ("simulation", "environment", "optimization", "agent"):
        assert first[section] == continued[section]
    assert first["transfer"]["actor_checkpoint"] == "checkpoints/ddpg_actor_best.pth"
    assert first["transfer"]["reward_critic_checkpoint"] == "checkpoints/ddpg_checkpoint_last.pth"


def test_best_checkpoint_rank_prefers_constraints_before_particles():
    def info(costs, particles=500, valid=True):
        return {
            "number_of_particles": particles,
            "constraint": {"immediate": {
                "evaluated": True,
                "optics_valid": valid,
                "learning_cost": costs,
            }},
        }
    infeasible_high_survival = DDPGLagrangianAgent._constraint_rank(
        info([2, 2, 2, 2], particles=900)
    )
    feasible_lower_survival = DDPGLagrangianAgent._constraint_rank(
        info([0.9, 0.8, 0.7, 0.6], particles=400)
    )
    assert feasible_lower_survival > infeasible_high_survival


def test_evaluation_csv_uses_environment_terminal_reward(tmp_path):
    rewards = iter(((1.0, False), (0.25, True)))

    def step(action, convert):
        reward, done = next(rewards)
        info = {
            "reward": reward, "number_of_particles": 500,
            "constraint": {
                "episode_id": "eval", "target_reached": done,
                "immediate": {
                    "evaluated": done, "optics_valid": done, "cost_is_sentinel": False,
                    "learning_cost": [0.5] * 4,
                },
            },
        }
        return None, reward, done, False, info

    agent = object.__new__(DDPGLagrangianAgent)
    agent.env = SimpleNamespace(
        eval_mode=False, max_num_of_vars=2, reset=lambda: (None, {}), step=step,
        constraint_spec=configured_spec(),
    )
    agent.actor = torch.nn.Linear(1, 1)
    agent.choose_action = lambda *args, **kwargs: None
    agent.convert = True
    agent.evaluation_count = agent.episodes = agent.steps = 0
    agent.logs_dir = tmp_path
    agent.checkpoint_evaluation_only = True
    agent.lagrange_multipliers = torch.zeros(4)

    agent.evaluate()

    with next(tmp_path.glob("lagrangian_eval_*.csv")).open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["reward"]) == 0.25
    assert row["episode_id"] == "eval"
    assert "episode_return" not in row

