from __future__ import annotations

from pathlib import Path

import numpy as np

from rl_framework.Agents.DDPG import DDPGAgent


class _Space:
    def __init__(self, shape):
        self.shape = shape


class _OneStepEnvironment:
    observation_space = _Space((59,))
    action_space = _Space((4,))
    max_num_of_vars = 1
    eval_mode = False

    def reset(self):
        return np.zeros(59, dtype=np.float32), {}

    def step(self, action, convert):
        del action, convert
        return (
            np.ones(59, dtype=np.float32),
            1.0,
            True,
            False,
            {
                "returned_action": np.array([0.25, 0.0, 0.0, 0.0]),
                "returned_mask": np.array([1.0, 0.0, 0.0, 0.0]),
                "returned_mask_next": np.zeros(4),
                "number_of_particles": 10,
                "output_file": "final_WP",
            },
        )


def _agent(tmp_path: Path, *, load: bool) -> DDPGAgent:
    return DDPGAgent(
        env=_OneStepEnvironment(),
        batch_size=128,
        max_size=100,
        seed=2,
        exp="resume_test",
        load=load,
        experiment_id="resume_test",
        actor_protection={
            "enabled": True,
            "critic_only_updates": 1000,
            "reduced_lr_updates": 4000,
            "reduced_lr_scale": 0.1,
        },
        replay_buffer_path=tmp_path / "replay_buffer.pkl",
    )


def test_resume_restores_counters_buffer_and_continues_episode_numbers(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    agent = _agent(tmp_path, load=False)
    agent.train(n_episodes=3, max_steps=1, greedy=0.5)
    agent.critic_updates = 77
    agent.actor_updates = 23
    agent.actor_protection_phase = "critic_only_warmup"
    agent.best_eval_particles = 9
    agent.save_models(tag="best")
    agent.buffer.save(agent.replay_buffer_path)
    agent.save_models(tag="last")

    resumed = _agent(tmp_path, load=True)
    resumed.buffer.load(resumed.replay_buffer_path, expected_obs_dim=59)
    resumed.load_models(tag="last")

    assert resumed.episodes == 3
    assert resumed.critic_updates == 77
    assert resumed.actor_updates == 23
    assert resumed.actor_protection_phase == "critic_only_warmup"
    assert resumed.best_eval_particles == 9
    assert len(resumed.buffer) == 3
    assert resumed.last_greedy == 0.05

    resumed.train(
        n_episodes=5,
        max_steps=1,
        greedy=0.5,
        greedy_end=0.01,
    )
    assert resumed.episodes == 5
    assert np.isclose(resumed.last_greedy, 0.01)
    assert len(resumed.buffer) == 5
    assert (tmp_path / "models_resume_test" / "ddpg_actor_best.pth").is_file()
    assert (
        tmp_path / "models_resume_test" / "ddpg_checkpoint_last.pth"
    ).is_file()

