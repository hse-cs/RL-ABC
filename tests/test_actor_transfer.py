"""Regression tests for historical actor migration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from rl_framework.Agents.DDPG import Actor
from rl_framework.actor_transfer import (
    extract_actor_state,
    migrate_actor_state,
    transfer_actor_checkpoint,
)


class ActorTransferTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.old_actor = Actor(57, 4)
        self.new_actor = Actor(59, 4)
        self.target_actor = Actor(59, 4)

    def test_k1_behavior_is_preserved_with_zero_context(self):
        report = migrate_actor_state(
            self.old_actor.state_dict(),
            self.new_actor,
            self.target_actor,
            old_observation_size=57,
            copy_action_indices=(0,),
        )
        old_input = torch.randn(9, 57)
        new_input = torch.cat([old_input, torch.zeros(9, 2)], dim=1)
        with torch.no_grad():
            old_k1 = self.old_actor(old_input)[:, 0]
            new_k1 = self.new_actor(new_input)[:, 0]
        self.assertTrue(torch.allclose(old_k1, new_k1, atol=1e-7, rtol=0))
        self.assertLessEqual(report["max_abs_equivalence_error"], 1e-6)

    def test_new_context_and_inactive_output_rows_are_zero(self):
        migrate_actor_state(
            self.old_actor.state_dict(),
            self.new_actor,
            self.target_actor,
            copy_action_indices=(0,),
        )
        self.assertTrue(torch.count_nonzero(self.new_actor.fc1.weight[:, 57:]) == 0)
        self.assertTrue(torch.count_nonzero(self.new_actor.mu.weight[1:]) == 0)
        self.assertTrue(torch.count_nonzero(self.new_actor.mu.bias[1:]) == 0)

    def test_target_actor_is_exactly_synchronized(self):
        migrate_actor_state(
            self.old_actor.state_dict(),
            self.new_actor,
            self.target_actor,
        )
        for online, target in zip(
            self.new_actor.parameters(), self.target_actor.parameters()
        ):
            self.assertTrue(torch.equal(online, target))

    def test_full_checkpoint_is_supported_and_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            checkpoint = tmp_path / "old.pth"
            report_path = tmp_path / "report.json"
            initial_path = tmp_path / "initial.pth"
            torch.save(
                {
                    "steps": 123,
                    "best_eval_particles": 700,
                    "actor": self.old_actor.state_dict(),
                },
                checkpoint,
            )
            report = transfer_actor_checkpoint(
                checkpoint,
                self.new_actor,
                self.target_actor,
                report_path=report_path,
                initial_actor_path=initial_path,
            )
            self.assertEqual(report["source_metadata"]["steps"], 123)
            self.assertEqual(
                report["source_metadata"]["checkpoint_format"],
                "full_ddpg_checkpoint",
            )
            self.assertTrue(report_path.is_file())
            self.assertTrue(initial_path.is_file())

    def test_wrong_historical_width_is_rejected(self):
        incompatible_actor = Actor(58, 4)
        with self.assertRaisesRegex(ValueError, "uses 58 inputs"):
            migrate_actor_state(
                incompatible_actor.state_dict(),
                self.new_actor,
                self.target_actor,
                old_observation_size=57,
            )

    def test_actor_only_state_dict_is_detected(self):
        actor_state, metadata = extract_actor_state(self.old_actor.state_dict())
        self.assertIn("fc1.weight", actor_state)
        self.assertEqual(metadata["checkpoint_format"], "actor_state_dict")


if __name__ == "__main__":
    unittest.main()
