import pytest

from rl_framework.Agents.DDPG import ActorProtectionSchedule


def test_disabled_schedule_uses_normal_joint_training():
    schedule = ActorProtectionSchedule()

    assert not schedule.enabled
    assert schedule.decision(1, 1e-4) == (True, 1e-4, "joint_training")


def test_schedule_transitions_at_exact_boundaries():
    schedule = ActorProtectionSchedule(
        critic_only_updates=1000,
        reduced_lr_updates=4000,
        reduced_lr_scale=0.1,
    )

    assert schedule.decision(1, 1e-4) == (
        False, 0.0, "critic_only_warmup"
    )
    assert schedule.decision(1000, 1e-4) == (
        False, 0.0, "critic_only_warmup"
    )
    assert schedule.decision(1001, 1e-4) == (
        True, 1e-5, "reduced_actor_lr"
    )
    assert schedule.decision(5000, 1e-4) == (
        True, 1e-5, "reduced_actor_lr"
    )
    assert schedule.decision(5001, 1e-4) == (
        True, 1e-4, "joint_training"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"critic_only_updates": -1},
        {"reduced_lr_updates": -1},
        {"reduced_lr_scale": 0},
        {"reduced_lr_scale": 1.1},
    ],
)
def test_invalid_schedule_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ActorProtectionSchedule(**kwargs)
