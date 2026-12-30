"""Explicit 59-to-61 actor/reward-critic warm-start helpers."""
from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path
from typing import Mapping

import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migrate_reward_critic_state(
    old_state: Mapping[str, torch.Tensor],
    new_critic: torch.nn.Module,
    target_critic: torch.nn.Module,
    *,
    old_observation_size: int = 59,
    equivalence_samples: int = 16,
) -> dict:
    """Copy a reward critic and zero only its two new state-input columns."""

    destination = deepcopy(new_critic.state_dict())
    source_fc1 = old_state.get("fc1.weight")
    if source_fc1 is None or source_fc1.ndim != 2:
        raise ValueError("historical reward critic is missing fc1.weight")
    if source_fc1.shape[1] != int(old_observation_size):
        raise ValueError(
            f"historical reward critic uses {source_fc1.shape[1]} inputs, "
            f"expected {old_observation_size}"
        )
    for name, target in destination.items():
        source = old_state.get(name)
        if source is None:
            raise ValueError(f"historical reward critic is missing {name!r}")
        source = source.to(device=target.device, dtype=target.dtype)
        if name == "fc1.weight":
            if target.shape[1] < source.shape[1] or target.shape[0] != source.shape[0]:
                raise ValueError("reward-critic first layers are incompatible")
            expanded = torch.zeros_like(target)
            expanded[:, :old_observation_size].copy_(source)
            destination[name] = expanded
        elif source.shape != target.shape:
            raise ValueError(
                f"reward-critic parameter {name} has shape {tuple(source.shape)}, "
                f"expected {tuple(target.shape)}"
            )
        else:
            destination[name] = source.clone()
    new_critic.load_state_dict(destination, strict=True)
    target_critic.load_state_dict(destination, strict=True)

    critic_class = type(new_critic)
    action_dim = int(destination["action_value.weight"].shape[1])
    old_critic = critic_class(old_observation_size, action_dim).to(
        next(new_critic.parameters()).device
    )
    old_critic.load_state_dict(old_state, strict=True)
    generator = torch.Generator(device="cpu").manual_seed(20261215)
    old_observation = torch.randn(
        equivalence_samples, old_observation_size, generator=generator
    ).to(next(new_critic.parameters()).device)
    action = torch.randn(equivalence_samples, action_dim, generator=generator).to(
        old_observation.device
    )
    expanded_observation = torch.cat(
        (
            old_observation,
            torch.randn(
                equivalence_samples,
                destination["fc1.weight"].shape[1] - old_observation_size,
                generator=generator,
            ).to(old_observation.device),
        ),
        dim=1,
    )
    old_training, new_training = old_critic.training, new_critic.training
    old_critic.eval(); new_critic.eval()
    with torch.no_grad():
        error = float(
            (old_critic(old_observation, action) - new_critic(expanded_observation, action))
            .abs().max().cpu()
        )
    old_critic.train(old_training); new_critic.train(new_training)
    if error > 1e-6:
        raise RuntimeError(f"reward-critic warm-start equivalence failed: {error:.3e}")
    return {
        "old_observation_size": int(old_observation_size),
        "new_observation_size": int(destination["fc1.weight"].shape[1]),
        "zero_initialized_columns": int(
            destination["fc1.weight"].shape[1] - old_observation_size
        ),
        "equivalence_samples": int(equivalence_samples),
        "max_abs_equivalence_error": error,
        "target_critic_synchronized": True,
    }


def transfer_reward_critic_checkpoint(
    checkpoint_path: str | Path,
    new_critic: torch.nn.Module,
    target_critic: torch.nn.Module,
    *,
    old_observation_size: int = 59,
) -> dict:
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"reward-critic checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("reward-critic transfer requires a full learner checkpoint")
    critic_key = "critic" if "critic" in checkpoint else "reward" if "reward" in checkpoint else None
    if critic_key is None:
        raise ValueError(
            "reward-critic transfer checkpoint contains neither 'critic' nor 'reward'"
        )
    report = migrate_reward_critic_state(
        checkpoint[critic_key],
        new_critic,
        target_critic,
        old_observation_size=old_observation_size,
    )
    report.update(
        source_checkpoint=str(path),
        source_checkpoint_sha256=_sha256(path),
        source_state_key=critic_key,
    )
    return report

