"""Safe actor-only migration from historical 57-D DDPG checkpoints.

The strengthened environment appends two lattice-context features to the
historical 57-value observation.  This module copies the compatible actor
parameters, zero-initializes the new input columns, and deliberately leaves the
critic, optimizers, replay buffer, counters, and evaluation history untouched.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import torch


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_actor_state(checkpoint: object) -> tuple[Mapping[str, torch.Tensor], dict]:
    """Return an actor state dict and non-tensor checkpoint metadata."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Actor checkpoint must contain a state-dict mapping")

    if "actor" in checkpoint:
        actor_state = checkpoint["actor"]
        metadata = {
            key: value
            for key, value in checkpoint.items()
            if key not in {
                "actor", "actor_target", "critic", "critic_target",
                "actor_optimizer", "critic_optimizer",
            }
            and isinstance(value, (str, int, float, bool, type(None)))
        }
        metadata["checkpoint_format"] = "full_ddpg_checkpoint"
    else:
        actor_state = checkpoint
        metadata = {"checkpoint_format": "actor_state_dict"}

    if not isinstance(actor_state, Mapping) or "fc1.weight" not in actor_state:
        raise ValueError("Checkpoint does not contain a compatible DDPG actor")
    if not all(torch.is_tensor(value) for value in actor_state.values()):
        raise ValueError("Actor state dict contains non-tensor values")
    return actor_state, metadata


def migrate_actor_state(
    old_actor_state: Mapping[str, torch.Tensor],
    new_actor: torch.nn.Module,
    target_actor: torch.nn.Module,
    *,
    old_observation_size: int = 57,
    copy_action_indices: Iterable[int] = (0,),
    equivalence_samples: int = 16,
) -> dict:
    """Migrate one historical actor into an initialized strengthened actor.

    All shape-compatible trunk and LayerNorm tensors are copied.  The first
    layer receives the historical columns followed by zero-valued new columns.
    Only explicitly selected output rows are copied; other output rows are
    zeroed.  The target actor is synchronized after migration.
    """
    old_observation_size = int(old_observation_size)
    action_indices = tuple(sorted({int(index) for index in copy_action_indices}))
    if old_observation_size <= 0:
        raise ValueError("old_observation_size must be positive")

    new_state = deepcopy(new_actor.state_dict())
    old_fc1 = old_actor_state.get("fc1.weight")
    if old_fc1 is None or old_fc1.ndim != 2:
        raise ValueError("Historical actor is missing a two-dimensional fc1.weight")
    if old_fc1.shape[1] != old_observation_size:
        raise ValueError(
            f"Historical actor uses {old_fc1.shape[1]} inputs, expected "
            f"{old_observation_size}"
        )
    if new_state["fc1.weight"].shape[1] < old_observation_size:
        raise ValueError("New actor has fewer inputs than the historical actor")

    n_actions = int(new_state["mu.weight"].shape[0])
    if any(index < 0 or index >= n_actions for index in action_indices):
        raise ValueError(
            f"copy_action_indices must be within [0, {n_actions - 1}]"
        )

    copied_parameter_values = 0
    for name, destination in new_state.items():
        source = old_actor_state.get(name)
        if source is None:
            raise ValueError(f"Historical actor is missing parameter {name!r}")
        source = source.to(device=destination.device, dtype=destination.dtype)

        if name == "fc1.weight":
            migrated = torch.zeros_like(destination)
            migrated[:, :old_observation_size].copy_(source)
            new_state[name] = migrated
            copied_parameter_values += source.numel()
        elif name in {"mu.weight", "mu.bias"}:
            if source.shape != destination.shape:
                raise ValueError(
                    f"Output parameter {name} has incompatible shape "
                    f"{tuple(source.shape)}; expected {tuple(destination.shape)}"
                )
            migrated = torch.zeros_like(destination)
            for index in action_indices:
                migrated[index].copy_(source[index])
                copied_parameter_values += source[index].numel()
            new_state[name] = migrated
        else:
            if source.shape != destination.shape:
                raise ValueError(
                    f"Parameter {name} has incompatible shape {tuple(source.shape)}; "
                    f"expected {tuple(destination.shape)}"
                )
            new_state[name] = source.clone()
            copied_parameter_values += source.numel()

    new_actor.load_state_dict(new_state, strict=True)
    target_actor.load_state_dict(new_actor.state_dict(), strict=True)

    actor_class = type(new_actor)
    old_actor = actor_class(old_observation_size, n_actions).to(
        next(new_actor.parameters()).device
    )
    old_actor.load_state_dict(old_actor_state, strict=True)
    old_training = new_actor.training
    old_actor.eval()
    new_actor.eval()
    generator = torch.Generator(device="cpu").manual_seed(20261101)
    old_inputs = torch.randn(
        equivalence_samples, old_observation_size, generator=generator
    ).to(next(new_actor.parameters()).device)
    new_columns = new_state["fc1.weight"].shape[1] - old_observation_size
    new_inputs = torch.cat(
        [
            old_inputs,
            torch.zeros(
                equivalence_samples,
                new_columns,
                device=old_inputs.device,
                dtype=old_inputs.dtype,
            ),
        ],
        dim=1,
    )
    with torch.no_grad():
        expected = old_actor(old_inputs)[:, action_indices]
        actual = new_actor(new_inputs)[:, action_indices]
        max_abs_error = float(torch.max(torch.abs(expected - actual)).cpu())
    new_actor.train(old_training)
    if max_abs_error > 1e-6:
        raise RuntimeError(
            "Migrated actor failed the zero-context equivalence check: "
            f"maximum absolute error {max_abs_error:.3e}"
        )

    total_new_values = sum(tensor.numel() for tensor in new_state.values())
    return {
        "old_observation_size": old_observation_size,
        "new_observation_size": int(new_state["fc1.weight"].shape[1]),
        "new_context_columns": new_columns,
        "copied_action_indices": list(action_indices),
        "copied_parameter_values": copied_parameter_values,
        "new_actor_parameter_values": total_new_values,
        "copied_fraction": copied_parameter_values / total_new_values,
        "equivalence_samples": int(equivalence_samples),
        "max_abs_equivalence_error": max_abs_error,
        "target_actor_synchronized": True,
        "critic_transferred": False,
        "optimizer_transferred": False,
        "replay_buffer_transferred": False,
    }


def transfer_actor_checkpoint(
    checkpoint_path: str | Path,
    new_actor: torch.nn.Module,
    target_actor: torch.nn.Module,
    *,
    old_observation_size: int = 57,
    copy_action_indices: Iterable[int] = (0,),
    report_path: str | Path | None = None,
    initial_actor_path: str | Path | None = None,
) -> dict:
    """Load, migrate, verify, and optionally record a historical actor."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Transfer checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    actor_state, source_metadata = extract_actor_state(checkpoint)
    report = migrate_actor_state(
        actor_state,
        new_actor,
        target_actor,
        old_observation_size=old_observation_size,
        copy_action_indices=copy_action_indices,
    )
    report.update(
        {
            "initialization": "transferred_historical_actor",
            "source_checkpoint": str(checkpoint_path),
            "source_checkpoint_sha256": _file_sha256(checkpoint_path),
            "source_metadata": source_metadata,
        }
    )

    if initial_actor_path is not None:
        initial_actor_path = Path(initial_actor_path)
        initial_actor_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(new_actor.state_dict(), initial_actor_path)
        report["initial_actor_path"] = str(initial_actor_path.resolve())

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def record_random_initialization(
    actor: torch.nn.Module,
    target_actor: torch.nn.Module,
    *,
    report_path: str | Path,
    initial_actor_path: str | Path,
) -> dict:
    """Record the controlled random baseline with the same report structure."""
    target_actor.load_state_dict(actor.state_dict(), strict=True)
    initial_actor_path = Path(initial_actor_path)
    initial_actor_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), initial_actor_path)
    report = {
        "initialization": "random_actor",
        "new_observation_size": int(actor.fc1.weight.shape[1]),
        "new_actor_parameter_values": sum(
            parameter.numel() for parameter in actor.parameters()
        ),
        "target_actor_synchronized": True,
        "critic_transferred": False,
        "optimizer_transferred": False,
        "replay_buffer_transferred": False,
        "initial_actor_path": str(initial_actor_path.resolve()),
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
