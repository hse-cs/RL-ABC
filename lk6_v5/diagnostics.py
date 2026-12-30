"""Generate the version-1 constraint acceptance diagnostics from durable logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _episode_records(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def generate_report(directory: str | Path) -> dict:
    """Create plots/metrics without changing any learner or checkpoint state."""

    directory = Path(directory).resolve()
    transition_path = directory / "constraint_transitions.csv"
    if not transition_path.is_file():
        raise FileNotFoundError(f"missing transition diagnostics: {transition_path}")
    frame = pd.read_csv(transition_path)
    records = _episode_records(directory / "constraint_episodes.jsonl")
    error_columns = [
        f"preview_normalized_error_{key}"
        for key in ("alphax", "betax", "alphay", "betay")
    ]
    for column in ["controls_to_constraint", *error_columns]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["preview_max_error"] = frame[error_columns].max(axis=1)

    entry_predictions, authoritative = [], []
    for record in records:
        transitions = record.get("transitions", [])
        entry = next(
            (
                row for row in transitions
                if row.get("controls_to_constraint")
                == row.get("constraint_region_size")
                and row.get("preview", {}).get("optics_valid")
            ),
            None,
        )
        final = next(
            (
                row for row in reversed(transitions)
                if row.get("immediate", {}).get("evaluated")
            ),
            None,
        )
        if entry is None or final is None or not final["immediate"].get("optics_valid"):
            continue
        entry_error = entry["preview"].get("normalized_error")
        immediate = final["immediate"]
        # Older diagnostics recorded raw normalized error as the learning cost.
        final_error = immediate.get("normalized_error", immediate.get("learning_cost"))
        if entry_error is not None and final_error is not None:
            entry_predictions.append(float(max(entry_error)))
            authoritative.append(float(max(final_error)))

    evaluated = frame[frame["cost_evaluated"].astype(str).str.lower() == "true"]
    valid_count = int((evaluated["optics_valid"].astype(str).str.lower() == "true").sum())
    sentinel_count = int((evaluated["cost_is_sentinel"].astype(str).str.lower() == "true").sum())
    correlation = None
    mae = None
    if len(entry_predictions) >= 1:
        mae = float(np.mean(np.abs(np.asarray(entry_predictions) - np.asarray(authoritative))))
    if len(entry_predictions) >= 2 and np.std(entry_predictions) > 0 and np.std(authoritative) > 0:
        correlation = float(np.corrcoef(entry_predictions, authoritative)[0, 1])

    metrics = {
        "episodes": len(records),
        "transitions": int(len(frame)),
        "evaluated_costs": int(len(evaluated)),
        "valid_authoritative_costs": valid_count,
        "sentinel_costs": sentinel_count,
        "region_entry_pairs": len(entry_predictions),
        "region_entry_max_cost_mae": mae,
        "region_entry_max_cost_correlation": correlation,
        "warning": (
            "Preview diagnostics are observational only and were not used by "
            "the actor, reward, replay cost targets, critics, multipliers, or selection."
        ),
    }
    (directory / "constraint_diagnostic_summary.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    preview = frame.dropna(subset=["controls_to_constraint", "preview_max_error"])
    axes[0, 0].scatter(
        preview["controls_to_constraint"], preview["preview_max_error"],
        s=10, alpha=0.4,
    )
    axes[0, 0].set(
        xlabel="Controllable decisions to constraint",
        ylabel="Preview maximum normalized error",
        title="Preview stability by region",
    )
    axes[0, 0].invert_xaxis()

    axes[0, 1].scatter(entry_predictions, authoritative, s=22, alpha=0.7)
    if entry_predictions:
        low = min(entry_predictions + authoritative)
        high = max(entry_predictions + authoritative)
        axes[0, 1].plot([low, high], [low, high], "k--", lw=1)
    axes[0, 1].set(
        xlabel="Region-entry preview max error in tolerances",
        ylabel="Endpoint max error in tolerances",
        title="Region-entry preview versus endpoint measurement",
    )

    axes[1, 0].bar(
        ["valid", "sentinel"], [valid_count, sentinel_count],
        color=["tab:green", "tab:red"],
    )
    axes[1, 0].set(ylabel="Episodes", title="Authoritative measurement validity")

    multiplier_rows = []
    dual_path = directory / "lagrange_dual_updates.csv"
    if dual_path.is_file():
        dual = pd.read_csv(dual_path)
        columns = [
            f"lambda_after_{key}"
            for key in ("alphax", "betax", "alphay", "betay")
        ]
        if all(column in dual for column in columns):
            multiplier_rows = dual[columns].apply(
                pd.to_numeric, errors="coerce"
            ).dropna().values.tolist()
    if not multiplier_rows:
        for record in records:
            transitions = record.get("transitions", [])
            if transitions:
                value = transitions[-1].get("behavior_lagrange_multipliers")
                if isinstance(value, list) and len(value) == 4:
                    multiplier_rows.append(value)
    if multiplier_rows:
        values = np.asarray(multiplier_rows, dtype=float)
        for index, key in enumerate(("alphax", "betax", "alphay", "betay")):
            axes[1, 1].plot(values[:, index], label=key)
        axes[1, 1].legend(fontsize=8)
    axes[1, 1].set(
        xlabel="Logged episode",
        ylabel="Behavior multiplier",
        title="Lagrange multiplier trace",
    )
    figure.suptitle("Constraint-region diagnostics (previews are logging-only)")
    figure.tight_layout()
    figure.savefig(directory / "constraint_diagnostics.png", dpi=160)
    plt.close(figure)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    args = parser.parse_args()
    print(json.dumps(generate_report(args.directory), indent=2))


if __name__ == "__main__":
    main()

