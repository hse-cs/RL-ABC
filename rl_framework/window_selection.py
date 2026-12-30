"""Estimate a terminal constraint window from paired simulator interventions."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WindowProbe:
    decision: int  # One-based index among controllable decisions preceding the endpoint.
    measured_change: float  # Objective at plus action minus objective at minus action.
    reward_prediction: float
    constrained_prediction: float


def select_constraint_window(controls_before_constraint, probes, tie_tolerance=1e-7):
    """Choose the shortest suffix maximizing local ranking agreement on calibration data.

    Pass the resolved layout's controls_before_constraint. Supply valid matched pairs
    from a predeclared, balanced calibration panel. Report invalid pairs separately.
    Identical measured scores have no preferred action; an undecided model earns no
    agreement on a measured difference. The function never alters a live policy.
    """
    horizon = controls_before_constraint
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Expected a positive controllable-decision count")
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("Expected a finite nonnegative numerical tolerance")
    seen = set()
    gains = [0] * horizon
    reward_correct = 0
    informative = 0
    for p in probes:
        if not 1 <= p.decision <= horizon:
            raise ValueError("Probe decision outside the matching horizon")
        if not all(map(math.isfinite, (p.measured_change, p.reward_prediction, p.constrained_prediction))):
            raise ValueError("Missing or non-finite pair score")
        seen.add(p.decision)
        if abs(p.measured_change) <= tie_tolerance:
            continue
        def agrees(prediction):
            return abs(prediction) > tie_tolerance and ((prediction > 0) == (p.measured_change > 0))
        reward_win = agrees(p.reward_prediction)
        reward_correct += reward_win
        gains[p.decision - 1] += int(agrees(p.constrained_prediction)) - int(reward_win)
        informative += 1
    if len(seen) != horizon or not informative:
        raise ValueError("Need a full decision panel and at least one measurable difference")
    scores = [reward_correct]
    for gain in reversed(gains):
        scores.append(scores[-1] + gain)
    winners = [width for width, n in enumerate(scores) if n == max(scores)]
    return dict(width=winners[0], tied_widths=winners, correct_by_width=scores,
                informative_pairs=informative, gain_by_decision=gains)
