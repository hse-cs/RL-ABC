"""Endpoint measurement and feasibility; no lattice Twiss is used here."""
from __future__ import annotations

import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "lk6_endpoint.json").read_text())


def particle_optics(particles, corrected=True, max_condition=1e10):
    """Rows are x,xp,y,yp,p. Population moments match SDDS conventions."""
    a = np.asarray(particles, dtype=float)
    if a.ndim != 2 or a.shape[1] != 5 or len(a) < 4:
        raise ValueError("insufficient_coordinates")
    if not np.isfinite(a).all():
        raise ValueError("nonfinite_coordinates")
    q = a[:, :4] - a[:, :4].mean(axis=0)
    p = a[:, 4]
    if abs(p.mean()) < 1e-15:
        raise ValueError("zero_mean_momentum")
    delta = (p - p.mean()) / p.mean()
    dispersion = np.zeros(4)
    variance = np.mean(delta ** 2)
    if corrected and variance > 1e-24:
        dispersion = np.mean(q * delta[:, None], axis=0) / variance
        q = q - delta[:, None] * dispersion
    values, conditions, emittances = [], [], []
    for indices in ((0, 1), (2, 3)):
        c = q[:, indices].T @ q[:, indices] / len(q)
        eigenvalues = np.linalg.eigvalsh(c)
        if eigenvalues[0] <= 0:
            raise ValueError("singular_covariance")
        condition = float(eigenvalues[-1] / eigenvalues[0])
        if condition > max_condition:
            raise ValueError("ill_conditioned_covariance")
        emit = float(np.sqrt(np.linalg.det(c)))
        if not np.isfinite(emit) or emit <= 0:
            raise ValueError("invalid_emittance")
        values.extend([-c[0, 1] / emit, c[0, 0] / emit])
        conditions.append(condition)
        emittances.append(emit)
    return np.array(values), conditions, emittances, dispersion.tolist()


def bootstrap(particles, spec=SPEC, replicates=256, seed=1729):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        sample = particles[rng.integers(0, len(particles), len(particles))]
        try:
            values.append(particle_optics(sample, spec["corrected"], spec["max_covariance_condition"])[0])
        except ValueError:
            pass
    if len(values) < 0.95 * replicates:
        raise ValueError("unstable_bootstrap")
    # Bonferroni-adjusted percentile intervals for four simultaneous constraints.
    tail = (1 - spec["confidence"]) / (2 * 4)
    intervals = np.quantile(values, [tail, 1 - tail], axis=0).T
    return intervals.tolist()


def invalid(reason, n0, n=0, reached=False, measured=False):
    # Legacy transmission_fraction remains a numeric learning fallback. The
    # explicit physical field is null when the endpoint count was not measured.
    return dict(reached_lk6=bool(reached), transmitted_particles=int(n),
                initial_particles=int(n0), transmission_fraction=float(n / n0),
                transmission_measured=bool(measured),
                physical_transmitted_particles=int(n) if measured else None,
                physical_transmission_fraction=float(n/n0) if measured else None,
                transmission_status='measured_at_endpoint' if measured else 'endpoint_unmeasured',
                optics_valid=False, optics=None, normalized_violations=None,
                covariance_condition=None, failure_reason=str(reason),
                provisional_feasible=False, confidence_feasible=False,
                max_violation=None)


def assess(values, spec=SPEC, intervals=None):
    values = np.asarray(values, float)
    target, tolerance = np.asarray(spec["target"]), np.asarray(spec["tolerance"])
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("invalid_optics_columns")
    residual = (values - target) / tolerance
    violation = np.maximum(0, np.abs(residual) - 1)
    confidence_feasible = False
    if intervals is not None:
        ci = np.asarray(intervals)
        confidence_feasible = bool(np.all(ci[:, 0] >= target-tolerance) and
                                   np.all(ci[:, 1] <= target+tolerance))
    return dict(optics=dict(zip(spec["keys"], values.tolist())),
                normalized_residuals=residual.tolist(),
                normalized_violations=violation.tolist(),
                max_violation=float(violation.max()),
                provisional_feasible=bool(np.all(violation == 0)),
                confidence_feasible=confidence_feasible,
                simultaneous_confidence_intervals=intervals)


def analyze(wrapper, n0, reached, spec=SPEC, replicates=0):
    if not reached:
        return invalid("did_not_reach_endpoint", n0)
    path = Path(wrapper.results_path) / (spec["watch"] + ".sdds")
    if not path.is_file():
        return invalid("missing_watch_file", n0, reached=True)
    n = 0
    measured = False
    try:
        result = subprocess.run([str(Path(wrapper.elegantPath) / "sdds2stream"), str(path),
                                 "-columns=x,xp,y,yp,p"], capture_output=True, text=True,
                                check=True, timeout=60)
        from io import StringIO
        particles = np.loadtxt(StringIO(result.stdout), ndmin=2)
        n = len(particles) if particles.size else 0
        if n > n0:
            raise ValueError("survivors_exceed_input")
        measured = True
        if n < spec["min_survivors"]:
            return invalid("insufficient_survivors", n0, n, True, measured=True)
        calculated, conditions, emittances, dispersion = particle_optics(
            particles, spec["corrected"], spec["max_covariance_condition"])
        table = wrapper.analyze_watch_particles(watch_point=spec["watch"],
                  output_file=str(path.parent / "endpoint_analysis.sdds"))
        if len(table) != 1:
            raise ValueError("ambiguous_sdds_pages")
        columns = (["alphacx", "betacx", "alphacy", "betacy"] if spec["corrected"]
                   else ["alphax", "betax", "alphay", "betay"])
        values = np.array([table.iloc[0][c] for c in columns], float)
        if not np.allclose(calculated, values, rtol=2e-5, atol=2e-7):
            raise ValueError(f"sdds_covariance_disagreement:{calculated.tolist()}:{values.tolist()}")
        intervals = bootstrap(particles, spec, replicates) if replicates else None
        out = invalid("", n0, n, True, measured=True)
        out.update(assess(values, spec, intervals))
        out.update(optics_valid=True, failure_reason=None, covariance_condition=conditions,
                   emittances=emittances, dispersion=dispersion, sdds_columns=columns,
                   particle_fingerprint=hashlib.sha256(particles.tobytes()).hexdigest(),
                   endpoint_file=str(path), tolerance_status=spec["tolerance_status"])
        return out
    except (ValueError, KeyError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        return invalid(str(exc), n0, n, True, measured=measured)


def ranking(record, floor=0):
    """Valid, above-floor, feasible results; then T or worst violation."""
    t = record["transmission_fraction"]
    if not record["optics_valid"]:
        return (0, t, -1e10)
    if t < floor:
        return (1, t, -record["max_violation"])
    if record["provisional_feasible"]:
        return (3, t, -record["max_violation"])
    return (2, -record["max_violation"], t)


def costs(record, floor):
    """Four nonnegative optical violations, transmission shortfall, invalidity."""
    v = (np.asarray(record["normalized_violations"]) if record["optics_valid"]
         else np.zeros(4))
    # Log compression controls huge early residuals while preserving zero set.
    return np.r_[np.log1p(v), max(0, floor-record["transmission_fraction"])*10,
                 0 if record["optics_valid"] else 10].astype(np.float32)
