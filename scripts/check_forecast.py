"""Recompute the two-second scores and paired intervals from saved errors."""

import json
from pathlib import Path

import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def check_scores():
    report = json.loads((REPORTS / "forecast_2s.json").read_bytes())
    boot = report["bootstrap"]
    names = [boot["challenger"], *sorted(boot["fixed"])]
    with np.load(REPORTS / "forecast_errors.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"fight", *names}:
            raise ValueError("Unexpected columns in the forecast archive")
        fights = archive["fight"]
        errors = np.stack([archive[name] for name in names])
    np.testing.assert_equal(errors.shape, (len(names), boot["n"]))
    np.testing.assert_equal(fights.shape, (boot["n"],))
    np.testing.assert_array_equal(np.unique(fights), np.arange(boot["fights"]))
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Expected finite distances in metres")
    for name, row in zip(names, errors):
        stored = report["metrics"][name]
        np.testing.assert_equal(stored["n"], len(row))
        np.testing.assert_allclose(
            [np.median(row), np.mean(row), np.quantile(row, 0.9)],
            [stored["median"], stored["mean"], stored["p90"]],
            rtol=0,
            atol=1e-10,
        )
    best = names[1 + np.argmin(np.median(errors[1:], axis=1))]
    np.testing.assert_equal(best, boot["test_best"])
    return names, fights, errors, boot


def check_intervals(names, fights, errors, boot):
    groups = [np.flatnonzero(fights == i) for i in range(boot["fights"])]
    rng = np.random.default_rng(boot["seed"])
    draws = np.empty((boot["draws"], len(names)))
    for draw in draws:
        # All methods see the same fights, including any repeated draws.
        sample = rng.choice(len(groups), size=len(groups), replace=True)
        indices = np.concatenate([groups[i] for i in sample])
        draw[:] = np.median(np.take(errors, indices, axis=1), axis=1)

    def check(point, samples, stored):
        np.testing.assert_allclose(
            [point, *np.quantile(samples, [0.025, 0.975])],
            [stored["estimate"], *stored["ci95"]],
            rtol=0,
            atol=1e-10,
        )

    observed = np.median(errors, axis=1)
    for i, name in enumerate(names):
        check(observed[i], draws[:, i], boot["medians"][name])
        if i:
            check(observed[0] - observed[i], draws[:, 0] - draws[:, i], boot["fixed"][name])
    np.testing.assert_equal(boot["primary"], boot["fixed"][boot["comparator"]])
    check(
        observed[0] - observed[1:].min(),
        draws[:, 0] - draws[:, 1:].min(axis=1),
        boot["reselected"],
    )


if __name__ == "__main__":
    names, fights, errors, boot = check_scores()
    print(f"Two-second forecasts from {len(fights):,} starts in {boot['fights']} fights")
    for name, value in sorted(zip(names, np.median(errors, axis=1)), key=lambda pair: pair[1]):
        print(f"{name:22} {value:6.2f} m")
    check_intervals(names, fights, errors, boot)
    print(f"Paired intervals match across {boot['draws']:,} whole-fight draws.")
