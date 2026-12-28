"""Mechanism checks used to reject misleading score improvements."""

import math


def mechanism_gate(crash_wins, wins, timeouts, games, exposure, exposure_limit=0.25):
    if not (0 <= crash_wins <= wins <= games and 0 <= timeouts <= games and games > 0):
        raise ValueError("Inconsistent event counts")
    if not math.isfinite(exposure) or not 0 <= exposure <= 1:
        raise ValueError("Exposure must be a fraction")
    checks = {
        "crash_win_share": crash_wins / wins if wins else 0.0,
        "timeout_share": timeouts / games,
        "outside_envelope_share": exposure,
    }
    return {
        **checks,
        "passed": checks["crash_win_share"] <= 0.5
        and checks["timeout_share"] <= 0.5
        and exposure <= exposure_limit,
    }


def crash_exploit_stop(update, current_share, previous_share):
    return update > 200 and current_share > 0.5 and previous_share > 0.5
