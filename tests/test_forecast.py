import json

import numpy as np

from scripts.check_forecast import REPORTS, check_intervals, check_scores


def test_two_second_forecast_on_matched_starts():
    report = json.loads((REPORTS / "forecast_2s.json").read_bytes())
    assert report["horizon_s"] == 2
    assert report["human_pilots"] == report["fixed_opponents"] == 1
    assert report["future_controls"] is False
    assert report["config"]["family"] == "gru"
    assert report["config"]["base"] == "hand_hold"
    names, fights, errors, boot = check_scores()
    assert len(np.unique(fights)) == 31
    assert errors.shape == (9, 2102)
    assert boot["comparator"] == "learned_hold"
    assert boot["test_best"] == "hand_hold"
    medians = dict(zip(names, np.median(errors, axis=1)))
    assert round(medians["challenger"], 2) == 9.58
    assert round(medians["hand_hold"], 2) == 22.83


def test_paired_fight_intervals():
    names, fights, errors, boot = check_scores()
    assert boot["draws"] == 10_000
    check_intervals(names, fights, errors, boot)
    np.testing.assert_array_equal(np.round(boot["reselected"]["ci95"], 2), [-13.85, -10.74])
