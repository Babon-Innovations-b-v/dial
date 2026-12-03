"""Unit tests for the validation pooling + low-signal marking.

These cover the pure metric/pooling logic (no data bundle needed): per-trial
metrics including the GT range, sample-weighted pooling, the low-signal flag
(GT range < 15 deg), and the daggered r rendering. The full `validate()` path
is exercised by the bundle-level reproduction in `docs/reproduce_paper.md`.

Run: `pytest tools/test_validation/test_validate.py`
"""
import numpy as np
import pytest

from dial.validation.validate import (
    LOW_SIGNAL_GT_RANGE_DEG, bootstrap_ci, per_trial_metrics, pool_dof,
    pool_metric, _r_str,
)


def test_bootstrap_ci_reproduces_paper_value():
    # The 9 held-out-subject matched-15 MAEs (paper §3.5). Subject-level
    # bootstrap is deterministic for a fixed seed; pins the published CI.
    per_subject = [5.68, 5.01, 4.82, 5.20, 4.63, 4.83, 4.22, 4.99, 5.33]
    lo, hi = bootstrap_ci(per_subject, n_boot=20000, seed=0)
    assert (lo, hi) == (4.71, 5.22)          # the value in §3.5
    assert lo <= 4.8 <= hi                    # contains OpenCap's 4.8°
    assert bootstrap_ci([1.0]) is None        # guard: <2 values


def _trial(pred, gt):
    m = per_trial_metrics(np.asarray(pred, float), np.asarray(gt, float), lag=0.0)
    assert m is not None
    m["trial_lag"] = 0.0
    m["frac_kept"] = 1.0
    return m


def test_per_trial_metrics_basic_and_gt_range():
    t = np.linspace(0, 4 * np.pi, 100)
    gt = 30.0 * np.sin(t)              # range ~60 deg
    pred = gt + 2.0                     # constant +2 deg bias
    m = per_trial_metrics(pred, gt, lag=0.0)
    assert abs(m["mae"] - 2.0) < 1e-6           # raw error = the bias
    assert m["cmae"] < 1e-6                       # per-trial bias removed -> ~0
    assert abs(m["bias"] - 2.0) < 1e-6
    assert m["r"] > 0.999                          # perfectly correlated
    assert abs((m["gt_max"] - m["gt_min"]) - 60.0) < 1.0


def test_pool_dof_flags_low_signal_below_threshold():
    t = np.linspace(0, 4 * np.pi, 100)
    # small-amplitude GT: range ~8 deg < 15 -> low_signal
    small = [_trial(4 * np.sin(t) + 1.0, 4 * np.sin(t)) for _ in range(3)]
    block = pool_dof(small)
    assert block["gt_range"] < LOW_SIGNAL_GT_RANGE_DEG
    assert block["low_signal"] is True
    assert block["n_trials"] == 3

    # large-amplitude GT: range ~60 deg -> not low_signal
    big = [_trial(30 * np.sin(t) + 1.0, 30 * np.sin(t)) for _ in range(3)]
    block_big = pool_dof(big)
    assert block_big["gt_range"] >= LOW_SIGNAL_GT_RANGE_DEG
    assert block_big["low_signal"] is False


def test_gt_range_is_within_trial_not_pooled_max_min():
    # Two trials, each ~8 deg of motion, but with large opposite baseline
    # offsets. Within-trial range stays ~8 (low_signal); a pooled max-min would
    # read ~30+ (cross-subject offset) and wrongly clear the flag.
    t = np.linspace(0, 4 * np.pi, 100)
    trials = [
        _trial(4 * np.sin(t) + 20.0, 4 * np.sin(t) + 20.0),   # baseline +20
        _trial(4 * np.sin(t) - 20.0, 4 * np.sin(t) - 20.0),   # baseline -20
    ]
    block = pool_dof(trials)
    assert block["gt_range"] < 10.0          # within-trial ~8, not the 48 span
    assert block["low_signal"] is True


def test_pool_metric_rmse_is_sum_of_squares_weighted():
    # two trials, equal n: pooled RMSE = sqrt(mean(rmse_i^2))
    trials = [{"rmse": 3.0, "n": 100}, {"rmse": 4.0, "n": 100}]
    pooled = pool_metric(trials, "rmse")
    assert abs(pooled - np.sqrt((9 + 16) / 2)) < 1e-9
    # MAE pools as the sample-weighted mean
    trials_mae = [{"mae": 2.0, "n": 100}, {"mae": 6.0, "n": 300}]
    assert abs(pool_metric(trials_mae, "mae") - (2 * 100 + 6 * 300) / 400) < 1e-9


def test_r_str_daggers_only_low_signal():
    assert "†" in _r_str({"r_mean": 0.30, "low_signal": True})
    assert "†" not in _r_str({"r_mean": 0.99, "low_signal": False})
    assert _r_str({"r_mean": None}).strip() == "n/a"


@pytest.mark.parametrize("sequence_id, activity", [
    ("walking1", "walking"), ("squats1", "squats"), ("sit_to_stand1", "sit_to_stand"),
    ("drop_jump2", "drop_jump"), ("squat_b07", "squat"), ("sit_stand_b07", "sit_stand"),
    ("jump_b12", "jump"), ("rigwalk_b01", "rigwalk"), ("twist_b41", "twist"),
])
def test_a_sequence_id_finds_its_activity_lab_or_synthetic(sequence_id, activity):
    from dial.validation.bundle import activity_for
    assert activity_for(sequence_id) == activity
