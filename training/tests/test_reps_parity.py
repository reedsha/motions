"""Golden parity test for the offline rep finder, keyframe picker, and rep metrics.

Verifies that the compiled Rust `motions_py` PyO3 bindings produce the exact same
rep segments, keyframes, and metrics as `fixtures/reps_golden.json` (Rule #2:
one bridge everywhere).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
FIXTURES_DIR = REPO_ROOT / "fixtures"
sys.path.insert(0, str(TRAINING_DIR))

import bridge  # noqa: E402


FX = json.loads((FIXTURES_DIR / "reps_golden.json").read_text(encoding="utf-8"))
TABLE = FX["table"]
SKELETON_ID = TABLE["header"]["skeleton_id"]
FRAMES = TABLE["frames"]
EXERCISE = FX["exercise"]
CONFIG = FX["config"]


def _assert_close(actual: float, expected: float, tol: float = 1e-3, ctx: str = "") -> None:
    assert actual is not None and expected is not None, f"{ctx}: None value"
    assert abs(actual - expected) <= tol, f"{ctx}: actual={actual} expected={expected} (tol={tol})"


def _assert_opt_close(actual, expected, ctx: str) -> None:
    if expected is None:
        assert actual is None, f"{ctx}: expected None, got {actual}"
    else:
        assert actual is not None, f"{ctx}: expected {expected}, got None"
        _assert_close(actual, expected, 1e-3, ctx)


def _assert_metrics_close(actual: dict, expected: dict) -> None:
    assert actual["duration_ms"] == expected["duration_ms"]
    assert actual["descent_ms"] == expected["descent_ms"]
    assert actual["ascent_ms"] == expected["ascent_ms"]
    assert set(actual["per_angle"].keys()) == set(expected["per_angle"].keys())
    for k, exp_rng in expected["per_angle"].items():
        act_rng = actual["per_angle"][k]
        for f in ("min", "max", "range"):
            _assert_close(act_rng[f], exp_rng[f], 1e-3, f"per_angle.{k}.{f}")
    for limb in ("knee_deg", "hip_deg", "shoulder_deg", "elbow_deg"):
        _assert_opt_close(
            actual["left_right_diff_deg"][limb],
            expected["left_right_diff_deg"][limb],
            f"left_right_diff_deg.{limb}",
        )
    assert (
        actual["smoothness"]["direction_reversals"]
        == expected["smoothness"]["direction_reversals"]
    )
    _assert_close(
        actual["smoothness"]["normalized_mean_abs_jerk"],
        expected["smoothness"]["normalized_mean_abs_jerk"],
        1e-3,
        "normalized_mean_abs_jerk",
    )
    _assert_close(
        actual["low_confidence_fraction"],
        expected["low_confidence_fraction"],
        1e-3,
        "low_confidence_fraction",
    )


def test_find_reps_matches_golden() -> None:
    reps = bridge.find_reps(TABLE, EXERCISE, CONFIG)
    exp = FX["expected_reps"]
    assert len(reps) == len(exp) == 3
    for i, (r, e) in enumerate(zip(reps, exp)):
        assert r["index"] == e["index"] == i
        for field in ("start_ms", "peak_ms", "end_ms", "start_frame", "peak_frame", "end_frame"):
            assert r[field] == e[field], f"rep {i} {field}: {r[field]} != {e[field]}"
        assert r["primary_signal"] == e["primary_signal"]
        _assert_close(r["primary_min_deg"], e["primary_min_deg"], 1e-3, f"rep[{i}] min")
        _assert_close(r["primary_max_deg"], e["primary_max_deg"], 1e-3, f"rep[{i}] max")


@pytest.mark.parametrize("case", FX["keyframe_cases"], ids=lambda c: f"n={c['n']}")
def test_pick_keyframes_matches_golden(case: dict) -> None:
    reps = bridge.find_reps(TABLE, EXERCISE, CONFIG)
    n = case["n"]
    assert len(case["expected"]) == len(reps)
    for i, seg in enumerate(reps):
        kfs = bridge.pick_keyframes(seg, FRAMES, SKELETON_ID, CONFIG, n=n)
        assert kfs == case["expected"][i]
        assert len(kfs) == n


def test_compute_rep_metrics_matches_golden() -> None:
    reps = bridge.find_reps(TABLE, EXERCISE, None)
    expected_metrics = FX["expected_metrics"]
    assert len(reps) == len(expected_metrics)
    for i, seg in enumerate(reps):
        m = bridge.compute_rep_metrics(seg, FRAMES, SKELETON_ID, CONFIG)
        _assert_metrics_close(m, expected_metrics[i])
