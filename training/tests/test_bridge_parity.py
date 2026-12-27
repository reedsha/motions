"""Bridge Gate test suite: verifies compiled Rust `motions_py` returns the exact
same outputs as `crates/motions-core` on every shared golden JSON file in `fixtures/`.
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


BRIDGE_FIXTURES = sorted(FIXTURES_DIR.glob("bridge_*.json"))


def _assert_close(actual: float, expected: float, tol: float, ctx: str) -> None:
    assert abs(actual - expected) <= tol, f"{ctx}: actual={actual} expected={expected} (tol={tol})"


@pytest.mark.parametrize("fixture_path", BRIDGE_FIXTURES, ids=lambda p: p.stem)
def test_bridge_golden_fixture_parity(fixture_path: Path) -> None:
    fx = json.loads(fixture_path.read_text(encoding="utf-8"))
    actual = bridge.build_window(
        frames=fx["frames"],
        frame_width=fx["frame_width"],
        frame_height=fx["frame_height"],
        skeleton_id=fx["skeleton_id"],
        coordinate_space=fx["coordinate_space"],
        end_timestamp_ms=fx["end_timestamp_ms"],
        camera_roll_rad=fx.get("camera_roll_rad"),
        config=fx.get("config"),
    )
    exp = fx["expected"]

    assert actual["bridge_version"] == exp["bridge_version"]
    assert actual["skeleton_id"] == exp["skeleton_id"]
    assert actual["end_timestamp_ms"] == exp["end_timestamp_ms"]
    assert actual["window_config"] == exp["window_config"]
    assert actual["not_sure_reasons"] == exp["not_sure_reasons"]
    assert actual["torso_angle_valid"] == exp["torso_angle_valid"]
    _assert_close(actual["scale_px"], exp["scale_px"], 1e-4, "scale_px")
    _assert_close(actual["raw_scale_px"], exp["raw_scale_px"], 1e-4, "raw_scale_px")

    assert len(actual["coords"]) == len(exp["coords"])
    for t in range(len(exp["coords"])):
        assert actual["visibility"][t] == exp["visibility"][t]
        _assert_close(actual["torso_angle_rad"][t], exp["torso_angle_rad"][t], 1e-4, f"torso_angle[{t}]")
        for j in range(len(exp["coords"][t])):
            _assert_close(actual["coords"][t][j][0], exp["coords"][t][j][0], 1e-4, f"coords[{t}][{j}][0]")
            _assert_close(actual["coords"][t][j][1], exp["coords"][t][j][1], 1e-4, f"coords[{t}][{j}][1]")


def test_splits_golden_parity() -> None:
    fx = json.loads((FIXTURES_DIR / "splits_golden.json").read_text(encoding="utf-8"))
    for case in fx["cases"]:
        if case["expect_ok"]:
            summary = bridge.validate_person_splits(case["records"])
            assert summary["total_recordings"] == len(case["records"])
        else:
            with pytest.raises(ValueError) as exc_info:
                bridge.validate_person_splits(case["records"])
            msg = str(exc_info.value).lower()
            if case["expected_error_kind"] == "person_leakage":
                assert "leakage" in msg
            elif case["expected_error_kind"] == "empty_person_id":
                assert "empty person_id" in msg
