"""Thin Python wrapper around compiled Rust `motions_py` (PyO3) bridge bindings.

All bridge math, clock-time resampling, normalization, deterministic "not sure"
checks, and person-level split checks execute inside compiled Rust so training
and the live app run identical math (Rule #3).
"""

from __future__ import annotations

import json
from typing import Any

import motions_py


def bridge_version() -> str:
    return motions_py.bridge_version()


def skeleton_joint_names(skeleton_id: str) -> list[str]:
    return motions_py.skeleton_joint_names(skeleton_id)


def build_window(
    frames: list[dict[str, Any]],
    frame_width: int,
    frame_height: int,
    skeleton_id: str,
    coordinate_space: str,
    end_timestamp_ms: int,
    camera_roll_rad: float | None = 0.0,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "frames": frames,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "skeleton_id": skeleton_id,
        "coordinate_space": coordinate_space,
        "end_timestamp_ms": end_timestamp_ms,
        "camera_roll_rad": camera_roll_rad,
    }
    if config is not None:
        req["config"] = config
    return json.loads(motions_py.build_window_json(json.dumps(req)))


def validate_person_splits(records: list[dict[str, Any]]) -> dict[str, Any]:
    return json.loads(motions_py.validate_person_splits_json(json.dumps(records)))


def assign_person_splits(
    recordings: list[tuple[str, str, str]],
    train_ratio: float = 0.67,
    val_ratio: float = 0.16,
    seed: int = 42,
) -> list[dict[str, Any]]:
    return json.loads(
        motions_py.assign_person_splits_json(
            json.dumps(recordings), float(train_ratio), float(val_ratio), int(seed)
        )
    )


def evaluate_angle_baseline(
    exercise_id: str,
    windows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return json.loads(
        motions_py.evaluate_angle_baseline_json(exercise_id, json.dumps(windows))
    )


def find_reps(
    table: dict[str, Any],
    exercise_id: str,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return json.loads(
        motions_py.find_reps_json(
            json.dumps(table),
            exercise_id,
            json.dumps(config) if config is not None else "",
        )
    )


def pick_keyframes(
    segment: dict[str, Any],
    frames: list[dict[str, Any]],
    skeleton_id: str,
    config: dict[str, Any] | None = None,
    n: int = 9,
) -> list[dict[str, Any]]:
    return json.loads(
        motions_py.pick_keyframes_json(
            json.dumps(segment),
            json.dumps(frames),
            skeleton_id,
            json.dumps(config) if config is not None else "",
            int(n),
        )
    )


def compute_rep_metrics(
    segment: dict[str, Any],
    frames: list[dict[str, Any]],
    skeleton_id: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return json.loads(
        motions_py.compute_rep_metrics_json(
            json.dumps(segment),
            json.dumps(frames),
            skeleton_id,
            json.dumps(config) if config is not None else "",
        )
    )
