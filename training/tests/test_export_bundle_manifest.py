"""Slice 1A tests: dynamic `manifest.exercises` in export_bundle.py.

Verifies `manifest.exercises` is built from sorted `references.json`
exercise keys (starter 3 are never spuriously added), enriched via
`--profiles-dir` when a profile file exists, and falls back cleanly
(humanized name, `any` camera view, no `phase_labels`) otherwise.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import subprocess
import sys

import onnx
from onnx import TensorProto, helper
import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_DIR))

import export_bundle  # noqa: E402
from models import MovementEncoder  # noqa: E402

FRONT_LUNGE_PHASE_LABELS = {
    "rest": "Setup",
    "initiating": "Stepping forward",
    "peak": "Front lunge",
    "returning": "Return",
}
PLANK_HOLD_PHASE_LABELS = {
    "rest": "Setup",
    "initiating": "Entering hold",
    "peak": "Holding",
    "returning": "Releasing",
}


def _setup_export_inputs(tmp_path: Path, exercise_ids: list[str]) -> tuple[Path, Path, Path]:
    """Creates artifacts (encoder ckpt + references.json), bundle dir, and a stub pose model."""
    artifacts = tmp_path / "artifacts"
    bundle_dir = tmp_path / "bundle"
    artifacts.mkdir()
    bundle_dir.mkdir()

    encoder = MovementEncoder()
    torch.save(encoder.state_dict(), artifacts / "best_encoder.pt")

    references = {
        "embedding_dim": 64,
        "exercises": {
            ex_id: {"centroid": [0.0] * 64, "phase_centroids": {}}
            for ex_id in exercise_ids
        },
    }
    (artifacts / "references.json").write_text(json.dumps(references), encoding="utf-8")

    pose_input = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    pose_output = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3, 64, 64])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["features"])],
        "tiny_pose_stub",
        [pose_input],
        [pose_output],
    )
    pose_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    pose_model.ir_version = 8
    onnx.checker.check_model(pose_model)
    pose_path = tmp_path / "pose.onnx"
    onnx.save(pose_model, str(pose_path))
    return artifacts, bundle_dir, pose_path


def _run_export(artifacts: Path, bundle_dir: Path, pose_path: Path, extra_args: list[str]) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "export_bundle.py"),
            "--artifacts-dir",
            str(artifacts),
            "--bundle-dir",
            str(bundle_dir),
            "--pose-model",
            str(pose_path),
            "--pose-input-size",
            "1,3,64,64",
            *extra_args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"export failed: {proc.stderr}\n{proc.stdout}"
    return json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))


def _write_profile(profiles_dir: Path, exercise_id: str, profile: dict) -> None:
    profiles_dir.mkdir(parents=True, exist_ok=True)
    (profiles_dir / f"{exercise_id}.json").write_text(json.dumps(profile), encoding="utf-8")


def _by_id(manifest: dict) -> dict[str, dict]:
    return {entry["id"]: entry for entry in manifest["exercises"]}


def test_export_bundle_dynamic_manifest_custom_only_with_profiles_dir(tmp_path: Path) -> None:
    # Custom-only references: starter 3 must NOT be spuriously added.
    artifacts, bundle_dir, pose_path = _setup_export_inputs(
        tmp_path, ["plank_hold", "front_lunge"]
    )
    profiles_dir = tmp_path / "profiles"
    _write_profile(
        profiles_dir,
        "front_lunge",
        {
            "title": "Front Lunge Deluxe",
            "camera_views": ["front", "side"],
            "phase_labels": FRONT_LUNGE_PHASE_LABELS,
        },
    )
    _write_profile(
        profiles_dir,
        "plank_hold",
        {
            "title": "Plank Hold",
            "camera_views": ["side"],
            "phase_labels": PLANK_HOLD_PHASE_LABELS,
        },
    )
    rubrics_dir = tmp_path / "rubrics"
    rubrics_dir.mkdir()

    manifest = _run_export(
        artifacts,
        bundle_dir,
        pose_path,
        ["--profiles-dir", str(profiles_dir), "--rubrics-dir", str(rubrics_dir)],
    )

    # Sorted by exercise id; no starter exercises invented.
    assert [entry["id"] for entry in manifest["exercises"]] == ["front_lunge", "plank_hold"]
    by_id = _by_id(manifest)
    for starter_id in ("squat", "glute_bridge", "bird_dog"):
        assert starter_id not in by_id

    front = by_id["front_lunge"]
    assert front["name"] == "Front Lunge Deluxe"
    assert front["expected_camera_view"] == "front|side"
    assert front["reference_path"] == "references.json"
    assert front["fault_head_path"] is None
    assert front["phase_labels"] == FRONT_LUNGE_PHASE_LABELS

    plank = by_id["plank_hold"]
    assert plank["name"] == "Plank Hold"
    assert plank["expected_camera_view"] == "side"
    assert plank["reference_path"] == "references.json"
    assert plank["fault_head_path"] is None
    assert plank["phase_labels"] == PLANK_HOLD_PHASE_LABELS


def test_export_bundle_omits_phase_labels_for_starter_exercises(tmp_path: Path) -> None:
    artifacts, bundle_dir, pose_path = _setup_export_inputs(
        tmp_path, ["squat", "front_lunge"]
    )
    profiles_dir = tmp_path / "profiles"
    _write_profile(
        profiles_dir,
        "squat",
        {
            "title": "My Squat",
            "camera_views": ["side", "front"],
            # Present in profile but must be omitted for starter 3 so existing
            # MovementPhase::label strings remain authoritative.
            "phase_labels": {"rest": "X", "initiating": "Y", "peak": "Z", "returning": "W"},
        },
    )
    _write_profile(
        profiles_dir,
        "front_lunge",
        {"camera_views": [], "phase_labels": FRONT_LUNGE_PHASE_LABELS},
    )

    manifest = _run_export(
        artifacts, bundle_dir, pose_path, ["--profiles-dir", str(profiles_dir)]
    )

    by_id = _by_id(manifest)
    assert [entry["id"] for entry in manifest["exercises"]] == ["front_lunge", "squat"]

    squat = by_id["squat"]
    assert squat["name"] == "My Squat"
    assert squat["expected_camera_view"] == "side|front"
    assert "phase_labels" not in squat

    front = by_id["front_lunge"]
    # No title in profile -> humanized id; empty camera_views -> "any".
    assert front["name"] == "Front Lunge"
    assert front["expected_camera_view"] == "any"
    assert front["phase_labels"] == FRONT_LUNGE_PHASE_LABELS


def test_export_bundle_dynamic_manifest_without_profiles_dir(tmp_path: Path) -> None:
    artifacts, bundle_dir, pose_path = _setup_export_inputs(
        tmp_path, ["plank_hold", "squat", "front_lunge"]
    )

    manifest = _run_export(artifacts, bundle_dir, pose_path, [])

    assert [entry["id"] for entry in manifest["exercises"]] == [
        "front_lunge",
        "plank_hold",
        "squat",
    ]
    by_id = _by_id(manifest)
    assert by_id["front_lunge"]["name"] == "Front Lunge"
    assert by_id["plank_hold"]["name"] == "Plank Hold"
    assert by_id["squat"]["name"] == "Squat"
    for entry in manifest["exercises"]:
        assert entry["expected_camera_view"] == "any"
        assert entry["reference_path"] == "references.json"
        assert entry["fault_head_path"] is None
        assert "phase_labels" not in entry


def test_build_manifest_exercises_missing_profile_file_falls_back(tmp_path: Path) -> None:
    from export_bundle import build_manifest_exercises

    profiles_dir = tmp_path / "profiles"
    _write_profile(
        profiles_dir,
        "front_lunge",
        {
            "title": "Front Lunge Deluxe",
            "camera_views": ["front"],
            "phase_labels": FRONT_LUNGE_PHASE_LABELS,
        },
    )

    exercises = build_manifest_exercises(
        ["plank_hold", "front_lunge"], profiles_dir=profiles_dir
    )

    assert [entry["id"] for entry in exercises] == ["front_lunge", "plank_hold"]
    front, plank = exercises
    assert front["name"] == "Front Lunge Deluxe"
    assert front["expected_camera_view"] == "front"
    assert front["phase_labels"] == FRONT_LUNGE_PHASE_LABELS
    # plank_hold.json missing -> clean humanized fallback, no phase_labels.
    assert plank == {
        "id": "plank_hold",
        "name": "Plank Hold",
        "expected_camera_view": "any",
        "reference_path": "references.json",
        "fault_head_path": None,
    }


def test_train_and_eval_parser_accepts_profiles_dir(tmp_path: Path) -> None:
    from train_and_eval import build_parser

    parser = build_parser()

    defaults = parser.parse_args([])
    assert defaults.profiles_dir is None
    assert defaults.rubrics_dir is None

    profiles_dir = tmp_path / "profiles_snapshot"
    rubrics_dir = tmp_path / "rubrics_snapshot"
    args = parser.parse_args(
        ["--profiles-dir", str(profiles_dir), "--rubrics-dir", str(rubrics_dir)]
    )
    assert args.profiles_dir == profiles_dir
    assert args.rubrics_dir == rubrics_dir


def _make_managed_blob(tmp_path: Path, source: Path) -> tuple[Path, str]:
    sha = export_bundle.sha256_file(source)
    blob = tmp_path / "models" / "blobs" / f"{sha}.onnx"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(source.read_bytes())
    return blob, sha


def test_export_bundle_hardlinks_verified_shared_pose_blob(tmp_path: Path) -> None:
    artifacts, bundle_dir, pose_path = _setup_export_inputs(tmp_path, ["squat"])
    blob, sha = _make_managed_blob(tmp_path, pose_path)

    manifest = _run_export(artifacts, bundle_dir, blob, [])
    pose_dst = bundle_dir / blob.name
    assert manifest["models"]["pose"]["path"] == blob.name
    assert manifest["models"]["pose"]["sha256"] == sha
    try:
        assert os.path.samefile(blob, pose_dst)
    except OSError:
        pytest.skip("hard links are not supported on this filesystem")
    # Bundle snapshot is self-contained even if the shared blob link disappears.
    blob.unlink()
    assert pose_dst.is_file()
    assert export_bundle.sha256_file(pose_dst) == sha


def test_export_bundle_copies_external_pose_without_linking(tmp_path: Path) -> None:
    artifacts, bundle_dir, pose_path = _setup_export_inputs(tmp_path, ["squat"])

    manifest = _run_export(artifacts, bundle_dir, pose_path, [])
    pose_dst = bundle_dir / pose_path.name
    assert manifest["models"]["pose"]["path"] == pose_path.name
    assert manifest["models"]["pose"]["sha256"] == export_bundle.sha256_file(pose_path)
    assert not os.path.samefile(pose_path, pose_dst)
    assert pose_dst.read_bytes() == pose_path.read_bytes()


def test_copy_pose_model_falls_back_to_copy_on_hardlink_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "pose.onnx"
    source.write_bytes(b"managed-pose-bytes")
    blob, sha = _make_managed_blob(tmp_path, source)
    dest = tmp_path / "bundle" / blob.name

    attempts: list[tuple[Path, Path]] = []

    def _cross_device_link(src: Path, dst: Path) -> None:
        attempts.append((Path(src), Path(dst)))
        raise OSError(errno.EXDEV, "cross-device link not permitted")

    monkeypatch.setattr(export_bundle.os, "link", _cross_device_link)
    export_bundle.copy_pose_model_into_bundle(blob, dest)

    assert attempts, "managed blob should attempt a hard link first"
    assert dest.read_bytes() == blob.read_bytes()
    assert export_bundle.sha256_file(dest) == sha
    assert not os.path.samefile(blob, dest)
    assert [p.name for p in dest.parent.iterdir()] == [dest.name]


def test_copy_pose_model_does_not_link_unverified_blob_name(tmp_path: Path) -> None:
    source = tmp_path / "pose.onnx"
    source.write_bytes(b"pose-bytes")
    # Filename looks content-addressed but its SHA does not match the bytes.
    wrong_sha = "0" * 64
    blob = tmp_path / "models" / "blobs" / f"{wrong_sha}.onnx"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(source.read_bytes())
    dest = tmp_path / "bundle" / blob.name

    export_bundle.copy_pose_model_into_bundle(blob, dest)

    assert dest.read_bytes() == blob.read_bytes()
    assert not os.path.samefile(blob, dest)
