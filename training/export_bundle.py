"""Exports trained `MovementEncoder` + user-supplied real ONNX pose model
and writes a SHA-256 checksummed shipping `manifest.json` matching `motions-core`.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

import bridge  # noqa: E402
from dataset import JOINT_FAULT_NAMES  # noqa: E402
from models import MovementEncoder  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_MANAGED_BLOB_STEM_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_managed_pose_blob(source: Path) -> bool:
    """True when `source` resolves to a verified shared content-addressed blob.

    Managed blobs live at `.../models/blobs/<sha256>.onnx` and are immutable by
    registry contract (registered model aliases point at a blob hash and never
    mutate published blob bytes in place). Both the directory layout and the
    filename/content SHA-256 match must hold before hard-linking.
    """
    try:
        resolved = Path(source).resolve()
    except OSError:
        return False
    if (
        not resolved.is_file()
        or resolved.parent.name != "blobs"
        or resolved.parent.parent.name != "models"
        or resolved.suffix != ".onnx"
    ):
        return False
    expected = resolved.stem
    if not _MANAGED_BLOB_STEM_RE.fullmatch(expected):
        return False
    try:
        return sha256_file(resolved) == expected
    except OSError:
        return False


def _hardlink_atomic(source: Path, destination: Path) -> bool:
    """Atomically publishes a hard link to `source` at `destination`.

    Returns `False` on hard-link failure (cross-filesystem, unsupported, or
    permission errors) so the caller can fall back to `shutil.copy2`.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.unlink()
        try:
            os.link(source, tmp)
        except OSError:
            return False
        os.replace(tmp, destination)
        return True
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def copy_pose_model_into_bundle(pose_model: Path, destination: Path) -> None:
    """Installs a pose ONNX into a bundle snapshot, deduplicating managed blobs.

    A fully resolved source that is a verified shared `models/blobs/<sha256>.onnx`
    file is hard-linked (falling back to `copy2` only when linking fails).
    Arbitrary external pose files are always copied, because the user may mutate
    them later. Writers must never mutate a linked bundle destination in place
    (nor mutate published shared blobs); they must replace files atomically.
    """
    pose_model = Path(pose_model)
    destination = Path(destination)
    try:
        if pose_model.resolve() == destination.resolve():
            return
    except OSError:
        pass
    if _is_managed_pose_blob(pose_model):
        if _hardlink_atomic(pose_model.resolve(), destination):
            return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pose_model, destination)


def parse_input_size(raw: str) -> list[int]:
    dims = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(dims) != 4 or any(d <= 0 for d in dims):
        raise ValueError(f"--pose-input-size must be 4 positive ints (e.g. 1,3,256,256), got {raw!r}")
    return dims


STARTER_EXERCISES = frozenset({"squat", "glute_bridge", "bird_dog"})

# Canonical ONNX output names for the built-in `MovementEncoder`, in graph order.
ONNX_OUTPUT_NAMES = ["embedding", "phase_logits", "quality_logit", "joint_fault_logits"]


def build_output_spec() -> dict[str, Any]:
    """Returns the Protocol P2 `manifest.json` `output_spec` for the built-in encoder.

    `fault_labels` is `dataset.JOINT_FAULT_NAMES`, which matches
    `crates/motions-inference/src/judging.rs::JOINT_FAULT_NAMES` exactly
    (shoulder/elbow/wrist, then hip/knee/ankle pairs, left before right).
    """
    return {
        "output_spec_version": 1,
        "phase_output": "phase_logits",
        "phase_labels": ["rest", "initiating", "peak", "returning"],
        "quality_output": "quality_logit",
        "embedding_output": "embedding",
        "fault_output_name": "joint_fault_logits",
        "fault_kind": "joints",
        "fault_labels": list(JOINT_FAULT_NAMES),
    }


OUTPUT_SPEC = build_output_spec()
DEFAULT_OUTPUT_SPEC = OUTPUT_SPEC


def _window_torso(window: dict[str, Any]) -> Any:
    if "torso_angle_rad" in window:
        return window["torso_angle_rad"]
    return window["torso_angle"]


def _is_bridge_window(window: Any) -> bool:
    return (
        isinstance(window, dict)
        and "coords" in window
        and "visibility" in window
        and ("torso_angle_rad" in window or "torso_angle" in window)
    )


def load_parity_windows(path: Path) -> list[dict[str, Any]]:
    """Loads 1..=3 serialized `BridgeWindow` dicts from a JSON list file.

    Accepts a bare list (written by `train_and_eval.py`) plus forgiving
    `{"windows": [...]}` / `{"cases": [{"bridge_window": ...}]}` wrappers.
    Unusable entries are dropped and the result is capped at 3 windows.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw: Any = data
    if isinstance(data, dict):
        if isinstance(data.get("windows"), list):
            raw = data["windows"]
        elif isinstance(data.get("cases"), list):
            raw = [
                case.get("bridge_window")
                for case in data["cases"]
                if isinstance(case, dict)
            ]
        else:
            raw = [data]
    if not isinstance(raw, list):
        return []
    windows = [w for w in raw if _is_bridge_window(w)]
    return windows[:3]


def run_onnx_on_window(
    session: ort.InferenceSession, window: dict[str, Any]
) -> dict[str, list[float]]:
    """Runs one serialized `BridgeWindow` (batch-1) through the exported ONNX.

    Returns flat float lists keyed by the canonical output tensor names.
    """
    feeds = {
        "coords": np.asarray([window["coords"]], dtype=np.float32),
        "visibility": np.asarray([window["visibility"]], dtype=np.float32),
        "torso_angle": np.asarray([_window_torso(window)], dtype=np.float32),
    }
    outs = session.run(None, feeds)
    try:
        names = [o.name for o in session.get_outputs()]
    except Exception:  # pragma: no cover - defensive against odd ORT builds
        names = []
    by_name = dict(zip(names, outs)) if names else {}
    result: dict[str, list[float]] = {}
    for idx, canonical in enumerate(ONNX_OUTPUT_NAMES):
        tensor = by_name.get(canonical)
        if tensor is None and idx < len(outs):
            tensor = outs[idx]
        if tensor is None:
            raise ValueError(f"ONNX session missing expected output {canonical!r}")
        result[canonical] = np.asarray(tensor, dtype=np.float32).reshape(-1).tolist()
    return result


def write_parity_probe(
    judging_path: Path,
    windows: list[dict[str, Any]],
    probe_path: Path,
    session: ort.InferenceSession | None = None,
) -> Path | None:
    """Protocol P2: writes `parity_probe.json` from real ONNX outputs.

    Runs the *exported* `movement_encoder.onnx` (not PyTorch) on each window
    so expected values are true ONNX outputs. Returns the probe path, or
    `None` when no usable windows are available (probe stays optional for
    pre-existing bundles).
    """
    usable = [w for w in (windows or []) if _is_bridge_window(w)][:3]
    if not usable:
        return None
    sess = session or ort.InferenceSession(
        str(judging_path), providers=["CPUExecutionProvider"]
    )
    cases = [
        {"bridge_window": window, "outputs": run_onnx_on_window(sess, window)}
        for window in usable
    ]
    probe_path = Path(probe_path)
    probe_path.write_text(
        json.dumps({"version": 1, "cases": cases}, indent=2) + "\n", encoding="utf-8"
    )
    return probe_path


def humanize_exercise_id(exercise_id: str) -> str:
    """Turns `front_lunge` into `Front Lunge` (used when a profile has no title)."""
    words = exercise_id.replace("-", " ").replace("_", " ").split()
    return " ".join(word.title() for word in words)


def _load_profile(profiles_dir: Path | None, exercise_id: str) -> dict[str, Any] | None:
    if profiles_dir is None:
        return None
    profile_path = profiles_dir / f"{exercise_id}.json"
    if not profile_path.is_file():
        return None
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return profile if isinstance(profile, dict) else None


def build_manifest_exercises(
    exercise_ids: Iterable[str], profiles_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Builds `manifest.exercises` dynamically from reference exercise ids (sorted).

    Enriched from `<profiles_dir>/<id>.json` when present; otherwise falls back
    to humanized id / `any` camera view. Starter-3 entries never carry
    `phase_labels` so their existing `MovementPhase::label` strings are kept.
    """
    exercises: list[dict[str, Any]] = []
    for ex_id in sorted(exercise_ids):
        profile = _load_profile(profiles_dir, ex_id)
        if profile is not None:
            camera_views = profile.get("camera_views")
            if isinstance(camera_views, str):
                expected_camera_view = camera_views or "any"
            elif camera_views:
                expected_camera_view = "|".join(str(view) for view in camera_views)
            else:
                expected_camera_view = "any"
            entry: dict[str, Any] = {
                "id": ex_id,
                "name": profile.get("title") or humanize_exercise_id(ex_id),
                "expected_camera_view": expected_camera_view,
                "reference_path": "references.json",
                "fault_head_path": None,
            }
            phase_labels = profile.get("phase_labels")
            if phase_labels is not None and ex_id not in STARTER_EXERCISES:
                entry["phase_labels"] = phase_labels
        else:
            entry = {
                "id": ex_id,
                "name": humanize_exercise_id(ex_id),
                "expected_camera_view": "any",
                "reference_path": "references.json",
                "fault_head_path": None,
            }
        exercises.append(entry)
    return exercises


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified ONNX shipping bundle")
    parser.add_argument("--artifacts-dir", type=Path, default=TRAINING_DIR / "artifacts")
    parser.add_argument("--bundle-dir", type=Path, default=TRAINING_DIR.parent / "bundle")
    parser.add_argument("--pose-model", type=Path, required=True, help="Path to a real local .onnx pose model")
    parser.add_argument("--pose-version", type=str, default="1.0.0")
    parser.add_argument("--pose-licence", type=str, default="Apache-2.0 (user supplied)")
    parser.add_argument("--pose-input-size", type=str, default="1,3,256,256")
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        default=None,
        help="Optional profiles snapshot dir (<profiles-dir>/<exercise_id>.json) enriching manifest.exercises.",
    )
    parser.add_argument(
        "--rubrics-dir",
        type=Path,
        default=None,
        help="Optional rubrics snapshot dir (accepted for uniform Rust argv; not required for standalone calls).",
    )
    parser.add_argument(
        "--training-method",
        type=str,
        default="builtin",
        help="Training method name stamped into manifest provenance (default: builtin).",
    )
    parser.add_argument(
        "--method-sha256",
        type=str,
        default=None,
        help="Optional SHA-256 of the training method scripts, stamped when provided.",
    )
    parser.add_argument(
        "--test-adaptive-reuse",
        action="store_true",
        help="Stamp test_adaptive_reuse=true into the manifest (budget override was used).",
    )
    parser.add_argument(
        "--parity-windows-path",
        type=Path,
        default=None,
        help=(
            "Optional JSON list of 1..=3 serialized BridgeWindow dicts for Protocol P2 "
            "parity_probe.json; defaults to <artifacts-dir>/parity_windows.json when present."
        ),
    )
    args = parser.parse_args()

    if not args.pose_model.exists():
        raise FileNotFoundError(f"Pose model not found: {args.pose_model}")
    onnx.checker.check_model(str(args.pose_model))
    pose_input_size = parse_input_size(args.pose_input_size)

    args.bundle_dir.mkdir(parents=True, exist_ok=True)
    encoder_ckpt = args.artifacts_dir / "best_encoder.pt"
    if not encoder_ckpt.exists():
        raise FileNotFoundError(f"Missing {encoder_ckpt}; run train_and_eval.py first")

    # 1. Export movement_encoder.onnx
    encoder = MovementEncoder(num_joints=17, hidden_dim=96, embed_dim=64)
    encoder.load_state_dict(torch.load(encoder_ckpt, map_location="cpu", weights_only=True))
    encoder.eval()

    judging_path = args.bundle_dir / "movement_encoder.onnx"
    dummy_c = torch.zeros((1, 60, 17, 2), dtype=torch.float32)
    dummy_v = torch.ones((1, 60, 17), dtype=torch.float32)
    dummy_t = torch.zeros((1, 60), dtype=torch.float32)

    torch.onnx.export(
        encoder,
        (dummy_c, dummy_v, dummy_t),
        str(judging_path),
        input_names=["coords", "visibility", "torso_angle"],
        output_names=["embedding", "phase_logits", "quality_logit", "joint_fault_logits"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(judging_path))

    # Verify with onnxruntime
    sess = ort.InferenceSession(str(judging_path), providers=["CPUExecutionProvider"])
    outs = sess.run(
        None,
        {
            "coords": dummy_c.numpy(),
            "visibility": dummy_v.numpy(),
            "torso_angle": dummy_t.numpy(),
        },
    )
    assert all(np.isfinite(o).all() for o in outs)

    # 2. Copy/hard-link and checksum the real user-supplied ONNX pose model
    pose_dst = args.bundle_dir / args.pose_model.name
    copy_pose_model_into_bundle(args.pose_model, pose_dst)
    pose_sha = sha256_file(pose_dst)

    # 3. Copy references.json if present; its exercise keys drive manifest.exercises
    refs_src = args.artifacts_dir / "references.json"
    reference_exercise_ids: list[str] = []
    if refs_src.exists():
        shutil.copy2(refs_src, args.bundle_dir / "references.json")
        try:
            refs_doc = json.loads(refs_src.read_text(encoding="utf-8"))
            if isinstance(refs_doc, dict) and isinstance(refs_doc.get("exercises"), dict):
                reference_exercise_ids = sorted(refs_doc["exercises"].keys())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not read references from {refs_src}: {exc}", file=sys.stderr)

    # 4. Write manifest.json matching crates/motions-core/src/types.rs
    manifest = {
        "bundle_version": "0.1.0",
        "bridge_version": bridge.bridge_version(),
        "skeleton_id": "coco17",
        "joint_names": bridge.skeleton_joint_names("coco_17"),
        "window_config": {
            "duration_ms": 5000,
            "num_steps": 60,
            "sample_rate_hz": 12.0,
            "step_stride_ms": 100,
        },
        "models": {
            "detector": None,
            "pose": {
                "path": pose_dst.name,
                "version": args.pose_version,
                "sha256": pose_sha,
                "input_size": pose_input_size,
                "output_dim": 51,
                "licence_note": args.pose_licence,
            },
            "judging": {
                "path": "movement_encoder.onnx",
                "version": "0.1.0",
                "sha256": sha256_file(judging_path),
                "input_size": [1, 60, 17, 2],
                "output_dim": 64,
                "licence_note": "Trained locally on clinician-labeled recordings in project_index.json.",
            },
        },
        "exercises": build_manifest_exercises(
            reference_exercise_ids, profiles_dir=args.profiles_dir
        ),
        "output_spec": build_output_spec(),
    }
    # Optional top-level provenance fields (ADR-035 Slice 2).
    if args.training_method:
        manifest["training_method"] = args.training_method
    if args.method_sha256:
        manifest["method_sha256"] = args.method_sha256
    if args.test_adaptive_reuse:
        manifest["test_adaptive_reuse"] = True
    # 5. Copy label_summary provenance from benchmark_report.json when available
    report_path = args.artifacts_dir / "benchmark_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            label_summary = report.get("label_summary")
            if isinstance(label_summary, dict):
                manifest["label_summary"] = label_summary
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not read label_summary from {report_path}: {exc}", file=sys.stderr)

    # 6. Protocol P2 parity probe: run the exported ONNX on real bridge windows.
    parity_path = args.parity_windows_path
    if parity_path is None:
        candidate = args.artifacts_dir / "parity_windows.json"
        parity_path = candidate if candidate.is_file() else None
    if parity_path is not None:
        try:
            parity_windows = load_parity_windows(parity_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(
                f"Warning: could not load parity windows from {parity_path}: {exc}",
                file=sys.stderr,
            )
            parity_windows = []
        if parity_windows:
            write_parity_probe(
                judging_path,
                parity_windows,
                args.bundle_dir / "parity_probe.json",
                session=sess,
            )
        elif args.parity_windows_path is not None:
            print(
                f"Warning: no usable BridgeWindow dicts (1..=3) in {parity_path}; "
                "skipping parity_probe.json",
                file=sys.stderr,
            )

    manifest_path = args.bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported verified bundle to {args.bundle_dir}")


if __name__ == "__main__":
    main()
