"""Exports trained `MovementEncoder` + user-supplied real ONNX pose model
and writes a SHA-256 checksummed shipping `manifest.json` matching `motions-core`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

import bridge  # noqa: E402
from models import MovementEncoder  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_input_size(raw: str) -> list[int]:
    dims = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(dims) != 4 or any(d <= 0 for d in dims):
        raise ValueError(f"--pose-input-size must be 4 positive ints (e.g. 1,3,256,256), got {raw!r}")
    return dims


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified ONNX shipping bundle")
    parser.add_argument("--artifacts-dir", type=Path, default=TRAINING_DIR / "artifacts")
    parser.add_argument("--bundle-dir", type=Path, default=TRAINING_DIR.parent / "bundle")
    parser.add_argument("--pose-model", type=Path, required=True, help="Path to a real local .onnx pose model")
    parser.add_argument("--pose-version", type=str, default="1.0.0")
    parser.add_argument("--pose-licence", type=str, default="Apache-2.0 (user supplied)")
    parser.add_argument("--pose-input-size", type=str, default="1,3,256,256")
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

    # 2. Copy and checksum the real user-supplied ONNX pose model
    pose_dst = args.bundle_dir / args.pose_model.name
    if args.pose_model.resolve() != pose_dst.resolve():
        shutil.copy2(args.pose_model, pose_dst)
    pose_sha = sha256_file(pose_dst)

    # 3. Copy references.json if present
    refs_src = args.artifacts_dir / "references.json"
    refs_rel = None
    if refs_src.exists():
        shutil.copy2(refs_src, args.bundle_dir / "references.json")
        refs_rel = "references.json"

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
        "exercises": [
            {
                "id": "squat",
                "name": "Squat",
                "expected_camera_view": "side_or_45",
                "reference_path": refs_rel,
                "fault_head_path": None,
            },
            {
                "id": "glute_bridge",
                "name": "Glute Bridge",
                "expected_camera_view": "side_lying",
                "reference_path": refs_rel,
                "fault_head_path": None,
            },
            {
                "id": "bird_dog",
                "name": "Bird-Dog",
                "expected_camera_view": "side_quadruped",
                "reference_path": refs_rel,
                "fault_head_path": None,
            },
        ],
    }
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

    manifest_path = args.bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported verified bundle to {args.bundle_dir}")


if __name__ == "__main__":
    main()
