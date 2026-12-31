"""3-way + MAE benchmark on real local recordings using strict person-level splits
and compiled Rust `motions_py` bridge math.

Compares on identical splits:
1. Baseline 1: Compiled Rust Angle Rules (`motions_core::AngleRuleEvaluator`)
2. Baseline 2: Small Supervised 1D TCN
3. Candidate 3A: Self-supervised Skeleton JEPA (SIGReg) + hybrid probes
4. Candidate 3B: Self-supervised Skeleton MAE + hybrid probes
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

import bridge  # noqa: E402
from dataset import (  # noqa: E402
    FAULT_INDEX,
    JOINT_FAULT_NAMES,
    WindowDataset,
    _effective_positive_fault_tokens,
    encode_fault_vector,
    fault_target_stats,
    filter_and_summarize_labels,
    label_fault_joints,
    label_fault_supervision,
    label_quality,
    merged_sample_tags,
    normalize_tags,
    verify_no_person_leakage,
)
from models import MovementEncoder, SkeletonJEPA, SkeletonMAE  # noqa: E402


def _encode_fault_vector(fault_joints: list[str]) -> list[float]:
    return encode_fault_vector(fault_joints)


def load_samples_with_summary(
    index_path: Path, rubrics_dir: Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Loads accepted/gold windows from real dot tables and returns `(samples, label_summary)`."""
    if not index_path.exists():
        raise SystemExit(
            f"Project index not found at {index_path}. "
            "Import local videos, extract dot tables, and save rep labels in the workbench first."
        )

    index = json.loads(index_path.read_text(encoding="utf-8"))
    all_videos_by_id: dict[str, dict[str, Any]] = {}
    dot_tables_by_id: dict[str, dict[str, Any]] = {}
    for video in index.get("videos", []):
        all_videos_by_id[video["video_id"]] = video
        dot_path_str = video.get("dot_table_path")
        if not dot_path_str:
            continue
        dot_path = Path(dot_path_str)
        if not dot_path.exists():
            continue
        dot_tables_by_id[video["video_id"]] = json.loads(dot_path.read_text(encoding="utf-8"))

    if not dot_tables_by_id:
        raise SystemExit(
            "No extracted local dot tables found. "
            "Register a local Apache-2.0 ONNX pose model in Settings, import videos on Training, "
            "and run Extract Dot Tables first."
        )

    labels = index.get("labels", [])
    if not labels:
        raise SystemExit(
            "No rep labels found in project_index.json. "
            "Run agent labeling (or save labels on Labeling with Manual Override) before training."
        )

    kept_labels, label_summary = filter_and_summarize_labels(
        labels, all_videos_by_id, rubrics_dir=rubrics_dir
    )
    if not kept_labels:
        raise SystemExit(
            "No usable labels after filtering: training uses only 'accepted' and 'gold' labels "
            f"(skipped {label_summary['skipped_proposed']} proposed and "
            f"{label_summary['skipped_disputed']} disputed labels). "
            "Wait for agent label consensus or resolve disputed labels first."
        )

    bridge_cfg = (index.get("settings") or {}).get("bridge")
    flags_cache: dict[str, dict[str, bool]] = {}
    targets_cache: dict[tuple[str, str], dict[str, list[str] | None]] = {}
    samples: list[dict[str, Any]] = []
    for label in kept_labels:
        vid_id = label.get("video_id")
        if vid_id not in dot_tables_by_id:
            continue
        video = all_videos_by_id.get(vid_id) or {}
        if not video:
            continue
        table = dot_tables_by_id[vid_id]
        header = table["header"]
        frames = table["frames"]
        if not frames:
            continue

        ex_id = label.get("exercise_id") or video["exercise_id"]
        start_ms = int(label["start_ms"])
        end_ms = int(label["end_ms"])
        dur = max(1, end_ms - start_ms)
        fault_vec, fault_mask = label_fault_supervision(
            label,
            exercise_id=ex_id,
            rubrics_dir=rubrics_dir,
            _flags_cache=flags_cache,
            _targets_cache=targets_cache,
        )
        quality_good = 1 if label_quality(label) == "good" else 0
        is_ref = bool(video.get("is_reference")) or (quality_good == 1)
        # Slice 3: per-tag benchmark slicing merges label tags with parent video tags.
        sample_tags = merged_sample_tags(label, video)

        for phase_idx, frac in enumerate((0.15, 0.40, 0.65, 0.90)):
            ts = start_ms + int(dur * frac)
            window = bridge.build_window(
                frames=frames,
                frame_width=int(header["width"]),
                frame_height=int(header["height"]),
                skeleton_id=header["skeleton_id"],
                coordinate_space=header["coordinate_space"],
                end_timestamp_ms=ts,
                camera_roll_rad=0.0,
                config=bridge_cfg,
            )
            samples.append(
                {
                    "video_id": vid_id,
                    "person_id": video["person_id"],
                    "exercise_id": ex_id,
                    "split": video.get("split", "train"),
                    "label_id": label.get("label_id"),
                    "tags": list(sample_tags),
                    "is_reference": is_ref,
                    "phase": phase_idx,
                    "quality_good": quality_good,
                    "fault": fault_vec,
                    "fault_mask": fault_mask,
                    "label": label,
                    "window": window,
                }
            )

    if not samples:
        raise SystemExit(
            "Usable accepted/gold labels do not match any video with an extracted dot table. "
            "Extract dot tables for the labeled videos first."
        )
    return samples, label_summary


def load_real_samples(
    index_path: Path, rubrics_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Loads filtered (accepted/gold) clinician/agent rep windows (backward-compatible helper)."""
    samples, _ = load_samples_with_summary(index_path, rubrics_dir=rubrics_dir)
    return samples


def _binary_f1(preds: np.ndarray, targets: np.ndarray) -> float:
    tp = float(np.logical_and(preds == 1, targets == 1).sum())
    fp = float(np.logical_and(preds == 1, targets == 0).sum())
    fn = float(np.logical_and(preds == 0, targets == 1).sum())
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def select_device(requested: str = "auto") -> torch.device:
    """Selects CUDA, MPS, or CPU automatically (or honours an explicit override)."""
    mode = (requested or "auto").strip().lower()
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("Requested --device cuda, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if mode == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise SystemExit("Requested --device mps, but MPS is not available on this host.")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _torch_build_info() -> dict[str, Any]:
    """Reads the installed PyTorch build and accelerator availability without raising."""
    cuda_available = False
    cuda_device_count = 0
    cuda_device_name = None
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False
    if cuda_available:
        try:
            cuda_device_count = int(torch.cuda.device_count())
        except Exception:
            cuda_device_count = 0
        try:
            cuda_device_name = torch.cuda.get_device_name(0)
        except Exception:
            cuda_device_name = None

    mps = getattr(torch.backends, "mps", None)
    mps_built = False
    mps_available = False
    if mps is not None:
        try:
            mps_built = bool(mps.is_built())
        except Exception:
            mps_built = False
        try:
            mps_available = bool(mps.is_available())
        except Exception:
            mps_available = False

    if cuda_available:
        device_name: str | None = cuda_device_name
    elif mps_available:
        device_name = "Apple Silicon (Metal)"
    else:
        device_name = "CPU"
    return {
        "torch_version": str(getattr(torch, "__version__", "") or ""),
        "torch_cuda_build": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "cuda_device_name": cuda_device_name,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "device_name": device_name,
    }


def _selftest_device_name(target: str, build_info: dict[str, Any]) -> str | None:
    if target == "cuda":
        return build_info["cuda_device_name"]
    if target == "mps":
        return "Apple Silicon (Metal)"
    return "CPU"


def run_device_selftest(requested_device: str = "auto") -> dict[str, Any]:
    """Verifies the candidate accelerator with real f32 matmul + encoder forward/backward.

    Never raises for device/runtime problems: returns a JSON-serializable dict with
    `ok`, `selftest` ("pass" | "fail"), `selftest_error`, `device`, `device_name`,
    and the PyTorch build probe fields. Apple Metal fallback is enabled by default
    so a missing Metal op falls back to CPU with a visible warning instead of crashing.
    """
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    mode = (requested_device or "auto").strip().lower()
    build_info = _torch_build_info()
    result: dict[str, Any] = {
        "ok": False,
        "selftest": "fail",
        "selftest_error": None,
        "device": "cpu",
        **build_info,
        "device_name": "CPU",
    }
    if mode not in ("auto", "cpu", "cuda", "mps"):
        result["selftest_error"] = (
            f"Invalid device {requested_device!r}; expected one of auto, cpu, cuda, mps."
        )
        return result

    cuda_available = bool(build_info["cuda_available"])
    mps_available = bool(build_info["mps_available"])
    if mode == "auto":
        target = "cuda" if cuda_available else "mps" if mps_available else "cpu"
    elif mode == "cpu":
        target = "cpu"
    elif mode == "cuda":
        target = "cuda"
        if not cuda_available:
            result.update(
                device="cuda",
                device_name=_selftest_device_name("cuda", build_info),
                selftest_error="Requested --device cuda, but torch.cuda.is_available() is False",
            )
            return result
    else:
        target = "mps"
        if not mps_available:
            result.update(
                device="mps",
                device_name=_selftest_device_name("mps", build_info),
                selftest_error="Requested --device mps, but torch.backends.mps.is_available() is False",
            )
            return result

    try:
        dev = torch.device(target)
        # Metal has no float64 support: keep every tensor f32 and verify outputs/grads.
        a = torch.randn((64, 64), dtype=torch.float32, device=dev, requires_grad=True)
        b = torch.randn((64, 64), dtype=torch.float32, device=dev, requires_grad=True)
        c = a @ b
        loss_mm = c.square().mean()
        loss_mm.backward()
        for tensor in (a, b, c, loss_mm, a.grad, b.grad):
            if (
                tensor is None
                or tensor.dtype != torch.float32
                or not bool(torch.isfinite(tensor).all().item())
            ):
                raise RuntimeError("f32 matmul or backward produced a non-f32/non-finite tensor")

        # Real window shapes: T=60 (`WindowConfig::default().num_steps`),
        # K=17 (`MovementEncoder` default num_joints / bridge 17-joint skeleton).
        t_steps, k_joints = 60, 17
        model = MovementEncoder().to(dev)
        coords = torch.randn((2, t_steps, k_joints, 2), dtype=torch.float32, device=dev)
        vis = torch.ones((2, t_steps, k_joints), dtype=torch.float32, device=dev)
        torso = torch.randn((2, t_steps), dtype=torch.float32, device=dev)
        emb, p_logits, q_logit, f_logits = model(coords, vis, torso)
        loss = p_logits.square().mean() + q_logit.square().mean() + f_logits.square().mean()
        model.zero_grad()
        loss.backward()
        for out in (emb, p_logits, q_logit, f_logits, loss):
            if out.dtype != torch.float32 or not bool(torch.isfinite(out).all().item()):
                raise RuntimeError("MovementEncoder produced a non-f32/non-finite output")
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads:
            raise RuntimeError("MovementEncoder backward produced no parameter gradients")
        for grad in grads:
            if grad.dtype != torch.float32 or not bool(torch.isfinite(grad).all().item()):
                raise RuntimeError("MovementEncoder backward produced a non-f32/non-finite gradient")
        result.update(
            ok=True,
            selftest="pass",
            selftest_error=None,
            device=target,
            device_name=_selftest_device_name(target, build_info),
        )
    except Exception as exc:
        result.update(
            ok=False,
            selftest="fail",
            selftest_error=f"{type(exc).__name__}: {exc}",
            device=target,
            device_name=_selftest_device_name(target, build_info),
        )
    return result


def evaluate_encoder(
    model: MovementEncoder, loader: DataLoader, device: torch.device | None = None
) -> dict[str, float]:
    dev = device or torch.device("cpu")
    model.eval()
    phase_preds, phase_true = [], []
    qual_preds, qual_true = [], []
    fault_preds, fault_true, fault_masks = [], [], []

    with torch.no_grad():
        for batch in loader:
            coords = batch["coords"].to(dev)
            vis = batch["visibility"].to(dev)
            torso = batch["torso_angle"].to(dev)
            _, p_logits, q_logit, f_logits = model(coords, vis, torso)
            phase_preds.append(p_logits.argmax(dim=-1).detach().cpu().numpy())
            phase_true.append(batch["phase"].detach().cpu().numpy())
            qual_preds.append((torch.sigmoid(q_logit).squeeze(-1) >= 0.5).int().detach().cpu().numpy())
            qual_true.append(batch["quality"].int().detach().cpu().numpy())
            fault_preds.append((torch.sigmoid(f_logits) >= 0.5).int().detach().cpu().numpy())
            fault_true.append(batch["fault"].int().detach().cpu().numpy())
            if "fault_mask" in batch:
                fault_masks.append(batch["fault_mask"].detach().cpu().numpy())

    pp = np.concatenate(phase_preds)
    pt = np.concatenate(phase_true)
    qp = np.concatenate(qual_preds)
    qt = np.concatenate(qual_true)
    fp = np.concatenate(fault_preds).reshape(-1)
    ft = np.concatenate(fault_true).reshape(-1)
    if fault_masks:
        fm = np.concatenate(fault_masks).reshape(-1) > 0.5
        fault_f1 = _binary_f1(fp[fm], ft[fm]) if fm.any() else 0.0
    else:
        fault_f1 = _binary_f1(fp, ft)

    phase_acc = float((pp == pt).mean())
    rep_mae = float(abs(((pp == 2).sum() - (pt == 2).sum())) / max(len(pt) / 4.0, 1.0))
    return {
        "phase_accuracy": phase_acc,
        "rep_count_mae": rep_mae,
        "quality_f1": _binary_f1(qp, qt),
        "fault_f1": fault_f1,
    }


def evaluate_encoder_per_exercise(
    model: MovementEncoder,
    test_samples: list[dict[str, Any]],
    device: torch.device | None = None,
) -> dict[str, dict[str, float]]:
    """Computes phase accuracy, rep MAE, quality F1, and fault F1 per exercise."""
    by_ex: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in test_samples:
        by_ex[s["exercise_id"]].append(s)
    out: dict[str, dict[str, float]] = {}
    for ex in sorted(by_ex):
        items = by_ex[ex]
        loader = DataLoader(WindowDataset(items), batch_size=min(32, len(items)), shuffle=False)
        metrics = evaluate_encoder(model, loader, device=device)
        out[ex] = {"samples": len(items), **metrics}
    return out


def _count_distinct_labels(items: list[dict[str, Any]]) -> int:
    """Distinct label count for a sample group.

    Samples built by `load_samples_with_summary` carry `label_id` (4 phase
    windows per label), so distinct IDs are counted. Samples without any
    `label_id` fall back to the same 4-windows-per-label expansion.
    """
    label_ids = {
        str(s.get("label_id")) for s in items if s.get("label_id") not in (None, "")
    }
    missing = sum(1 for s in items if s.get("label_id") in (None, ""))
    if missing:
        return len(label_ids) + max(1, (missing + 3) // 4)
    return len(label_ids)


def evaluate_encoder_per_tag(
    model: MovementEncoder,
    test_samples: list[dict[str, Any]],
    device: torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Computes locked-test metrics per tag (ADR-035 Slice 3 `metrics_by_tag`).

    Groups `test_samples` by each normalized tag in the sample's merged
    `tags` (label tags union video tags, attached by
    `load_samples_with_summary`; gold/test label preference has already
    been applied upstream when `test_samples` was built). Every tag group
    with at least one sample is scored with the exact masked-fault
    `evaluate_encoder`, so `fault_f1` only counts supervised joints.
    """
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in test_samples or []:
        for tag in normalize_tags(s.get("tags", [])):
            by_tag[tag].append(s)

    out: dict[str, dict[str, Any]] = {}
    for tag in sorted(by_tag):
        items = by_tag[tag]
        if not items:
            continue
        loader = DataLoader(WindowDataset(items), batch_size=min(32, len(items)), shuffle=False)
        metrics = evaluate_encoder(model, loader, device=device)
        out[tag] = {
            "labels": _count_distinct_labels(items),
            "samples": len(items),
            "phase_accuracy": float(metrics["phase_accuracy"]),
            "quality_f1": float(metrics["quality_f1"]),
            "fault_f1": float(metrics["fault_f1"]),
        }
    return out


# Aliases under the other natural names for the same per-tag scorer.
compute_metrics_by_tag = evaluate_encoder_per_tag
evaluate_metrics_by_tag = evaluate_encoder_per_tag
compute_per_tag_metrics = evaluate_encoder_per_tag


def attach_selected_metrics_by_tag(
    results: list[dict[str, Any]],
    selected_model: str,
    metrics_by_tag: dict[str, Any],
) -> dict[str, Any]:
    """Attaches `metrics_by_tag` to the selected contender row (`label_budget == 1.0`).

    Returns `metrics_by_tag` unchanged so `main()` can emit it verbatim as
    the top-level `selected_per_tag` convenience field.
    """
    target: dict[str, Any] | None = None
    for row in results or []:
        if row.get("model") != selected_model:
            continue
        try:
            budget = float(row.get("label_budget", 0.0) or 0.0)
        except (TypeError, ValueError):
            budget = 0.0
        if budget == 1.0:
            target = row
            break
        if target is None:
            target = row
    if target is not None:
        target["metrics_by_tag"] = metrics_by_tag
    return metrics_by_tag


attach_metrics_by_tag_to_selected = attach_selected_metrics_by_tag
attach_selected_per_tag = attach_selected_metrics_by_tag


def evaluate_rust_baseline(test_samples: list[dict[str, Any]]) -> dict[str, Any]:
    by_ex: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in test_samples:
        by_ex[s["exercise_id"]].append(s)

    supported_ex = {"squat", "glute_bridge", "bird_dog"}
    phase_map = {"rest": 0, "initiating": 1, "peak": 2, "returning": 3, "unknown": 0}
    pp, pt, qp, qt = [], [], [], []
    per_exercise: dict[str, dict[str, float]] = {}
    unsupported_exercises_skipped: list[str] = []
    for ex in sorted(by_ex):
        items = by_ex[ex]
        if ex not in supported_ex:
            # Never run a different exercise's angle rules; manual labels on non-starter poses
            # still train/evaluate neural candidates, and are listed explicitly here.
            unsupported_exercises_skipped.append(ex)
            continue
        windows = [s["window"] for s in items]
        outs = bridge.evaluate_angle_baseline(ex, windows)
        ex_pp, ex_pt, ex_qp, ex_qt = [], [], [], []
        for s, o in zip(items, outs):
            pv = phase_map.get(o["phase"], 0)
            tv = int(s["phase"])
            q_score = o["quality_score"] if o["quality_score"] is not None else 0.5
            qv = 1 if q_score >= 0.85 else 0
            tq = int(s["quality_good"])
            pp.append(pv); pt.append(tv); qp.append(qv); qt.append(tq)
            ex_pp.append(pv); ex_pt.append(tv); ex_qp.append(qv); ex_qt.append(tq)
        epp, ept, eqp, eqt = np.asarray(ex_pp), np.asarray(ex_pt), np.asarray(ex_qp), np.asarray(ex_qt)
        per_exercise[ex] = {
            "samples": len(items),
            "phase_accuracy": float((epp == ept).mean()),
            "rep_count_mae": float(abs((epp == 2).sum() - (ept == 2).sum()) / max(len(ept) / 4.0, 1.0)),
            "quality_f1": _binary_f1(eqp, eqt),
            "fault_f1": 0.0,
        }

    pp_arr = np.asarray(pp)
    pt_arr = np.asarray(pt)
    qp_arr = np.asarray(qp)
    qt_arr = np.asarray(qt)
    return {
        "model": "baseline_1_rust_angle_rules",
        "label_budget": 0.0,
        "phase_accuracy": float((pp_arr == pt_arr).mean()) if len(pp_arr) else 0.0,
        "rep_count_mae": (
            float(abs((pp_arr == 2).sum() - (pt_arr == 2).sum()) / max(len(pt_arr) / 4.0, 1.0))
            if len(pt_arr)
            else 0.0
        ),
        "quality_f1": _binary_f1(qp_arr, qt_arr),
        "fault_f1": 0.0,
        "per_exercise": per_exercise,
        "unsupported_exercises_skipped": unsupported_exercises_skipped,
    }


def train_supervised(
    model: MovementEncoder,
    train_loader: DataLoader,
    epochs: int,
    lr: float = 2e-3,
    freeze_backbone: bool = False,
    device: torch.device | None = None,
) -> None:
    dev = device or torch.device("cpu")
    model.to(dev)
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            coords = batch["coords"].to(dev)
            vis = batch["visibility"].to(dev)
            torso = batch["torso_angle"].to(dev)
            phase = batch["phase"].to(dev)
            quality = batch["quality"].to(dev)
            fault = batch["fault"].to(dev)
            if "fault_mask" in batch:
                fault_mask = batch["fault_mask"].to(dev)
            else:
                fault_mask = torch.ones_like(fault)
            opt.zero_grad()
            _, p_logits, q_logit, f_logits = model(coords, vis, torso)
            loss_p = F.cross_entropy(p_logits, phase)
            loss_q = F.binary_cross_entropy_with_logits(q_logit.squeeze(-1), quality)
            loss_f_raw = F.binary_cross_entropy_with_logits(f_logits, fault, reduction="none")
            loss_f = (loss_f_raw * fault_mask).sum() / fault_mask.sum().clamp(min=1.0)
            loss = loss_p + loss_q + loss_f
            loss.backward()
            opt.step()


def fit_candidate(
    model_kind: str,
    train_samples_for_supervised: list[dict[str, Any]],
    pretrain_samples_for_ssl: list[dict[str, Any]],
    epochs: int,
    seed: int,
    device: torch.device | None = None,
) -> MovementEncoder:
    """Trains and returns a fresh `MovementEncoder` on `device` for `model_kind`.

    Preserves the exact per-candidate seeding (`torch.manual_seed(seed)` before
    model instantiation) and hyperparameters of the original selection loop:
    - `baseline_2_supervised_tcn`: `MovementEncoder` + `train_supervised`
      (`epochs`, default `lr=2e-3`, `freeze_backbone=False`).
    - `candidate_3a_jepa_sigreg`: `SkeletonJEPA` SSL pretraining with AdamW
      `lr=2e-3` over `pretrain_samples_for_ssl` for `max(4, epochs // 2)` epochs,
      then `train_supervised(jepa.encoder, epochs=epochs, lr=1.5e-3,
      freeze_backbone=False)`; returns `jepa.encoder`.
    - `candidate_3b_mae`: `SkeletonMAE` with the same pretrain/fine-tune recipe;
      returns `mae.encoder`.

    DataLoader construction matches the previous inline semantics: supervised
    `batch_size=min(16, len(train_sub))` and pretrain
    `batch_size=min(32, len(pre_pool))`, both `shuffle=True` with
    `drop_last=(n > bs and n % bs == 1)`.
    """
    dev = device or torch.device("cpu")
    train_sub = list(train_samples_for_supervised or [])
    if not train_sub:
        raise ValueError(
            f"fit_candidate({model_kind!r}) requires non-empty train_samples_for_supervised"
        )
    pre_pool = list(pretrain_samples_for_ssl or []) or train_sub

    tr_bs = min(16, len(train_sub))
    train_loader = DataLoader(
        WindowDataset(train_sub),
        batch_size=tr_bs,
        shuffle=True,
        drop_last=(len(train_sub) > tr_bs and len(train_sub) % tr_bs == 1),
    )
    pre_bs = min(32, len(pre_pool))
    pretrain_loader = DataLoader(
        WindowDataset(pre_pool),
        batch_size=pre_bs,
        shuffle=True,
        drop_last=(len(pre_pool) > pre_bs and len(pre_pool) % pre_bs == 1),
    )

    if model_kind == "baseline_2_supervised_tcn":
        torch.manual_seed(seed)
        sup = MovementEncoder().to(dev)
        train_supervised(sup, train_loader, epochs=epochs, device=dev)
        return sup

    if model_kind == "candidate_3a_jepa_sigreg":
        torch.manual_seed(seed)
        jepa = SkeletonJEPA().to(dev)
        opt_j = torch.optim.AdamW(jepa.parameters(), lr=2e-3)
        jepa.train()
        for _ in range(max(4, epochs // 2)):
            for batch in pretrain_loader:
                opt_j.zero_grad()
                loss = jepa.pretrain_loss(
                    batch["coords"].to(dev),
                    batch["visibility"].to(dev),
                    batch["torso_angle"].to(dev),
                )
                loss.backward()
                opt_j.step()
        train_supervised(
            jepa.encoder,
            train_loader,
            epochs=epochs,
            lr=1.5e-3,
            freeze_backbone=False,
            device=dev,
        )
        return jepa.encoder

    if model_kind == "candidate_3b_mae":
        torch.manual_seed(seed)
        mae = SkeletonMAE().to(dev)
        opt_m = torch.optim.AdamW(mae.parameters(), lr=2e-3)
        mae.train()
        for _ in range(max(4, epochs // 2)):
            for batch in pretrain_loader:
                opt_m.zero_grad()
                loss = mae.pretrain_loss(
                    batch["coords"].to(dev),
                    batch["visibility"].to(dev),
                    batch["torso_angle"].to(dev),
                )
                loss.backward()
                opt_m.step()
        train_supervised(
            mae.encoder,
            train_loader,
            epochs=epochs,
            lr=1.5e-3,
            freeze_backbone=False,
            device=dev,
        )
        return mae.encoder

    raise ValueError(f"Unknown candidate model_kind: {model_kind!r}")


def compute_references(
    model: MovementEncoder,
    ref_samples: list[dict[str, Any]],
    device: torch.device | None = None,
) -> dict[str, Any]:
    if not ref_samples:
        return {"embedding_dim": 64, "exercises": {}}
    dev = device or torch.device("cpu")
    model.to(dev)
    model.eval()
    by_ex: dict[str, list[np.ndarray]] = defaultdict(list)
    with torch.no_grad():
        for s in ref_samples:
            c = torch.tensor([s["window"]["coords"]], dtype=torch.float32, device=dev)
            v = torch.tensor([s["window"]["visibility"]], dtype=torch.float32, device=dev)
            t = torch.tensor([s["window"]["torso_angle_rad"]], dtype=torch.float32, device=dev)
            emb, _, _, _ = model(c, v, t)
            by_ex[s["exercise_id"]].append(emb.squeeze(0).detach().cpu().numpy())

    exercises: dict[str, Any] = {}
    emb_dim = 64
    for ex, embs in by_ex.items():
        mat = np.stack(embs, axis=0)
        mean = mat.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm > 1e-6:
            mean = mean / norm
        emb_dim = int(mean.shape[0])
        exercises[ex] = {"centroid": mean.tolist(), "phase_centroids": {}}
    return {"embedding_dim": emb_dim, "exercises": exercises}


def load_method_config(config_path: Path | None) -> dict[str, Any]:
    """Loads the optional `--config` JSON object (`{}` when omitted)."""
    if config_path is None:
        return {}
    config_path = Path(config_path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read method config {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"Method config {config_path} must be a JSON object.")
    return data


def _holdout_count(n_items: int, fraction: float = 0.2) -> int:
    """Number of held-out units for an ~20% holdout, clamped to keep both sides non-empty."""
    if n_items < 2:
        return 0
    return max(1, min(n_items - 1, int(round(n_items * fraction))))


def _seeded_shuffle(items: list[str], seed: int) -> list[str]:
    shuffled = list(items)
    random.Random(int(seed)).shuffle(shuffled)
    return shuffled


def carve_person_holdout(
    train_samples: list[dict[str, Any]], seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic person-level 80/20 holdout of `train` people.

    Returns `(inner_fit, inner_val)`; no person appears in both sides.
    With fewer than 2 people, returns `(train_samples, [])`.
    """
    people = sorted({str(s["person_id"]) for s in train_samples})
    if len(people) < 2:
        return list(train_samples), []
    shuffled = _seeded_shuffle(people, seed)
    val_people = set(shuffled[: _holdout_count(len(people))])
    inner_fit = [s for s in train_samples if str(s["person_id"]) not in val_people]
    inner_val = [s for s in train_samples if str(s["person_id"]) in val_people]
    return inner_fit, inner_val


def carve_clip_holdout(
    train_samples: list[dict[str, Any]], seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic clip(video)-level ~80/20 holdout for a single train person.

    Returns `(inner_fit, inner_val)` clip-disjoint; with fewer than 2 clips
    returns `(train_samples, train_samples)` (fixed default, no real holdout).
    """
    clips = sorted({str(s["video_id"]) for s in train_samples})
    if len(clips) < 2:
        return list(train_samples), list(train_samples)
    shuffled = _seeded_shuffle(clips, seed)
    val_clips = set(shuffled[: _holdout_count(len(clips))])
    inner_fit = [s for s in train_samples if str(s["video_id"]) not in val_clips]
    inner_val = [s for s in train_samples if str(s["video_id"]) in val_clips]
    return inner_fit, inner_val


def determine_selection_split(
    samples: list[dict[str, Any]], seed: int = 42
) -> dict[str, Any]:
    """Protocol P3: decides what candidate selection is allowed to look at.

    Selection NEVER uses `test`, regardless of how many test labels exist:
    - `val` samples present -> `selected_on="val"`, fit on all `train`.
    - no `val`, `train` has >= 2 people -> deterministic person-level 80/20
      holdout carved from `train` (`selected_on="internal_train_holdout"`);
      candidates fit on the inner-fit people only so no person straddles.
    - no `val`, `train` has < 2 people -> deterministic clip-level inner
      holdout (`selected_on="single_train_person_no_holdout"`); never `test`.

    Returns a plan dict with `selected_on`, `selection_samples` (the samples
    selection metrics are computed on), `fit_samples`, `val_samples`,
    `train_samples`, `test_samples` (reporting only), and person/clip ids.
    """
    train_samples = [s for s in samples if s.get("split") == "train"]
    val_samples = [s for s in samples if s.get("split") == "val"]
    test_samples = [s for s in samples if s.get("split") == "test"]

    if val_samples:
        return {
            "selected_on": "val",
            "selection_samples": val_samples,
            "fit_samples": train_samples,
            "val_samples": val_samples,
            "train_samples": train_samples,
            "test_samples": test_samples,
            "selection_person_ids": sorted({str(s["person_id"]) for s in val_samples}),
            "selection_video_ids": sorted({str(s["video_id"]) for s in val_samples}),
            "fit_person_ids": sorted({str(s["person_id"]) for s in train_samples}),
            "internal_holdout_person_ids": [],
        }

    train_people = sorted({str(s["person_id"]) for s in train_samples})
    if len(train_people) >= 2:
        inner_fit, inner_val = carve_person_holdout(train_samples, seed=seed)
        return {
            "selected_on": "internal_train_holdout",
            "selection_samples": inner_val,
            "fit_samples": inner_fit,
            "val_samples": inner_val,
            "train_samples": train_samples,
            "test_samples": test_samples,
            "selection_person_ids": sorted({str(s["person_id"]) for s in inner_val}),
            "selection_video_ids": sorted({str(s["video_id"]) for s in inner_val}),
            "fit_person_ids": sorted({str(s["person_id"]) for s in inner_fit}),
            "internal_holdout_person_ids": sorted(
                {str(s["person_id"]) for s in inner_val}
            ),
        }

    inner_fit, inner_val = carve_clip_holdout(train_samples, seed=seed)
    return {
        "selected_on": "single_train_person_no_holdout",
        "selection_samples": inner_val,
        "fit_samples": inner_fit,
        "val_samples": inner_val,
        "train_samples": train_samples,
        "test_samples": test_samples,
        "selection_person_ids": sorted({str(s["person_id"]) for s in inner_val}),
        "selection_video_ids": sorted({str(s["video_id"]) for s in inner_val}),
        "fit_person_ids": sorted({str(s["person_id"]) for s in inner_fit}),
        "internal_holdout_person_ids": [],
    }


# Aliases (same deterministic P3 planner under the other natural names).
plan_selection_splits = determine_selection_split
choose_selection_split = determine_selection_split
select_selection_split = determine_selection_split


def decide_selected_on(
    val_count: int, train_people_count: int
) -> str:
    """Pure P3 mode decision from counts only (never considers `test`)."""
    if val_count > 0:
        return "val"
    if train_people_count >= 2:
        return "internal_train_holdout"
    return "single_train_person_no_holdout"


def _combined(metrics: dict[str, float]) -> float:
    return float(
        metrics.get("phase_accuracy", 0.0)
        + metrics.get("quality_f1", 0.0)
        + metrics.get("fault_f1", 0.0)
    )


def select_and_refit(
    train_all: list[dict[str, Any]],
    test_samples: list[dict[str, Any]],
    selection_plan: dict[str, Any],
    epochs: int,
    seed: int,
    device: torch.device | None = None,
    results: list[dict[str, Any]] | None = None,
    val_samples_count: int | None = None,
) -> dict[str, Any]:
    """Runs Protocol P3 budget-ladder candidate selection and full-train refit.

    Selection (`best_name`) uses ONLY `val_combined_score` on
    `selection_plan["selection_samples"]` at `budget == 1.0` — never `test`.

    Refit rule (Protocol P3):
    - `needs_refit = selected_on != "val" and len(fit_pool) < len(train_all)`
      (where `fit_pool = selection_plan["fit_samples"] or train_all`).
    - When `needs_refit` is True, a FRESH model of kind `best_name` is trained
      from scratch on 100% of `train_all` for both supervised fine-tuning and
      SSL pretraining (same `epochs` and `seed`). Its locked-test metrics
      (`phase_accuracy`, `rep_count_mae`, `quality_f1`, `fault_f1` and
      `per_exercise`) replace those on the selected `budget == 1.0` row of
      `results` (`refit_on_full_train=True`), while that row's `val_*` scores
      remain the pre-refit selection/holdout metrics. `selection["fit_samples"]`,
      `fit_person_ids`, `selection_person_ids`, and `internal_holdout_person_ids`
      continue to describe selection; `refit_fit_samples` and `refit_person_ids`
      describe the exported model's training pool, and `pre_refit_test_metrics`
      records the pre-refit winner's locked-test metrics.
    - When `needs_refit` is False, the budget-1.0 winner is exported unchanged,
      `refit_fit_samples` is `len(train_all)`, `refit_person_ids` is all train
      person IDs, and `pre_refit_test_metrics` is `None`.

    Downstream `selected_per_exercise`, `selected_per_tag`, and `best_model`
    (returned on CPU) all come from the exported `best_model`.
    """
    dev = device or torch.device("cpu")
    train_all = list(train_all or selection_plan.get("train_samples") or [])
    test_samples = list(test_samples or [])
    results = results if results is not None else []

    selected_on = str(selection_plan["selected_on"])
    selection_samples = list(selection_plan.get("selection_samples") or [])
    fit_pool = selection_plan.get("fit_samples") or train_all
    train_all_people = sorted({str(s["person_id"]) for s in train_all})

    test_loader = DataLoader(
        WindowDataset(test_samples), batch_size=min(32, len(test_samples)), shuffle=False
    )
    selection_loader = (
        DataLoader(
            WindowDataset(selection_samples),
            batch_size=min(32, len(selection_samples)),
            shuffle=False,
        )
        if selection_samples
        else None
    )

    def _contender_row(
        model_name: str, budget: float, model: MovementEncoder
    ) -> dict[str, Any]:
        """Locked-test metrics (reporting/promotion) + P3 selection metrics (`val_*`)."""
        test_metrics = evaluate_encoder(model, test_loader, device=dev)
        if selection_loader is not None:
            sel_metrics = evaluate_encoder(model, selection_loader, device=dev)
        else:  # pragma: no cover - selection_samples is non-empty whenever train is
            sel_metrics = {
                "phase_accuracy": 0.0,
                "quality_f1": 0.0,
                "fault_f1": 0.0,
                "rep_count_mae": 0.0,
            }
        row: dict[str, Any] = {
            "model": model_name,
            "label_budget": budget,
            **test_metrics,
            "val_phase_accuracy": float(sel_metrics["phase_accuracy"]),
            "val_quality_f1": float(sel_metrics["quality_f1"]),
            "val_fault_f1": float(sel_metrics["fault_f1"]),
            "val_combined_score": _combined(sel_metrics),
        }
        if budget == 1.0:
            row["per_exercise"] = evaluate_encoder_per_exercise(
                model, test_samples, device=dev
            )
        return row

    short_labels = {
        "baseline_2_supervised_tcn": "supervised_tcn",
        "candidate_3a_jepa_sigreg": "jepa_sigreg",
        "candidate_3b_mae": "mae",
    }
    best_score = -1.0
    best_model: MovementEncoder | None = None
    best_name = ""

    for budget in (1.0, 0.5, 0.25):
        n_keep = min(len(fit_pool), max(2, int(round(len(fit_pool) * budget))))
        train_sub = fit_pool[:n_keep]
        for model_kind in (
            "baseline_2_supervised_tcn",
            "candidate_3a_jepa_sigreg",
            "candidate_3b_mae",
        ):
            cand_model = fit_candidate(
                model_kind,
                train_sub,
                fit_pool,
                epochs=epochs,
                seed=seed,
                device=dev,
            )
            row = _contender_row(model_kind, budget, cand_model)
            results.append(row)
            print(
                f"[{short_labels[model_kind]} budget={budget}] "
                f"phase_acc={row['phase_accuracy']:.3f} fault_f1={row['fault_f1']:.3f} "
                f"val_combined={row['val_combined_score']:.3f}"
            )
            # Protocol P3: winner chosen on selection metrics only, never test.
            selection_combined = float(row.get("val_combined_score", 0.0))
            if budget == 1.0 and selection_combined > best_score:
                best_score = selection_combined
                best_model = cand_model
                best_name = model_kind

    assert best_model is not None

    needs_refit = selected_on != "val" and len(fit_pool) < len(train_all)
    if needs_refit:
        refit_model = fit_candidate(
            best_name,
            train_all,
            train_all,
            epochs=epochs,
            seed=seed,
            device=dev,
        )
        best_model = refit_model.to("cpu")
        eval_dev = torch.device("cpu")
        print(
            f"Refitting selected candidate '{best_name}' on 100% of train "
            f"({len(train_all)} windows, {len(train_all_people)} people) after "
            f"{selected_on} selection; val_* scores remain pre-refit holdout metrics."
        )
        refit_test_metrics = evaluate_encoder(best_model, test_loader, device=eval_dev)
        selected_per_exercise = evaluate_encoder_per_exercise(
            best_model, test_samples, device=eval_dev
        )

        target_row: dict[str, Any] | None = None
        for row in results:
            if row.get("model") != best_name:
                continue
            try:
                budget_val = float(row.get("label_budget", 0.0) or 0.0)
            except (TypeError, ValueError):
                budget_val = 0.0
            if budget_val == 1.0:
                target_row = row
                break

        pre_refit_test_metrics: dict[str, float] | None = None
        if target_row is not None:
            pre_refit_test_metrics = {
                k: float(target_row.get(k, 0.0) or 0.0)
                for k in ("phase_accuracy", "rep_count_mae", "quality_f1", "fault_f1")
            }
            pre_refit_test_metrics["combined_score"] = _combined(pre_refit_test_metrics)
            for k in ("phase_accuracy", "rep_count_mae", "quality_f1", "fault_f1"):
                target_row[k] = float(refit_test_metrics[k])
            if "per_exercise" in target_row:
                target_row["per_exercise"] = selected_per_exercise
            target_row["refit_on_full_train"] = True

        refit_meta = {
            "refit_on_full_train": True,
            "refit_fit_samples": len(train_all),
            "refit_person_ids": train_all_people,
            "pre_refit_test_metrics": pre_refit_test_metrics,
        }
    else:
        best_model = best_model.to("cpu")
        selected_per_exercise = next(
            (
                r.get("per_exercise", {})
                for r in results
                if r.get("model") == best_name and r.get("label_budget") == 1.0
            ),
            {},
        )
        refit_meta = {
            "refit_on_full_train": False,
            "refit_fit_samples": len(train_all),
            "refit_person_ids": train_all_people,
            "pre_refit_test_metrics": None,
        }

    # Locked-test per-tag slicing on the exported model only.
    selected_per_tag = evaluate_encoder_per_tag(
        best_model, test_samples, device=torch.device("cpu")
    )
    attach_selected_metrics_by_tag(results, best_name, selected_per_tag)

    selection = {
        "selected_on": selected_on,
        "selection_samples": len(selection_samples),
        "selection_person_ids": selection_plan.get("selection_person_ids", []),
        "selection_video_ids": selection_plan.get("selection_video_ids", []),
        "fit_samples": len(fit_pool),
        "fit_person_ids": selection_plan.get("fit_person_ids", []),
        "train_person_ids": sorted(
            set(selection_plan.get("fit_person_ids", []) or [])
            | set(refit_meta.get("refit_person_ids", []) or [])
            | set(train_all_people)
        ),
        "internal_holdout_person_ids": selection_plan.get(
            "internal_holdout_person_ids", []
        ),
        "train_samples": len(train_all),
        "val_samples": (
            int(val_samples_count)
            if val_samples_count is not None
            else len(selection_plan.get("val_samples") or [])
        ),
        "test_samples": len(test_samples),
        **refit_meta,
    }
    return {
        "best_model": best_model,
        "best_name": best_name,
        "best_score": best_score,
        "selected_on": selected_on,
        "results": results,
        "selection": selection,
        "selected_per_exercise": selected_per_exercise,
        "selected_per_tag": selected_per_tag,
    }


_ONNX_OUTPUT_ORDER = ["embedding", "phase_logits", "quality_logit", "joint_fault_logits"]


# --------------------------------------------------------------------------- #
# ADR-038 v2 Slice 2: single-parent `continue` (weight continuation)
# --------------------------------------------------------------------------- #


def _continue_fail(reason_code: str, message: str, details: dict[str, Any] | None = None) -> None:
    """Prints ONE compact JSON line on stderr, then exits non-zero (SystemExit)."""
    payload: dict[str, Any] = {"error": message, "reason_code": reason_code}
    if details is not None:
        payload["details"] = details
    sys.stdout.flush()
    print(json.dumps(payload, separators=(",", ":"), sort_keys=True), file=sys.stderr, flush=True)
    raise SystemExit(message)


def _resolve_parent_checkpoint(
    parent_run_dir: Path | None, parent_encoder: Path | None
) -> Path:
    if parent_encoder is not None:
        return Path(parent_encoder)
    if parent_run_dir is not None:
        run_dir = Path(parent_run_dir)
        for candidate in (
            run_dir / "artifacts" / "best_encoder.pt",
            run_dir / "best_encoder.pt",
        ):
            if candidate.is_file():
                return candidate
        return run_dir / "artifacts" / "best_encoder.pt"
    return Path("best_encoder.pt")


def _load_parent_state_dict(checkpoint: Path, run_id: str) -> dict[str, Any]:
    """Loads a parent checkpoint; any failure is `incompatible_parent_models`."""
    try:
        obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        try:
            obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except Exception as exc:
            _continue_fail(
                "incompatible_parent_models",
                f"Parent checkpoint {checkpoint} for run {run_id} could not be loaded: {exc}",
                {"parent_run_id": run_id, "checkpoint": str(checkpoint), "error_detail": str(exc)},
            )
    if not isinstance(obj, dict) or not obj or not all(
        isinstance(v, torch.Tensor) for v in obj.values()
    ):
        _continue_fail(
            "incompatible_parent_models",
            f"Parent checkpoint {checkpoint} for run {run_id} is not a MovementEncoder state_dict.",
            {"parent_run_id": run_id, "checkpoint": str(checkpoint)},
        )
    return obj


def _infer_parent_encoder_dims(state_dict: dict[str, Any], run_id: str, checkpoint: Path) -> dict[str, int]:
    try:
        w0 = state_dict["backbone.net.0.weight"]
        proj = state_dict["backbone.proj.weight"]
        fault_w = state_dict["fault_head.weight"]
        phase_w = state_dict["phase_head.weight"]
    except KeyError as exc:
        _continue_fail(
            "incompatible_parent_models",
            f"Parent checkpoint {checkpoint} for run {run_id} is not a MovementEncoder "
            f"state_dict (missing {exc}); cannot infer encoder dimensions.",
            {"parent_run_id": run_id, "checkpoint": str(checkpoint), "missing_key": str(exc)},
        )
    hidden_dim = int(w0.shape[0])
    in_channels = int(w0.shape[1])
    if (in_channels - 1) % 3 != 0:
        _continue_fail(
            "incompatible_parent_models",
            f"Parent checkpoint {checkpoint} for run {run_id} has backbone input "
            f"channels {in_channels}, expected 3*num_joints+1.",
            {"parent_run_id": run_id, "checkpoint": str(checkpoint), "in_channels": in_channels},
        )
    return {
        "num_joints": (in_channels - 1) // 3,
        "hidden_dim": hidden_dim,
        "embed_dim": int(proj.shape[0]),
        "num_phases": int(phase_w.shape[0]),
        "num_faults": int(fault_w.shape[0]),
    }


def _parent_report_best_row(report: dict[str, Any]) -> dict[str, Any] | None:
    results = report.get("results") if isinstance(report.get("results"), list) else []
    selected = report.get("selected_model")
    fallback: dict[str, Any] | None = None
    for row in results or []:
        if not isinstance(row, dict):
            continue
        if fallback is None:
            fallback = row
        if selected is not None and row.get("model") != selected:
            continue
        try:
            budget = float(row.get("label_budget", 0.0) or 0.0)
        except (TypeError, ValueError):
            budget = 0.0
        if budget == 1.0:
            return row
    if selected is not None:
        for row in results or []:
            if isinstance(row, dict) and row.get("model") == selected:
                return row
    return fallback


def _row_metrics(row: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(row, dict):
        return {"phase_accuracy": 0.0, "rep_count_mae": 0.0, "quality_f1": 0.0, "fault_f1": 0.0}
    def _f(key: str) -> float:
        try:
            return float(row.get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return {
        "phase_accuracy": _f("phase_accuracy"),
        "rep_count_mae": _f("rep_count_mae"),
        "quality_f1": _f("quality_f1"),
        "fault_f1": _f("fault_f1"),
    }


def _row_val_metrics(row: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(row, dict):
        return {"phase_accuracy": 0.0, "rep_count_mae": 0.0, "quality_f1": 0.0, "fault_f1": 0.0}
    def _f(key: str, alt: str) -> float:
        try:
            raw = row.get(key, row.get(alt, 0.0))
            return float(raw or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return {
        "phase_accuracy": _f("val_phase_accuracy", "phase_accuracy"),
        "rep_count_mae": _f("val_rep_count_mae", "rep_count_mae"),
        "quality_f1": _f("val_quality_f1", "quality_f1"),
        "fault_f1": _f("val_fault_f1", "fault_f1"),
    }


def load_parent_continue_context(
    parent_run_dir: Path | None, parent_encoder: Path | None
) -> dict[str, Any]:
    """Resolves + reads the single-parent `continue` context (ADR-038 Slice 2).

    Resolves the checkpoint (`parent_encoder` override, else
    `<parent-run-dir>/artifacts/best_encoder.pt`, else
    `<parent-run-dir>/best_encoder.pt`), failing cleanly with one-line
    stderr JSON `{"error": ..., "reason_code": "incompatible_parent_models", ...}`
    when the checkpoint is missing or invalid. Reads the parent
    `benchmark_report.json` (when present) for lineage: `parent_run_id`
    (folder name fallback), `parent_selected_model`, inherited epochs
    (`parent_epochs + parent_inherited_epochs`, where the parent's own
    epochs come from `report["epochs"]` / `selection.epochs` /
    `selection.train_epochs` / `#results` budget-1.0 row fallback and its
    inherited epochs from `report["inherited_epochs"]` /
    `selection.inherited_epochs`), the union of recorded train people
    (`selection.refit_person_ids`, `selection.train_person_ids`,
    `selection.fit_person_ids`, `label_summary.train_person_ids`), and
    the parent's recorded best-budget-1.0 `val_*`/`test` metrics.
    Returns the context dict (including the loaded `state_dict`, inferred
    encoder `dims`, resolved `checkpoint_path`, and the raw `report`).
    """
    checkpoint = _resolve_parent_checkpoint(parent_run_dir, parent_encoder)
    if parent_run_dir is not None:
        run_dir = Path(parent_run_dir)
        run_id_candidates = [run_dir.name]
        if run_dir.name == "artifacts" and run_dir.parent.name:
            run_id_candidates.append(run_dir.parent.name)
        parent_run_id = run_id_candidates[-1] if len(run_id_candidates) > 1 else run_id_candidates[0]
    elif checkpoint.parent.name == "artifacts":
        parent_run_id = checkpoint.parent.parent.name or checkpoint.stem
    else:
        parent_run_id = checkpoint.stem or "parent"
    if not parent_run_id:
        parent_run_id = "parent"

    report: dict[str, Any] = {}
    if parent_run_dir is not None:
        run_dir = Path(parent_run_dir)
        for candidate in (
            run_dir / "artifacts" / "benchmark_report.json",
            run_dir / "benchmark_report.json",
        ):
            if candidate.is_file():
                try:
                    doc = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    doc = {}
                if isinstance(doc, dict):
                    report = doc
                break

    report_run_id = report.get("run_id")
    if isinstance(report_run_id, str) and report_run_id.strip():
        parent_run_id = report_run_id.strip()
    elif isinstance(report.get("parent_run_id"), str) and str(report["parent_run_id"]).strip():
        parent_run_id = str(report["parent_run_id"]).strip()

    if not checkpoint.is_file():
        _continue_fail(
            "incompatible_parent_models",
            f"Parent checkpoint not found for run {parent_run_id}: {checkpoint}. "
            "Pass --parent-run-dir pointing at a completed run (with artifacts/best_encoder.pt) "
            "or --parent-encoder with an explicit checkpoint path.",
            {
                "parent_run_id": parent_run_id,
                "checkpoint": str(checkpoint),
                "parent_run_dir": str(parent_run_dir) if parent_run_dir is not None else None,
            },
        )

    state_dict = _load_parent_state_dict(checkpoint, parent_run_id)
    dims = _infer_parent_encoder_dims(state_dict, parent_run_id, checkpoint)

    selection = report.get("selection") if isinstance(report.get("selection"), dict) else {}
    label_summary = report.get("label_summary") if isinstance(report.get("label_summary"), dict) else {}
    parent_selected_model = report.get("selected_model")
    if not isinstance(parent_selected_model, str) or not parent_selected_model.strip():
        parent_selected_model = None

    def _int_or_zero(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    parent_epochs = 0
    for source in (report, selection):
        for key in ("epochs", "parent_epochs", "train_epochs"):
            if source.get(key) is not None:
                parent_epochs = _int_or_zero(source.get(key))
                break
        if parent_epochs:
            break
    parent_inherited = 0
    for source in (report, selection):
        for key in ("inherited_epochs", "parent_inherited_epochs", "inherited_epochs_total"):
            if source.get(key) is not None:
                parent_inherited = _int_or_zero(source.get(key))
                break
        if parent_inherited:
            break
    best_row = _parent_report_best_row(report)
    inherited_epochs_total = parent_epochs + parent_inherited

    parent_train_people: set[str] = set()
    for source, keys in (
        (selection, ("refit_person_ids", "train_person_ids", "fit_person_ids")),
        (label_summary, ("train_person_ids",)),
        (report, ("train_person_ids",)),
    ):
        for key in keys:
            vals = source.get(key)
            if isinstance(vals, list):
                parent_train_people.update(str(v) for v in vals if str(v).strip())

    parent_val_metrics = _row_val_metrics(best_row)
    parent_test_metrics = _row_metrics(best_row)
    recorded_val_combined = None
    if isinstance(best_row, dict) and best_row.get("val_combined_score") is not None:
        try:
            recorded_val_combined = float(best_row["val_combined_score"])
        except (TypeError, ValueError):
            recorded_val_combined = None
    if recorded_val_combined is not None:
        parent_val_metrics_out = {**parent_val_metrics, "combined_score": float(recorded_val_combined)}
    else:
        parent_val_metrics_out = {**parent_val_metrics, "combined_score": float(_combined(parent_val_metrics))}
    parent_test_metrics_out = {**parent_test_metrics, "combined_score": float(_combined(parent_test_metrics))}

    return {
        "parent_run_id": parent_run_id,
        "parent_run_dir": Path(parent_run_dir) if parent_run_dir is not None else None,
        "checkpoint_path": checkpoint,
        "state_dict": state_dict,
        "dims": dims,
        "report": report,
        "parent_selected_model": parent_selected_model,
        "parent_epochs": int(parent_epochs),
        "parent_inherited_epochs": int(parent_inherited),
        "inherited_epochs_total": int(inherited_epochs_total),
        "parent_train_person_ids": sorted(parent_train_people),
        "parent_val_metrics": parent_val_metrics_out,
        "parent_test_metrics": parent_test_metrics_out,
    }


def _build_parent_encoder(ctx: dict[str, Any], device: torch.device) -> MovementEncoder:
    """Builds a `MovementEncoder` from the parent context (strict loadDict)."""
    dims = ctx["dims"]
    model = MovementEncoder(
        num_joints=int(dims["num_joints"]),
        hidden_dim=int(dims["hidden_dim"]),
        embed_dim=int(dims["embed_dim"]),
    )
    try:
        model.load_state_dict(ctx["state_dict"], strict=True)
    except (RuntimeError, KeyError, ValueError) as exc:
        _continue_fail(
            "incompatible_parent_models",
            f"Parent checkpoint {ctx['checkpoint_path']} for run {ctx['parent_run_id']} "
            f"does not match the inferred MovementEncoder architecture: {exc}",
            {
                "parent_run_id": ctx["parent_run_id"],
                "checkpoint": str(ctx["checkpoint_path"]),
                "dims": dims,
                "error_detail": str(exc),
            },
        )
    model.to(device)
    return model


def _validate_continue_untouched_val(
    val_samples: list[dict[str, Any]], ctx: dict[str, Any]
) -> None:
    """Zero-val / parent-train-overlap guard (before any fit or test eval)."""
    val_people = sorted({str(s["person_id"]) for s in val_samples or [] if s.get("person_id") is not None})
    parent_people = sorted(ctx.get("parent_train_person_ids") or [])
    overlap = sorted(set(val_people) & set(parent_people))
    if not val_samples:
        _continue_fail(
            "validation_required_for_lineage",
            "Strategy 'continue' requires a non-empty untouched val split for "
            "candidate selection; the current index has no val samples. Assign "
            "val people (person-level splits) from people no parent trained on, "
            "then retry. No locked-test evaluations were consumed.",
            {
                "strategy": "continue",
                "parent_run_id": ctx.get("parent_run_id"),
                "val_samples": 0,
                "val_person_ids": val_people,
                "parent_train_person_ids": parent_people,
                "inherited_train_person_ids": parent_people,
                "overlapping_person_ids": overlap,
                "test_evaluations_consumed": 0,
            },
        )
    if overlap:
        _continue_fail(
            "validation_required_for_lineage",
            "Validation person(s) "
            f"{overlap} were already trained on by the parent run and cannot pose "
            "as an untouched holdout for strategy 'continue'. No locked-test "
            "evaluations were consumed.",
            {
                "strategy": "continue",
                "parent_run_id": ctx.get("parent_run_id"),
                "val_person_ids": val_people,
                "parent_train_person_ids": parent_people,
                "inherited_train_person_ids": parent_people,
                "overlapping_person_ids": overlap,
                "person_ids": overlap,
                "test_evaluations_consumed": 0,
            },
        )


def _eval_split_metrics(model: MovementEncoder, samples: list[dict[str, Any]], device: torch.device) -> dict[str, float]:
    if not samples:
        return {"phase_accuracy": 0.0, "rep_count_mae": 0.0, "quality_f1": 0.0, "fault_f1": 0.0}
    loader = DataLoader(WindowDataset(samples), batch_size=min(32, len(samples)), shuffle=False)
    return evaluate_encoder(model, loader, device=device)


def _continue_parent_comparisons(
    ctx: dict[str, Any],
    parent_model: MovementEncoder,
    val_samples: list[dict[str, Any]],
    test_samples: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    p_val = _eval_split_metrics(parent_model, val_samples, device)
    p_test = _eval_split_metrics(parent_model, test_samples, device)
    return [
        {
            "parent_run_id": ctx["parent_run_id"],
            "parent_dir": str(ctx["parent_run_dir"]) if ctx.get("parent_run_dir") is not None else None,
            "selected_model": ctx.get("parent_selected_model"),
            "val": {**p_val, "combined_score": float(_combined(p_val))},
            "test": {**p_test, "combined_score": float(_combined(p_test))},
            "val_combined_score": float(_combined(p_val)),
            "recorded_val_metrics": ctx.get("parent_val_metrics"),
            "recorded_test_metrics": ctx.get("parent_test_metrics"),
        }
    ]


def run_continue_training(
    *,
    ctx: dict[str, Any],
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    test_samples: list[dict[str, Any]],
    epochs: int,
    seed: int,
    device: torch.device,
    results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Trains ONE continued model from the loaded parent weights.

    Selection is strictly on untouched `val` (`selected_on="val"`): the
    continued model is fine-tuned from the parent `state_dict` on `train`
    (warm start; fresh optimizer — `optimizer_resume=False`,
    `weight_init_from_parent=True`), then evaluated on val. The single
    val-selected continued model is evaluated ONCE on locked `test`
    (plus parent val/test metrics recomputed on identical current splits
    for a fair `parent_comparisons` entry). Never uses
    `internal_train_holdout` / `single_train_person_no_holdout`.
    """
    dev = device or torch.device("cpu")
    results = results if results is not None else []

    # Parent model on identical current splits (fair comparison) + a pristine
    # pre-training snapshot proving the warm start came from the parent.
    parent_model = _build_parent_encoder(ctx, dev)
    parent_comparisons = _continue_parent_comparisons(ctx, parent_model, val_samples, test_samples, dev)
    parent_initial_state = {k: v.detach().cpu().clone() for k, v in parent_model.state_dict().items()}

    # Warm-start continued training from the loaded parent weights.
    continued = _build_parent_encoder(ctx, dev)
    torch.manual_seed(int(seed))
    train_loader = DataLoader(
        WindowDataset(list(train_samples)),
        batch_size=min(16, len(train_samples)),
        shuffle=True,
        drop_last=(len(train_samples) > 16 and len(train_samples) % 16 == 1),
    )
    train_supervised(continued, train_loader, epochs=int(epochs), device=dev)
    continued = continued.to("cpu")
    continued.eval()

    val_metrics = _eval_split_metrics(continued, val_samples, torch.device("cpu"))
    test_metrics = _eval_split_metrics(continued, test_samples, torch.device("cpu"))
    per_exercise = evaluate_encoder_per_exercise(continued, test_samples, device=torch.device("cpu"))
    per_tag = evaluate_encoder_per_tag(continued, test_samples, device=torch.device("cpu"))

    selected_model = str(ctx.get("parent_selected_model") or "parent_continued")
    row: dict[str, Any] = {
        "model": selected_model,
        "label_budget": 1.0,
        **test_metrics,
        "val_phase_accuracy": float(val_metrics["phase_accuracy"]),
        "val_quality_f1": float(val_metrics["quality_f1"]),
        "val_fault_f1": float(val_metrics["fault_f1"]),
        "val_combined_score": float(_combined(val_metrics)),
        "per_exercise": per_exercise,
        "metrics_by_tag": per_tag,
        "strategy": "continue",
        "parent_run_id": ctx["parent_run_id"],
    }
    results.append(row)
    attach_selected_metrics_by_tag(results, selected_model, per_tag)

    train_people = sorted({str(s["person_id"]) for s in train_samples})
    val_people = sorted({str(s["person_id"]) for s in val_samples})
    selection = {
        "selected_on": "val",
        "strategy": "continue",
        "selection_samples": len(val_samples),
        "selection_person_ids": val_people,
        "selection_video_ids": sorted({str(s["video_id"]) for s in val_samples}),
        "fit_samples": len(train_samples),
        "fit_person_ids": train_people,
        "train_person_ids": train_people,
        "internal_holdout_person_ids": [],
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "refit_on_full_train": False,
        "refit_fit_samples": len(train_samples),
        "refit_person_ids": train_people,
        "pre_refit_test_metrics": None,
        "parent_run_id": ctx["parent_run_id"],
        "parent_train_person_ids": list(ctx.get("parent_train_person_ids") or []),
        "optimizer_resume": False,
        "weight_init_from_parent": True,
    }
    return {
        "best_model": continued,
        "best_name": selected_model,
        "best_score": float(_combined(val_metrics)),
        "selected_on": "val",
        "results": results,
        "selection": selection,
        "selected_per_exercise": per_exercise,
        "selected_per_tag": per_tag,
        "parent_comparisons": parent_comparisons,
        "parent_initial_state": parent_initial_state,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }



def evaluate_onnx_samples(
    samples: list[dict[str, Any]], session: ort.InferenceSession
) -> dict[str, float]:
    """Evaluates an exported ONNX bundle on pre-bridged samples (masked fault F1)."""
    if not samples:
        return {
            "phase_accuracy": 0.0,
            "rep_count_mae": 0.0,
            "quality_f1": 0.0,
            "fault_f1": 0.0,
            "combined_score": 0.0,
        }
    try:
        out_names = [o.name for o in session.get_outputs()]
    except Exception:  # pragma: no cover
        out_names = []
    phase_preds, phase_true = [], []
    qual_preds, qual_true = [], []
    fault_preds, fault_true, fault_masks = [], [], []
    for s in samples:
        window = s["window"]
        feeds = {
            "coords": np.asarray([window["coords"]], dtype=np.float32),
            "visibility": np.asarray([window["visibility"]], dtype=np.float32),
            "torso_angle": np.asarray(
                [window.get("torso_angle_rad", window.get("torso_angle"))], dtype=np.float32
            ),
        }
        outs = session.run(None, feeds)
        by_name = dict(zip(out_names, outs)) if out_names else {}

        def pick(canonical: str, idx: int) -> np.ndarray:
            tensor = by_name.get(canonical)
            if tensor is None:
                tensor = outs[idx]
            return np.asarray(tensor, dtype=np.float32).reshape(-1)

        phase_logits = pick("phase_logits", 1)
        quality_logit = pick("quality_logit", 2)
        fault_logits = pick("joint_fault_logits", 3)
        phase_preds.append(int(np.argmax(phase_logits)))
        phase_true.append(int(s["phase"]))
        qual_preds.append(1 if float(1.0 / (1.0 + np.exp(-quality_logit[0]))) >= 0.5 else 0)
        qual_true.append(int(s["quality_good"]))
        fault_preds.append((1.0 / (1.0 + np.exp(-fault_logits)) >= 0.5).astype(int))
        fault_true.append(np.asarray(s["fault"], dtype=int))
        fault_masks.append(
            np.asarray(s.get("fault_mask", [1.0] * len(s["fault"])), dtype=np.float32)
        )

    pp = np.asarray(phase_preds)
    pt = np.asarray(phase_true)
    qp = np.asarray(qual_preds)
    qt = np.asarray(qual_true)
    fp = np.concatenate(fault_preds).reshape(-1)
    ft = np.concatenate(fault_true).reshape(-1)
    fm = np.concatenate(fault_masks).reshape(-1) > 0.5
    fault_f1 = _binary_f1(fp[fm], ft[fm]) if fm.any() else 0.0
    metrics = {
        "phase_accuracy": float((pp == pt).mean()),
        "rep_count_mae": float(
            abs(int((pp == 2).sum()) - int((pt == 2).sum())) / max(len(pt) / 4.0, 1.0)
        ),
        "quality_f1": _binary_f1(qp, qt),
        "fault_f1": float(fault_f1),
    }
    metrics["combined_score"] = _combined(metrics)
    return metrics


def validate_eval_split(split: str) -> str:
    """Rejects `"train"` (and anything but `val`/`test`) for evaluation-only mode."""
    normalized = str(split or "").strip().lower()
    if normalized not in ("val", "test"):
        raise ValueError(
            f"--split must be 'val' or 'test' for evaluation, got {split!r}; "
            "'train' is never a valid evaluation split (Protocol P3)."
        )
    return normalized


def validate_fault_supervision_preflight(
    samples: list[dict[str, Any]],
    label_summary: dict[str, Any] | None,
    config: dict[str, Any] | None,
    rubrics_dir: Path | None = None,
) -> dict[str, Any]:
    """Pre-flight guardrail on fault supervision before test evaluation or training.

    Fails (`SystemExit` non-zero + one compact single-line JSON object on
    `sys.stderr` with `error`, `reason_code="fault_supervision_guardrail"`,
    and `details`) when ANY of:
    1. `label_summary["unmapped_fault_ids"]` is non-empty and
       `config["allow_unmapped_faults"]` is not `True`.
    2. `train` has `needs_work_with_yes > 0` and `pos_masked == 0` (zero positive
       supervised joint targets) and `config["allow_zero_fault_supervision"]`
       is not `True`.
    3. `test` has `needs_work_with_yes > 0` and `pos_masked == 0` and
       `config["allow_zero_fault_supervision"]` is not `True`.

    When a triggered condition IS allowed via its config flag, prints a loud
    `WARNING: ...` line to `sys.stderr` and records it in the returned stats
    dict under `"warnings"`. The returned dict also carries `"splits"` (per-split
    stats from `dataset.fault_target_stats`) and `"unmapped_fault_ids"`.
    """
    config = config or {}
    label_summary = label_summary or {}
    unmapped = sorted(
        {str(x) for x in (label_summary.get("unmapped_fault_ids") or []) if str(x).strip()}
    )
    split_stats = fault_target_stats(samples, rubrics_dir=rubrics_dir)
    allow_unmapped = bool(config.get("allow_unmapped_faults", False))
    allow_zero = bool(config.get("allow_zero_fault_supervision", False))

    warnings: list[str] = []
    failures: list[str] = []
    failure_msgs: list[str] = []

    sample_tokens: list[tuple[dict[str, Any], list[str]]] = []
    flags_cache: dict[str, dict[str, bool]] = {}
    for s in samples or []:
        if not isinstance(s, dict):
            continue
        lbl = s.get("label") if isinstance(s.get("label"), dict) else (
            s if ("fault_verdicts" in s or "quality" in s) else None
        )
        ex_id = str(s.get("exercise_id") or (lbl or {}).get("exercise_id") or "") or None
        toks = (
            _effective_positive_fault_tokens(
                lbl,
                exercise_id=ex_id,
                rubrics_dir=rubrics_dir,
                flags_cache=flags_cache,
            )
            if lbl is not None
            else []
        )
        sample_tokens.append((s, toks))

    offending_fault_ids: set[str] = set()
    offending_exercises: set[str] = set()

    if unmapped:
        if not allow_unmapped:
            failures.append("unmapped_fault_ids")
            failure_msgs.append(f"unmapped fault IDs {unmapped}")
            offending_fault_ids.update(unmapped)
            unmapped_set = set(unmapped)
            for s, toks in sample_tokens:
                if unmapped_set.intersection(toks):
                    lbl = s.get("label") if isinstance(s.get("label"), dict) else s
                    ex = s.get("exercise_id") or (lbl or {}).get("exercise_id")
                    if ex:
                        offending_exercises.add(str(ex))
        else:
            warnings.append(
                f"WARNING: allow_unmapped_faults=True override — unmapped fault IDs {unmapped} "
                "have effective 'yes' labels but contribute zero joint targets."
            )

    zero_splits: list[str] = []
    for split in ("train", "test"):
        st = split_stats.get(split) or {}
        nw_yes = int(st.get("needs_work_with_yes", 0) or 0)
        pos_masked = float(st.get("pos_masked", 0.0) or 0.0)
        if nw_yes > 0 and pos_masked == 0:
            zero_splits.append(split)
            if not allow_zero:
                failures.append(f"{split}_zero_fault_supervision")
                failure_msgs.append(
                    f"split '{split}' has needs_work_with_yes={nw_yes} needs_work window "
                    f"samples with effective 'yes' faults but pos_masked=0 positive "
                    f"supervised joint targets (pos_masked_samples=0)"
                )
            else:
                warnings.append(
                    f"WARNING: allow_zero_fault_supervision=True override — split '{split}' "
                    f"has needs_work_with_yes={nw_yes} but pos_masked=0 "
                    f"(pos_masked_samples={st.get('pos_masked_samples', 0)}); fault supervision "
                    "has zero positive targets on this split."
                )

    for s, toks in sample_tokens:
        sp = str(s.get("split") or "").strip().lower()
        if sp in zero_splits and toks:
            lbl = s.get("label") if isinstance(s.get("label"), dict) else (
                s if ("fault_verdicts" in s or "quality" in s) else None
            )
            is_nw = (
                label_quality(lbl) == "needs_work"
                if lbl is not None
                else int(s.get("quality_good", 1)) == 0
            )
            if is_nw:
                offending_fault_ids.update(toks)
                ex = s.get("exercise_id") or (lbl or {}).get("exercise_id")
                if ex:
                    offending_exercises.add(str(ex))

    for w in warnings:
        print(w, file=sys.stderr, flush=True)

    if failures:
        if not offending_exercises:
            offending_exercises.update(
                str(s["exercise_id"]) for s in samples or []
                if isinstance(s, dict) and s.get("exercise_id")
            )
        msg = "Fault supervision guardrail failed: " + "; ".join(failure_msgs) + "."
        overrides = []
        if "unmapped_fault_ids" in failures:
            overrides.append("allow_unmapped_faults")
        if any(f.endswith("_zero_fault_supervision") for f in failures):
            overrides.append("allow_zero_fault_supervision")
        short_exit = (
            f"{msg} Fix rubric target_joints / labels, or explicitly set "
            f"{', '.join(overrides)} in method config (override not recommended). "
            "See single-line JSON on stderr (reason_code=fault_supervision_guardrail)."
        )
        payload = {
            "error": msg,
            "reason_code": "fault_supervision_guardrail",
            "details": {
                "failures": failures,
                "unmapped_fault_ids": unmapped,
                "offending_fault_ids": sorted(offending_fault_ids),
                "offending_exercises": sorted(offending_exercises),
                "zero_supervision_splits": zero_splits,
                "splits": split_stats,
                "allow_unmapped_faults": allow_unmapped,
                "allow_zero_fault_supervision": allow_zero,
                "warnings": warnings,
            },
        }
        sys.stdout.flush()
        print(
            json.dumps(payload, separators=(",", ":"), sort_keys=True),
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(short_exit)

    return {
        "ok": True,
        "reason_code": "fault_supervision_guardrail",
        "allow_unmapped_faults": allow_unmapped,
        "allow_zero_fault_supervision": allow_zero,
        "unmapped_fault_ids": unmapped,
        "splits": split_stats,
        "warnings": warnings,
    }


def run_eval_only_bundle(
    bundle_dir: Path,
    index_path: Path,
    rubrics_dir: Path | None = None,
    out_dir: Path | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """`--eval-only-bundle` mode: evaluates an exported ONNX bundle without retraining.

    Loads `<bundle_dir>/movement_encoder.onnx` via onnxruntime, builds windows
    via Rust `bridge.build_window` (through `load_samples_with_summary`), and
    writes `eval_report.json` into `out_dir`.
    """
    # Validate before touching disk so `--split train` fails fast and cleanly.
    split = validate_eval_split(split)
    bundle_dir = Path(bundle_dir)
    onnx_path = bundle_dir / "movement_encoder.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing exported judging model: {onnx_path}")
    out_dir = Path(out_dir) if out_dir is not None else bundle_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    samples, _label_summary = load_samples_with_summary(
        Path(index_path), rubrics_dir=rubrics_dir
    )
    eval_samples = [s for s in samples if s.get("split") == split]
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    metrics = evaluate_onnx_samples(eval_samples, session)
    report: dict[str, Any] = {
        "split": split,
        "bundle_dir": str(bundle_dir),
        "num_samples": len(eval_samples),
        "samples": len(eval_samples),
        "bridge_version": bridge.bridge_version(),
        **metrics,
    }
    split_fault_stats = fault_target_stats(samples, rubrics_dir=rubrics_dir).get(split, {})
    report["fault_supervision_stats"] = split_fault_stats
    if (
        int(split_fault_stats.get("needs_work_with_yes", 0) or 0) > 0
        and float(split_fault_stats.get("pos_masked", 0.0) or 0.0) == 0.0
    ):
        warning = (
            f"Split '{split}' has "
            f"needs_work_with_yes={split_fault_stats['needs_work_with_yes']} needs_work window "
            f"samples with effective 'yes' fault tokens but pos_masked=0 positive supervised "
            "joint targets; masked fault_f1 on this split is degenerate (check rubric "
            "target_joints and unmapped fault IDs)."
        )
        report["fault_supervision_warning"] = warning
        print(f"WARNING: {warning}", file=sys.stderr, flush=True)
    (out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


# Shorter alias matching the CLI flag spelling.
run_eval_only = run_eval_only_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="3-way + MAE benchmark on real local person-level splits")
    parser.add_argument(
        "--index-path",
        type=Path,
        default=TRAINING_DIR.parent / "workbench_data" / "project_index.json",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=TRAINING_DIR / "artifacts",
        help="Artifacts output directory (fallback when --out-dir is not given).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory; alias of --artifacts-dir and takes precedence when given.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional method config JSON object path (default: {}); 'seed'/'epochs' keys override CLI defaults.",
    )
    parser.add_argument(
        "--eval-only-bundle",
        type=Path,
        default=None,
        dest="eval_only_bundle",
        help="Evaluate an exported bundle directory (movement_encoder.onnx) without retraining; writes eval_report.json.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("val", "test"),
        help="Split for --eval-only-bundle mode ('val' or 'test'; 'train' is rejected).",
    )
    parser.add_argument(
        "--rubrics-dir",
        type=Path,
        default=None,
        help="Directory of rubric JSON files for auto_label_enabled checks (defaults to repo rubrics/).",
    )
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        default=None,
        help="Optional profiles snapshot dir (accepted for uniform --rubrics-dir/--profiles-dir argv from Rust).",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Training accelerator (defaults to auto: CUDA -> MPS -> CPU).",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run accelerator self-test (f32 matmul + backward and MovementEncoder forward+backward), print JSON result, and exit without training.",
    )
    parser.add_argument(
        "--selftest-device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Device for --selftest (default: auto -> cuda -> mps -> cpu).",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="from_scratch",
        choices=["from_scratch", "continue"],
        help="Training strategy (ADR-038 Slice 2): 'from_scratch' (default, unchanged) or single-parent 'continue' (warm start from --parent-run-dir).",
    )
    parser.add_argument(
        "--parent-run-dir",
        type=Path,
        default=None,
        help="Parent run directory for --strategy continue (requires artifacts/best_encoder.pt).",
    )
    parser.add_argument(
        "--parent-encoder",
        type=Path,
        default=None,
        help="Explicit parent checkpoint path; overrides <parent-run-dir>/artifacts/best_encoder.pt.",
    )
    parser.add_argument(
        "--line-id",
        type=str,
        default=None,
        help="Experiment line id recorded in benchmark_report.json (ADR-038).",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Training session id recorded in benchmark_report.json (ADR-038).",
    )
    return parser


def main() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    args = build_parser().parse_args()
    if args.selftest:
        result = run_device_selftest(args.selftest_device)
        print(json.dumps(result))
        sys.stdout.flush()
        return
    # `--out-dir` is an alias/fallback of `--artifacts-dir`; --out-dir wins.
    out_dir: Path = args.out_dir or args.artifacts_dir
    config = load_method_config(args.config)
    seed = int(config.get("seed", args.seed))
    epochs = int(config.get("epochs", args.epochs))

    if args.eval_only_bundle is not None:
        try:
            validate_eval_split(args.split)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        report = run_eval_only_bundle(
            args.eval_only_bundle,
            args.index_path,
            rubrics_dir=args.rubrics_dir,
            out_dir=out_dir,
            split=args.split,
        )
        print(
            f"Eval-only bundle split={report['split']} samples={report['num_samples']} "
            f"combined_score={report['combined_score']:.3f} -> {out_dir / 'eval_report.json'}"
        )
        return

    # Apple Metal fallback stays enabled by default (visible warning on fallback).
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    device = select_device(args.device)
    if device.type == "cuda":
        print(f"Using GPU device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"Using device: {device}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    samples, label_summary = load_samples_with_summary(
        args.index_path, rubrics_dir=args.rubrics_dir
    )
    print(
        f"Labels used: {label_summary['used_for_training']}/{label_summary['total_in_index']} "
        f"(skipped proposed={label_summary['skipped_proposed']}, "
        f"disputed={label_summary['skipped_disputed']}, "
        f"test_gold_only={label_summary['test_split_used_gold_only']})"
    )
    split_summary = verify_no_person_leakage(samples)
    print(f"Split health verified (0 leakage): {split_summary['unique_people']} unique people")
    # Fail-fast fault supervision guardrail BEFORE any locked-test evaluation or training.
    guardrail_stats = validate_fault_supervision_preflight(
        samples, label_summary, config, rubrics_dir=args.rubrics_dir
    )

    strategy = str(getattr(args, "strategy", "from_scratch") or "from_scratch")
    line_id = getattr(args, "line_id", None)
    session_id = getattr(args, "session_id", None)
    parent_ctx: dict[str, Any] | None = None
    val_all = [s for s in samples if s["split"] == "val"]
    if strategy == "continue":
        parent_run_dir = getattr(args, "parent_run_dir", None)
        parent_encoder = getattr(args, "parent_encoder", None)
        if parent_run_dir is None and parent_encoder is None:
            _continue_fail(
                "incompatible_parent_models",
                "Strategy 'continue' requires --parent-run-dir (or --parent-encoder) "
                "pointing at a completed parent run with artifacts/best_encoder.pt.",
                {"strategy": "continue", "parent_run_dir": None, "parent_encoder": None},
            )
        parent_ctx = load_parent_continue_context(parent_run_dir, parent_encoder)
        # Untouched-val + lineage person-leakage guardrail: BEFORE any model
        # fit and BEFORE any locked-test evaluation (0 fits, 0 test evals on fail).
        _validate_continue_untouched_val(val_all, parent_ctx)

    train_all = [s for s in samples if s["split"] == "train"]
    test_samples = [s for s in samples if s["split"] == "test"]
    if len(train_all) < 2 or len(test_samples) < 1:
        raise SystemExit(
            f"Need labeled recordings in both train (>=2 windows, got {len(train_all)}) "
            f"and test (>=1 window, got {len(test_samples)}) splits. "
            "Import recordings from multiple people and click Auto-Assign Splits."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    parent_comparisons: list[dict[str, Any]] = []

    if strategy == "continue":
        assert parent_ctx is not None
        print(
            f"Continue (ADR-038 Slice 2): parent_run_id={parent_ctx['parent_run_id']} "
            f"checkpoint={parent_ctx['checkpoint_path']} "
            f"inherited_epochs={parent_ctx['inherited_epochs_total']} "
            f"val_samples={len(val_all)} (selection strictly on untouched val)"
        )
        outcome = run_continue_training(
            ctx=parent_ctx,
            train_samples=train_all,
            val_samples=val_all,
            test_samples=test_samples,
            epochs=epochs,
            seed=seed,
            device=device,
            results=results,
        )
        best_model = outcome["best_model"]
        best_name = outcome["best_name"]
        selected_on = outcome["selected_on"]
        results = outcome["results"]
        selected_per_exercise = outcome["selected_per_exercise"]
        selected_per_tag = outcome["selected_per_tag"]
        selection_report = outcome["selection"]
        parent_comparisons = outcome["parent_comparisons"]
    else:
        # Protocol P3: selection is fixed BEFORE any locked-test evaluation and
        # NEVER touches `test` (see `determine_selection_split`).
        selection_plan = determine_selection_split(samples, seed=seed)
        selected_on = selection_plan["selected_on"]
        selection_samples = selection_plan["selection_samples"]
        fit_pool = selection_plan["fit_samples"] or train_all
        print(
            f"Selection (Protocol P3): selected_on={selected_on} "
            f"selection_samples={len(selection_samples)} fit_samples={len(fit_pool)} "
            f"test_samples={len(test_samples)} (test used only for locked reporting)"
        )

        # Baseline 1: Compiled Rust Angle Rules (locked-test reporting + val_* on selection split)
        b1 = evaluate_rust_baseline(test_samples)
        if selection_samples:
            b1_sel = evaluate_rust_baseline(selection_samples)
            b1["val_phase_accuracy"] = float(b1_sel["phase_accuracy"])
            b1["val_quality_f1"] = float(b1_sel["quality_f1"])
            b1["val_fault_f1"] = float(b1_sel["fault_f1"])
            b1["val_combined_score"] = _combined(b1_sel)
        else:  # pragma: no cover
            b1["val_phase_accuracy"] = 0.0
            b1["val_quality_f1"] = 0.0
            b1["val_fault_f1"] = 0.0
            b1["val_combined_score"] = 0.0
        results.append(b1)
        print(f"[baseline_1_rust_angle_rules] phase_acc={b1['phase_accuracy']:.3f} quality_f1={b1['quality_f1']:.3f}")

        outcome = select_and_refit(
            train_all=train_all,
            test_samples=test_samples,
            selection_plan=selection_plan,
            epochs=epochs,
            seed=seed,
            device=device,
            results=results,
            val_samples_count=len(val_all),
        )
        best_model = outcome["best_model"]
        best_name = outcome["best_name"]
        selected_on = outcome["selected_on"]
        results = outcome["results"]
        selected_per_exercise = outcome["selected_per_exercise"]
        selected_per_tag = outcome["selected_per_tag"]
        selection_report = outcome["selection"]

    torch.save(best_model.state_dict(), out_dir / "best_encoder.pt")

    # Protocol P2 handoff: 1..=3 real training BridgeWindows so
    # `export_bundle.py` can generate `parity_probe.json` from them.
    parity_windows = [s["window"] for s in train_all[:3]]
    (out_dir / "parity_windows.json").write_text(
        json.dumps(parity_windows, indent=2) + "\n", encoding="utf-8"
    )

    ref_samples = [s for s in train_all if s["is_reference"]] or train_all
    refs = compute_references(best_model, ref_samples, device=torch.device("cpu"))
    (out_dir / "references.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")

    report = {
        "note": "Evaluated on local accepted/gold-labeled recordings using strict person-level splits.",
        "strategy": strategy,
        "line_id": line_id,
        "session_id": session_id,
        "device": str(device),
        "bridge_version": bridge.bridge_version(),
        "split_summary": split_summary,
        "label_summary": label_summary,
        "fault_supervision_guardrail": guardrail_stats,
        "selected_model": best_name,
        "selected_on": selected_on,
        "selection": selection_report,
        "selected_per_exercise": selected_per_exercise,
        "selected_per_tag": selected_per_tag,
        "results": results,
    }
    if strategy == "continue":
        assert parent_ctx is not None
        report["parent_run_ids"] = [parent_ctx["parent_run_id"]]
        report["parent_run_id"] = parent_ctx["parent_run_id"]
        report["inherited_epochs"] = int(parent_ctx["inherited_epochs_total"])
        report["parent_comparisons"] = parent_comparisons
        report["parent_epochs"] = int(parent_ctx["parent_epochs"])
        report["parent_inherited_epochs"] = int(parent_ctx["parent_inherited_epochs"])
        report["optimizer_resume"] = False
        report["weight_init_from_parent"] = True
    else:
        report["parent_run_ids"] = []
        report["inherited_epochs"] = 0
    (out_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved best model ({best_name}, selected_on={selected_on}), references.json, parity_windows.json, and benchmark_report.json to {out_dir}")


if __name__ == "__main__":
    main()
