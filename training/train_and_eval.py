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
from pathlib import Path
import sys
from typing import Any

import numpy as np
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
    encode_fault_vector,
    filter_and_summarize_labels,
    label_fault_joints,
    label_quality,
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
        fault_joints = label_fault_joints(
            label,
            exercise_id=ex_id,
            rubrics_dir=rubrics_dir,
            _flags_cache=flags_cache,
        )
        fault_vec = encode_fault_vector(fault_joints)
        quality_good = 1 if label_quality(label) == "good" else 0
        is_ref = bool(video.get("is_reference")) or (quality_good == 1)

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
                    "is_reference": is_ref,
                    "phase": phase_idx,
                    "quality_good": quality_good,
                    "fault": fault_vec,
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


def evaluate_encoder(
    model: MovementEncoder, loader: DataLoader, device: torch.device | None = None
) -> dict[str, float]:
    dev = device or torch.device("cpu")
    model.eval()
    phase_preds, phase_true = [], []
    qual_preds, qual_true = [], []
    fault_preds, fault_true = [], []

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

    pp = np.concatenate(phase_preds)
    pt = np.concatenate(phase_true)
    qp = np.concatenate(qual_preds)
    qt = np.concatenate(qual_true)
    fp = np.concatenate(fault_preds)
    ft = np.concatenate(fault_true)

    phase_acc = float((pp == pt).mean())
    rep_mae = float(abs(((pp == 2).sum() - (pt == 2).sum())) / max(len(pt) / 4.0, 1.0))
    return {
        "phase_accuracy": phase_acc,
        "rep_count_mae": rep_mae,
        "quality_f1": _binary_f1(qp, qt),
        "fault_f1": _binary_f1(fp.reshape(-1), ft.reshape(-1)),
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


def evaluate_rust_baseline(test_samples: list[dict[str, Any]]) -> dict[str, Any]:
    by_ex: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in test_samples:
        by_ex[s["exercise_id"]].append(s)

    phase_map = {"rest": 0, "initiating": 1, "peak": 2, "returning": 3, "unknown": 0}
    pp, pt, qp, qt = [], [], [], []
    per_exercise: dict[str, dict[str, float]] = {}
    for ex in sorted(by_ex):
        items = by_ex[ex]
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
        "phase_accuracy": float((pp_arr == pt_arr).mean()),
        "rep_count_mae": float(abs((pp_arr == 2).sum() - (pt_arr == 2).sum()) / max(len(pt_arr) / 4.0, 1.0)),
        "quality_f1": _binary_f1(qp_arr, qt_arr),
        "fault_f1": 0.0,
        "per_exercise": per_exercise,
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
            opt.zero_grad()
            _, p_logits, q_logit, f_logits = model(coords, vis, torso)
            loss_p = F.cross_entropy(p_logits, phase)
            loss_q = F.binary_cross_entropy_with_logits(q_logit.squeeze(-1), quality)
            loss_f = F.binary_cross_entropy_with_logits(f_logits, fault)
            loss = loss_p + loss_q + loss_f
            loss.backward()
            opt.step()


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


def main() -> None:
    parser = argparse.ArgumentParser(description="3-way + MAE benchmark on real local person-level splits")
    parser.add_argument(
        "--index-path",
        type=Path,
        default=TRAINING_DIR.parent / "workbench_data" / "project_index.json",
    )
    parser.add_argument("--out-dir", type=Path, default=TRAINING_DIR / "artifacts")
    parser.add_argument(
        "--rubrics-dir",
        type=Path,
        default=None,
        help="Directory of rubric JSON files for auto_label_enabled checks (defaults to repo rubrics/).",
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
    args = parser.parse_args()

    device = select_device(args.device)
    if device.type == "cuda":
        print(f"Using GPU device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"Using device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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

    train_all = [s for s in samples if s["split"] == "train"]
    test_samples = [s for s in samples if s["split"] == "test"]
    if len(train_all) < 2 or len(test_samples) < 1:
        raise SystemExit(
            f"Need labeled recordings in both train (>=2 windows, got {len(train_all)}) "
            f"and test (>=1 window, got {len(test_samples)}) splits. "
            "Import recordings from multiple people and click Auto-Assign Splits."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_loader = DataLoader(WindowDataset(test_samples), batch_size=min(32, len(test_samples)), shuffle=False)
    pre_bs = min(32, len(train_all))
    pretrain_loader = DataLoader(
        WindowDataset(train_all),
        batch_size=pre_bs,
        shuffle=True,
        drop_last=(len(train_all) > pre_bs and len(train_all) % pre_bs == 1),
    )

    results: list[dict[str, Any]] = []
    # Baseline 1: Compiled Rust Angle Rules
    b1 = evaluate_rust_baseline(test_samples)
    results.append(b1)
    print(f"[baseline_1_rust_angle_rules] phase_acc={b1['phase_accuracy']:.3f} quality_f1={b1['quality_f1']:.3f}")

    best_score = -1.0
    best_model: MovementEncoder | None = None
    best_name = ""

    for budget in (1.0, 0.5, 0.25):
        n_keep = min(len(train_all), max(2, int(round(len(train_all) * budget))))
        train_sub = train_all[:n_keep]
        tr_bs = min(16, len(train_sub))
        train_loader = DataLoader(
            WindowDataset(train_sub),
            batch_size=tr_bs,
            shuffle=True,
            drop_last=(len(train_sub) > tr_bs and len(train_sub) % tr_bs == 1),
        )

        # Baseline 2: Supervised TCN
        torch.manual_seed(args.seed)
        sup = MovementEncoder().to(device)
        train_supervised(sup, train_loader, epochs=args.epochs, device=device)
        m_sup: dict[str, Any] = {"model": "baseline_2_supervised_tcn", "label_budget": budget, **evaluate_encoder(sup, test_loader, device=device)}
        if budget == 1.0:
            m_sup["per_exercise"] = evaluate_encoder_per_exercise(sup, test_samples, device=device)
        results.append(m_sup)
        print(f"[supervised_tcn budget={budget}] phase_acc={m_sup['phase_accuracy']:.3f} fault_f1={m_sup['fault_f1']:.3f}")

        # Candidate 3A: JEPA (SIGReg)
        torch.manual_seed(args.seed)
        jepa = SkeletonJEPA().to(device)
        opt_j = torch.optim.AdamW(jepa.parameters(), lr=2e-3)
        jepa.train()
        for _ in range(max(4, args.epochs // 2)):
            for batch in pretrain_loader:
                opt_j.zero_grad()
                loss = jepa.pretrain_loss(
                    batch["coords"].to(device),
                    batch["visibility"].to(device),
                    batch["torso_angle"].to(device),
                )
                loss.backward()
                opt_j.step()
        train_supervised(jepa.encoder, train_loader, epochs=args.epochs, lr=1.5e-3, freeze_backbone=False, device=device)
        m_jepa: dict[str, Any] = {"model": "candidate_3a_jepa_sigreg", "label_budget": budget, **evaluate_encoder(jepa.encoder, test_loader, device=device)}
        if budget == 1.0:
            m_jepa["per_exercise"] = evaluate_encoder_per_exercise(jepa.encoder, test_samples, device=device)
        results.append(m_jepa)
        print(f"[jepa_sigreg budget={budget}] phase_acc={m_jepa['phase_accuracy']:.3f} fault_f1={m_jepa['fault_f1']:.3f}")

        # Candidate 3B: Masked Autoencoder (MAE)
        torch.manual_seed(args.seed)
        mae = SkeletonMAE().to(device)
        opt_m = torch.optim.AdamW(mae.parameters(), lr=2e-3)
        mae.train()
        for _ in range(max(4, args.epochs // 2)):
            for batch in pretrain_loader:
                opt_m.zero_grad()
                loss = mae.pretrain_loss(
                    batch["coords"].to(device),
                    batch["visibility"].to(device),
                    batch["torso_angle"].to(device),
                )
                loss.backward()
                opt_m.step()
        train_supervised(mae.encoder, train_loader, epochs=args.epochs, lr=1.5e-3, freeze_backbone=False, device=device)
        m_mae: dict[str, Any] = {"model": "candidate_3b_mae", "label_budget": budget, **evaluate_encoder(mae.encoder, test_loader, device=device)}
        if budget == 1.0:
            m_mae["per_exercise"] = evaluate_encoder_per_exercise(mae.encoder, test_samples, device=device)
        results.append(m_mae)
        print(f"[mae budget={budget}] phase_acc={m_mae['phase_accuracy']:.3f} fault_f1={m_mae['fault_f1']:.3f}")

        for cand_name, cand_model, metrics in (
            ("baseline_2_supervised_tcn", sup, m_sup),
            ("candidate_3a_jepa_sigreg", jepa.encoder, m_jepa),
            ("candidate_3b_mae", mae.encoder, m_mae),
        ):
            combined = metrics["phase_accuracy"] + metrics["quality_f1"] + metrics["fault_f1"]
            if budget == 1.0 and combined > best_score:
                best_score = combined
                best_model = cand_model
                best_name = cand_name

    assert best_model is not None
    best_model = best_model.to("cpu")
    torch.save(best_model.state_dict(), args.out_dir / "best_encoder.pt")

    ref_samples = [s for s in train_all if s["is_reference"]] or train_all
    refs = compute_references(best_model, ref_samples, device=torch.device("cpu"))
    (args.out_dir / "references.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")

    selected_per_exercise = next(
        (r.get("per_exercise", {}) for r in results if r.get("model") == best_name and r.get("label_budget") == 1.0),
        {},
    )
    report = {
        "note": "Evaluated on local accepted/gold-labeled recordings using strict person-level splits.",
        "device": str(device),
        "bridge_version": bridge.bridge_version(),
        "split_summary": split_summary,
        "label_summary": label_summary,
        "selected_model": best_name,
        "selected_per_exercise": selected_per_exercise,
        "results": results,
    }
    (args.out_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved best model ({best_name}), references.json, and benchmark_report.json to {args.out_dir}")


if __name__ == "__main__":
    main()
