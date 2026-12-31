"""ADR-038 v2 Slices 3A/3B/3C: combine trained runs into ONE judging model.

Strategies (all produce a single standard `movement_encoder.onnx` matching the
canonical `coords`/`visibility`/`torso_angle` -> `embedding`/`phase_logits`/
`quality_logit`/`joint_fault_logits` contract):

- `ensemble` (3A): wraps 2+ parent encoders in `EnsembleMovementEncoder`
  (weighted sum of L2-normalized embeddings + weighted logits) and exports the
  whole ensemble as ONE self-contained ONNX file.
- `distill` (3B): trains a fresh single student on `train` windows with hard
  labels (CE phase, BCE quality, masked BCE faults) plus soft teacher targets
  generated strictly on `train` windows.
- `weight_average` (3C): experimental model soup — convex average of compatible
  parent `state_dict`s; warns when parents share no recorded ancestor.

Guardrails (ADR-035): candidate selection only ever uses the untouched `val`
split (fail-closed `validation_required_for_lineage` when `val` is empty or a
val person appears in a parent's recorded train people). `test` is evaluated
exactly once at the end, on the single val-selected candidate (plus parent
reporting rows on identical current splits).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

import bridge  # noqa: E402
from dataset import WindowDataset  # noqa: E402
from export_bundle import (  # noqa: E402
    build_manifest_exercises,
    build_output_spec,
    sha256_file,
    write_parity_probe,
)
from models import MovementEncoder  # noqa: E402
from train_and_eval import (  # noqa: E402
    _combined,
    compute_references,
    evaluate_encoder,
    evaluate_encoder_per_exercise,
    evaluate_encoder_per_tag,
    evaluate_onnx_samples,
    load_samples_with_summary,
    run_device_selftest,
    select_device,
    validate_fault_supervision_preflight,
    verify_no_person_leakage,
)

# Aliases under the names used in design docs (same objects, no copies).
evaluate_model = evaluate_encoder
compute_reference_centroids = compute_references

STRATEGIES = ("ensemble", "distill", "weight_average")
ONNX_INPUT_NAMES = ["coords", "visibility", "torso_angle"]
ONNX_OUTPUT_NAMES = ["embedding", "phase_logits", "quality_logit", "joint_fault_logits"]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _fail(reason_code: str, message: str, details: dict[str, Any] | None = None) -> None:
    """Prints one compact JSON line on stderr, then exits non-zero."""
    payload: dict[str, Any] = {"error": message, "reason_code": reason_code}
    if details is not None:
        payload["details"] = details
    sys.stdout.flush()
    print(json.dumps(payload, separators=(",", ":"), sort_keys=True), file=sys.stderr, flush=True)
    raise SystemExit(message)


def _zero_metrics() -> dict[str, float]:
    return {"phase_accuracy": 0.0, "rep_count_mae": 0.0, "quality_f1": 0.0, "fault_f1": 0.0}


def _eval_torch_model(
    model: nn.Module, samples: list[dict[str, Any]], device: torch.device
) -> dict[str, float]:
    if not samples:
        return _zero_metrics()
    loader = DataLoader(
        WindowDataset(samples), batch_size=min(32, len(samples)), shuffle=False
    )
    return evaluate_encoder(model, loader, device=device)


def _load_checkpoint_object(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _normalize_weights(raw: Sequence[float], expected: int, label: str = "weights") -> list[float]:
    vals = [float(v) for v in raw]
    if len(vals) != expected:
        raise ValueError(f"{label} must have {expected} entries, got {len(vals)}")
    if any(v < 0 for v in vals):
        raise ValueError(f"{label} must be non-negative, got {vals}")
    total = sum(vals)
    if total <= 0:
        raise ValueError(f"{label} must sum to a positive value, got {vals}")
    return [v / total for v in vals]


def _dedup_candidates(cands: Iterable[np.ndarray]) -> list[list[float]]:
    out: list[list[float]] = []
    seen: set[tuple[float, ...]] = set()
    for cand in cands:
        key = tuple(round(float(x), 6) for x in cand)
        if key in seen:
            continue
        seen.add(key)
        out.append([float(x) for x in cand])
    return out


def _ensemble_weight_candidates(
    n: int, seed: int, explicit: Sequence[float] | None = None
) -> list[list[float]]:
    """Uniform + deterministic Dirichlet + pair-grid simplex candidates."""
    if explicit is not None:
        return [_normalize_weights(explicit, n)]
    cands: list[np.ndarray] = [np.full(n, 1.0 / n, dtype=np.float64)]
    rng = np.random.default_rng(int(seed))
    for row in rng.dirichlet(np.ones(n, dtype=np.float64), size=12):
        cands.append(np.asarray(row, dtype=np.float64))
    if n == 2:
        for w0 in np.linspace(0.1, 0.9, 9):
            cands.append(np.array([w0, 1.0 - w0], dtype=np.float64))
    elif n > 2:
        for i in range(n):
            for j in range(i + 1, n):
                for wi, wj in ((0.5, 0.5), (0.75, 0.25), (0.25, 0.75)):
                    vec = np.zeros(n, dtype=np.float64)
                    vec[i] = wi
                    vec[j] = wj
                    cands.append(vec)
    return _dedup_candidates(cands)


def _soup_weight_candidates(
    n: int, seed: int, explicit: Sequence[float] | None = None
) -> list[list[float]]:
    """Uniform soup plus a small deterministic Dirichlet convex search set."""
    if explicit is not None:
        return [_normalize_weights(explicit, n)]
    cands: list[np.ndarray] = [np.full(n, 1.0 / n, dtype=np.float64)]
    rng = np.random.default_rng(int(seed))
    for row in rng.dirichlet(np.ones(n, dtype=np.float64), size=8):
        cands.append(np.asarray(row, dtype=np.float64))
    return _dedup_candidates(cands)


def _masked_bce_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (raw * mask).sum() / mask.sum().clamp(min=1.0)


def _masked_bce_with_probs(
    probs: torch.Tensor, target_probs: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    raw = F.binary_cross_entropy(probs.clamp(1e-6, 1.0 - 1e-6), target_probs, reduction="none")
    return (raw * mask).sum() / mask.sum().clamp(min=1.0)


# --------------------------------------------------------------------------- #
# Dimension inference + ensemble module
# --------------------------------------------------------------------------- #


def infer_encoder_dims(state_dict: dict[str, Any], context: str = "") -> dict[str, int]:
    """Infers `MovementEncoder` dims from `state_dict` tensor shapes.

    `backbone.net.0.weight` is `[hidden, 3K+1, 5]` -> `hidden_dim` / `num_joints`;
    `backbone.proj.weight` is `[embed, embed]`; heads give phase/fault counts.
    """
    try:
        w0 = state_dict["backbone.net.0.weight"]
        proj = state_dict["backbone.proj.weight"]
        phase_w = state_dict["phase_head.weight"]
        fault_w = state_dict["fault_head.weight"]
    except KeyError as exc:
        _fail(
            "incompatible_parent_models",
            f"Checkpoint {context} is not a MovementEncoder state_dict (missing {exc}); "
            "cannot infer encoder dimensions.",
            {"missing_key": str(exc), "context": context},
        )
    hidden_dim = int(w0.shape[0])
    in_channels = int(w0.shape[1])
    if (in_channels - 1) % 3 != 0:
        _fail(
            "incompatible_parent_models",
            f"Checkpoint {context} has backbone input channels {in_channels}, "
            "expected 3*num_joints+1.",
            {"context": context, "in_channels": in_channels},
        )
    return {
        "num_joints": (in_channels - 1) // 3,
        "hidden_dim": hidden_dim,
        "embed_dim": int(proj.shape[0]),
        "num_phases": int(phase_w.shape[0]),
        "num_faults": int(fault_w.shape[0]),
    }


infer_dims_from_state_dict = infer_encoder_dims


class EnsembleMovementEncoder(nn.Module):
    """Fixed-weight ensemble of parent `MovementEncoder`s (ADR-038 Slice 3A).

    Holds every parent as a submodule plus a normalized `weights` buffer, so
    `torch.onnx.export` produces ONE self-contained `movement_encoder.onnx`
    with zero runtime dependency on the parent run directories. Embedding is
    the L2-normalized weighted sum of parent L2-normalized embeddings; the
    three logit heads are plain weighted sums.
    """

    def __init__(self, parents: Sequence[nn.Module], weights: Sequence[float]) -> None:
        super().__init__()
        if len(parents) < 1:
            raise ValueError("EnsembleMovementEncoder requires at least one parent")
        normed = _normalize_weights(list(weights), len(parents))
        self.parents = nn.ModuleList(list(parents))
        self.register_buffer("weights", torch.tensor(normed, dtype=torch.float32))

    def set_weights(self, weights: Sequence[float]) -> None:
        with torch.no_grad():
            self.weights.copy_(
                torch.tensor(
                    _normalize_weights(list(weights), len(self.parents)),
                    dtype=torch.float32,
                    device=self.weights.device,
                )
            )

    def forward(
        self, coords: torch.Tensor, visibility: torch.Tensor, torso_angle: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        embs: list[torch.Tensor] = []
        phases: list[torch.Tensor] = []
        quals: list[torch.Tensor] = []
        faults: list[torch.Tensor] = []
        for parent in self.parents:
            emb, phase_logits, quality_logit, fault_logits = parent(
                coords, visibility, torso_angle
            )
            embs.append(F.normalize(emb, p=2, dim=-1))
            phases.append(phase_logits)
            quals.append(quality_logit)
            faults.append(fault_logits)
        w = self.weights.view(-1, 1, 1)
        emb_sum = (torch.stack(embs, dim=0) * w).sum(dim=0)
        embedding = F.normalize(emb_sum, p=2, dim=-1)
        phase_logits = (torch.stack(phases, dim=0) * w).sum(dim=0)
        quality_logit = (torch.stack(quals, dim=0) * w).sum(dim=0)
        joint_fault_logits = (torch.stack(faults, dim=0) * w).sum(dim=0)
        return embedding, phase_logits, quality_logit, joint_fault_logits


# --------------------------------------------------------------------------- #
# Parent loading
# --------------------------------------------------------------------------- #


def _parent_artifacts_dir(parent_dir: Path) -> Path:
    nested = parent_dir / "artifacts"
    return nested if nested.is_dir() else parent_dir


def _read_parent_report(parent_dir: Path) -> dict[str, Any]:
    artifacts = _parent_artifacts_dir(parent_dir)
    for candidate in (artifacts / "benchmark_report.json", parent_dir / "benchmark_report.json"):
        if candidate.is_file():
            try:
                doc = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
            return doc if isinstance(doc, dict) else {}
    return {}


def _parent_run_id(parent_dir: Path, report: dict[str, Any]) -> str:
    rid = report.get("run_id")
    if isinstance(rid, str) and rid.strip():
        return rid.strip()
    return parent_dir.name if parent_dir.name != "artifacts" else parent_dir.parent.name


def _recorded_train_people(report: dict[str, Any]) -> list[str]:
    people: set[str] = set()
    selection = report.get("selection") if isinstance(report.get("selection"), dict) else {}
    for source in (selection, report):
        for key in ("fit_person_ids", "refit_person_ids", "train_person_ids"):
            vals = source.get(key)
            if isinstance(vals, list):
                people.update(str(v) for v in vals if str(v).strip())
    return sorted(people)


def _parent_lineage_ids(parent_dir: Path, report: dict[str, Any]) -> set[str]:
    ids = {_parent_run_id(parent_dir, report)}
    raw = report.get("parent_run_ids")
    if isinstance(raw, list):
        ids.update(str(x) for x in raw if str(x).strip())
    return ids


def _split_ensemble_state_dict(
    state_dict: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[float]] | None:
    groups: dict[int, dict[str, Any]] = {}
    weights: list[float] | None = None
    for key, val in state_dict.items():
        if key == "weights":
            try:
                weights = [float(x) for x in torch.as_tensor(val).reshape(-1).tolist()]
            except Exception:
                weights = None
            continue
        m = re.match(r"parents\.(\d+)\.(.*)", str(key))
        if m:
            groups.setdefault(int(m.group(1)), {})[m.group(2)] = val
    if not groups:
        return None
    sds = [groups[i] for i in sorted(groups)]
    if weights is None or len(weights) != len(sds):
        weights = [1.0 / len(sds)] * len(sds)
    return sds, weights


def _build_single_encoder(
    state_dict: dict[str, Any], device: torch.device, context: str = ""
) -> tuple[MovementEncoder, dict[str, int]]:
    dims = infer_encoder_dims(state_dict, context=context)
    model = MovementEncoder(
        num_joints=dims["num_joints"],
        hidden_dim=dims["hidden_dim"],
        embed_dim=dims["embed_dim"],
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, dims


def _build_ensemble_from_sds(
    sds: Sequence[dict[str, Any]], weights: Sequence[float], device: torch.device, context: str = ""
) -> tuple[EnsembleMovementEncoder, dict[str, int]]:
    parents: list[nn.Module] = []
    all_dims: list[dict[str, int]] = []
    for idx, sd in enumerate(sds):
        model, dims = _build_single_encoder(sd, device, context=f"{context} parent {idx}")
        parents.append(model)
        all_dims.append(dims)
    ens = EnsembleMovementEncoder(parents, list(weights)).to(device)
    ens.eval()
    return ens, all_dims[0]


def _onnx_teacher_dims(session: ort.InferenceSession) -> dict[str, int]:
    num_joints = 17
    embed_dim = 64
    num_phases = 4
    num_faults = 12
    try:
        for inp in session.get_inputs():
            if inp.name == "coords" and inp.shape and len(inp.shape) >= 3:
                if isinstance(inp.shape[-2], int):
                    num_joints = int(inp.shape[-2])
        for out in session.get_outputs():
            shape = out.shape
            if not shape or not isinstance(shape[-1], int):
                continue
            if out.name == "embedding":
                embed_dim = int(shape[-1])
            elif out.name == "phase_logits":
                num_phases = int(shape[-1])
            elif out.name == "joint_fault_logits":
                num_faults = int(shape[-1])
    except Exception:
        pass
    return {
        "num_joints": num_joints,
        "hidden_dim": 96,
        "embed_dim": embed_dim,
        "num_phases": num_phases,
        "num_faults": num_faults,
    }


def load_parent_info(parent_dir: Path, device: torch.device) -> dict[str, Any]:
    """Loads one parent run: report + torch encoder (preferred) or ONNX bundle."""
    parent_dir = Path(parent_dir)
    artifacts = _parent_artifacts_dir(parent_dir)
    report = _read_parent_report(parent_dir)
    run_id = _parent_run_id(parent_dir, report)
    info: dict[str, Any] = {
        "run_dir": parent_dir,
        "artifacts_dir": artifacts,
        "report": report,
        "run_id": run_id,
        "kind": None,
        "checkpoint_kind": None,
        "model": None,
        "session": None,
        "dims": None,
        "state_dict": None,
        "ckpt_path": None,
    }

    ckpt = next(
        (p for p in (artifacts / "best_encoder.pt", parent_dir / "best_encoder.pt") if p.is_file()),
        None,
    )
    if ckpt is not None:
        obj = _load_checkpoint_object(ckpt)
        info["ckpt_path"] = ckpt
        if isinstance(obj, dict) and "parent_state_dicts" in obj:
            sds = list(obj.get("parent_state_dicts") or [])
            w = list(obj.get("weights") or [])
            model, dims = _build_ensemble_from_sds(sds, w, device, context=run_id)
            info.update(kind="torch", checkpoint_kind="ensemble", model=model, dims=dims, state_dict=obj)
            return info
        if isinstance(obj, dict):
            split = _split_ensemble_state_dict(obj)
            if split is not None:
                sds, w = split
                model, dims = _build_ensemble_from_sds(sds, w, device, context=run_id)
                info.update(kind="torch", checkpoint_kind="ensemble", model=model, dims=dims, state_dict=obj)
                return info
            if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
                model, dims = _build_single_encoder(obj, device, context=run_id)
                cpu_sd = {k: v.detach().cpu().clone() for k, v in obj.items()}
                info.update(kind="torch", checkpoint_kind="single", model=model, dims=dims, state_dict=cpu_sd)
                return info
        _fail(
            "incompatible_parent_models",
            f"Parent {run_id} checkpoint {ckpt} is not a MovementEncoder state_dict.",
            {"parent_run_id": run_id, "checkpoint": str(ckpt)},
        )

    onnx_path = next(
        (
            p
            for p in (
                parent_dir / "bundle" / "movement_encoder.onnx",
                parent_dir / "movement_encoder.onnx",
                artifacts / "movement_encoder.onnx",
            )
            if p.is_file()
        ),
        None,
    )
    if onnx_path is not None:
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        info.update(kind="onnx", checkpoint_kind="onnx", session=session, dims=_onnx_teacher_dims(session))
        return info

    _fail(
        "parent_model_missing",
        f"Parent run {run_id} ({parent_dir}) has no artifacts/best_encoder.pt "
        "and no bundle/movement_encoder.onnx to combine.",
        {"parent_run_id": run_id, "parent_dir": str(parent_dir)},
    )
    raise AssertionError  # unreachable; _fail always raises


def _parent_metrics(
    info: dict[str, Any], samples: list[dict[str, Any]], device: torch.device
) -> dict[str, float]:
    if not samples:
        return _zero_metrics()
    if info.get("kind") == "onnx" and info.get("session") is not None:
        metrics = evaluate_onnx_samples(samples, info["session"])
        metrics.pop("combined_score", None)
        return {k: float(metrics.get(k, 0.0)) for k in _zero_metrics()}
    return _eval_torch_model(info["model"], samples, device)


# --------------------------------------------------------------------------- #
# Strategy 3A: ensemble
# --------------------------------------------------------------------------- #


def _check_ensemble_compatible(infos: list[dict[str, Any]]) -> dict[str, int]:
    ref = infos[0]["dims"]
    for info in infos[1:]:
        dims = info["dims"]
        for key in ("embed_dim", "num_phases", "num_faults", "num_joints"):
            if dims.get(key) != ref.get(key):
                _fail(
                    "incompatible_parent_models",
                    f"Parent {info['run_id']} has {key}={dims.get(key)} but parent "
                    f"{infos[0]['run_id']} has {key}={ref.get(key)}; ensemble parents "
                    "must share embedding_dim, num_phases, num_faults and num_joints.",
                    {
                        "parent_run_id": info["run_id"],
                        "reference_run_id": infos[0]["run_id"],
                        "field": key,
                        "expected": ref.get(key),
                        "actual": dims.get(key),
                    },
                )
    return ref


def run_ensemble(
    infos: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    seed: int,
    explicit_weights: Sequence[float] | None,
    device: torch.device,
) -> dict[str, Any]:
    for info in infos:
        if info.get("kind") != "torch" or info.get("checkpoint_kind") != "single":
            _fail(
                "incompatible_parent_models",
                f"Ensemble parent {info['run_id']} must provide a single-model "
                "artifacts/best_encoder.pt (ONNX-only or nested-ensemble parents "
                "are not supported for Slice 3A).",
                {"parent_run_id": info["run_id"], "kind": info.get("checkpoint_kind")},
            )
    dims = _check_ensemble_compatible(infos)
    parents = [info["model"] for info in infos]
    ensemble = EnsembleMovementEncoder(parents, [1.0 / len(parents)] * len(parents)).to(device)
    ensemble.eval()

    candidates = _ensemble_weight_candidates(len(parents), seed, explicit_weights)
    val_loader = DataLoader(
        WindowDataset(val_samples), batch_size=min(32, len(val_samples)), shuffle=False
    )
    best_weights = candidates[0]
    best_metrics = _zero_metrics()
    best_score = -1.0
    for cand in candidates:
        ensemble.set_weights(cand)
        metrics = evaluate_encoder(ensemble, val_loader, device=device)
        score = _combined(metrics)
        if score > best_score:
            best_score = score
            best_weights = list(cand)
            best_metrics = dict(metrics)
    ensemble.set_weights(best_weights)
    return {
        "model": ensemble,
        "dims": dims,
        "val_metrics": best_metrics,
        "val_combined_score": float(best_score),
        "selection_extra": {"weights": [float(w) for w in best_weights]},
        "warnings": [],
        "model_count": len(parents),
        "experimental": False,
    }


# --------------------------------------------------------------------------- #
# Strategy 3B: distill
# --------------------------------------------------------------------------- #


def _teacher_kind(teacher: Any) -> str:
    if isinstance(teacher, dict):
        return str(teacher.get("kind") or "")
    if isinstance(teacher, ort.InferenceSession):
        return "onnx"
    if isinstance(teacher, nn.Module):
        return "torch"
    return ""


def _teacher_dims(teacher: Any) -> dict[str, int]:
    if isinstance(teacher, dict) and isinstance(teacher.get("dims"), dict):
        return dict(teacher["dims"])
    if isinstance(teacher, ort.InferenceSession):
        return _onnx_teacher_dims(teacher)
    if isinstance(teacher, nn.Module):
        if isinstance(teacher, EnsembleMovementEncoder):
            return infer_encoder_dims(
                teacher.parents[0].state_dict(), context="ensemble teacher parent 0"
            )
        return infer_encoder_dims(teacher.state_dict(), context="teacher")
    raise ValueError(f"Unsupported teacher type: {type(teacher)!r}")


def _onnx_outputs_for_sample(
    session: ort.InferenceSession, sample: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    window = sample["window"]
    torso = window.get("torso_angle_rad", window.get("torso_angle"))
    feeds = {
        "coords": np.asarray([window["coords"]], dtype=np.float32),
        "visibility": np.asarray([window["visibility"]], dtype=np.float32),
        "torso_angle": np.asarray([torso], dtype=np.float32),
    }
    outs = session.run(None, feeds)
    try:
        names = [o.name for o in session.get_outputs()]
    except Exception:
        names = []
    by_name = dict(zip(names, outs)) if names else {}

    def pick(canonical: str, idx: int) -> np.ndarray:
        tensor = by_name.get(canonical)
        if tensor is None:
            tensor = outs[idx]
        return np.asarray(tensor, dtype=np.float32).reshape(-1)

    return pick("embedding", 0), pick("phase_logits", 1), pick("quality_logit", 2), pick("joint_fault_logits", 3)


def generate_teacher_targets(
    teachers: Sequence[Any],
    samples: list[dict[str, Any]],
    device: torch.device | None = None,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Averages soft teacher outputs over exactly `samples` (caller passes train only).

    Returns numpy arrays: `embedding` [N,D] (mean of normalized embeddings,
    re-normalized), `phase_logits` [N,P], `quality_logit` [N,1],
    `fault_logits` [N,F] (logit means across teachers).
    """
    dev = device or torch.device("cpu")
    if not samples:
        raise ValueError("generate_teacher_targets requires at least one sample")
    if not teachers:
        raise ValueError("generate_teacher_targets requires at least one teacher")

    per_teacher: list[dict[str, np.ndarray]] = []
    for teacher in teachers:
        kind = _teacher_kind(teacher)
        if kind == "onnx":
            session = teacher["session"] if isinstance(teacher, dict) else teacher
            embs, phases, quals, faults = [], [], [], []
            for sample in samples:
                emb, pl, ql, fl = _onnx_outputs_for_sample(session, sample)
                embs.append(emb)
                phases.append(pl)
                quals.append(ql.reshape(1))
                faults.append(fl)
            per_teacher.append(
                {
                    "embedding": np.stack(embs).astype(np.float32),
                    "phase_logits": np.stack(phases).astype(np.float32),
                    "quality_logit": np.stack(quals).astype(np.float32),
                    "fault_logits": np.stack(faults).astype(np.float32),
                }
            )
            continue
        model = teacher["model"] if isinstance(teacher, dict) else teacher
        if not isinstance(model, nn.Module):
            raise ValueError(f"Unsupported teacher entry: {type(teacher)!r}")
        model.eval()
        loader = DataLoader(
            WindowDataset(samples),
            batch_size=min(batch_size, len(samples)),
            shuffle=False,
        )
        emb_parts, phase_parts, qual_parts, fault_parts = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                emb, pl, ql, fl = model(
                    batch["coords"].to(dev),
                    batch["visibility"].to(dev),
                    batch["torso_angle"].to(dev),
                )
                emb_parts.append(F.normalize(emb, p=2, dim=-1).detach().cpu().numpy())
                phase_parts.append(pl.detach().cpu().numpy())
                qual_parts.append(ql.detach().cpu().numpy())
                fault_parts.append(fl.detach().cpu().numpy())
        per_teacher.append(
            {
                "embedding": np.concatenate(emb_parts, axis=0).astype(np.float32),
                "phase_logits": np.concatenate(phase_parts, axis=0).astype(np.float32),
                "quality_logit": np.concatenate(qual_parts, axis=0).astype(np.float32),
                "fault_logits": np.concatenate(fault_parts, axis=0).astype(np.float32),
            }
        )

    emb_mean = np.mean([t["embedding"] for t in per_teacher], axis=0)
    norms = np.linalg.norm(emb_mean, axis=-1, keepdims=True)
    emb_mean = emb_mean / np.maximum(norms, 1e-12)
    return {
        "embedding": emb_mean.astype(np.float32),
        "phase_logits": np.mean([t["phase_logits"] for t in per_teacher], axis=0).astype(np.float32),
        "quality_logit": np.mean([t["quality_logit"] for t in per_teacher], axis=0).astype(np.float32),
        "fault_logits": np.mean([t["fault_logits"] for t in per_teacher], axis=0).astype(np.float32),
    }


class _DistillDataset(Dataset):
    """WindowDataset inputs/labels aligned row-wise with teacher targets."""

    def __init__(self, samples: list[dict[str, Any]], targets: dict[str, np.ndarray]) -> None:
        self._base = WindowDataset(samples)
        self._t_emb = torch.tensor(np.asarray(targets["embedding"]), dtype=torch.float32)
        self._t_phase = torch.tensor(np.asarray(targets["phase_logits"]), dtype=torch.float32)
        self._t_qual = torch.tensor(np.asarray(targets["quality_logit"]), dtype=torch.float32)
        self._t_fault = torch.tensor(np.asarray(targets["fault_logits"]), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = dict(self._base[idx])
        item["teacher_embedding"] = self._t_emb[idx]
        item["teacher_phase_logits"] = self._t_phase[idx]
        item["teacher_quality_logit"] = self._t_qual[idx]
        item["teacher_fault_logits"] = self._t_fault[idx]
        return item


def compute_distill_loss(
    student_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch: dict[str, torch.Tensor],
    alpha: float,
    temperature: float,
) -> torch.Tensor:
    """`alpha * soft + (1 - alpha) * hard`.

    Hard: CE phase, BCE quality, masked BCE joint faults.
    Soft: KL on temperature-softened phase logits (scaled by T^2),
    BCE-with-probs on quality, masked BCE-with-probs on joint faults, and
    cosine loss on L2-normalized embeddings.
    """
    emb, phase_logits, quality_logit, fault_logits = student_out
    phase = batch["phase"]
    quality = batch["quality"]
    fault = batch["fault"]
    fault_mask = batch["fault_mask"]

    hard = (
        F.cross_entropy(phase_logits, phase)
        + F.binary_cross_entropy_with_logits(quality_logit.squeeze(-1), quality)
        + _masked_bce_with_logits(fault_logits, fault, fault_mask)
    )

    temp = float(temperature)
    soft_phase = F.kl_div(
        F.log_softmax(phase_logits / temp, dim=-1),
        F.softmax(batch["teacher_phase_logits"] / temp, dim=-1),
        reduction="batchmean",
    ) * (temp * temp)
    soft_quality = F.binary_cross_entropy(
        torch.sigmoid(quality_logit.squeeze(-1)),
        torch.sigmoid(batch["teacher_quality_logit"].squeeze(-1)),
    )
    soft_fault = _masked_bce_with_probs(
        torch.sigmoid(fault_logits),
        torch.sigmoid(batch["teacher_fault_logits"]),
        fault_mask,
    )
    soft_emb = 1.0 - F.cosine_similarity(
        F.normalize(emb, p=2, dim=-1),
        F.normalize(batch["teacher_embedding"], p=2, dim=-1),
        dim=-1,
    ).mean()
    soft = soft_phase + soft_quality + soft_fault + soft_emb
    return float(alpha) * soft + (1.0 - float(alpha)) * hard


def train_distill_student(
    train_samples: list[dict[str, Any]],
    teacher_targets: dict[str, np.ndarray],
    dims: dict[str, int],
    alpha: float,
    temperature: float,
    epochs: int,
    seed: int,
    device: torch.device,
) -> MovementEncoder:
    torch.manual_seed(int(seed))
    student = MovementEncoder(
        num_joints=int(dims["num_joints"]),
        hidden_dim=int(dims["hidden_dim"]),
        embed_dim=int(dims["embed_dim"]),
    ).to(device)
    dataset = _DistillDataset(train_samples, teacher_targets)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=min(16, len(train_samples)),
        shuffle=True,
        generator=generator,
        drop_last=(len(train_samples) > 16 and len(train_samples) % 16 == 1),
    )
    opt = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
    student.train()
    for _ in range(max(1, int(epochs))):
        for batch in loader:
            batch_d = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            out = student(batch_d["coords"], batch_d["visibility"], batch_d["torso_angle"])
            loss = compute_distill_loss(out, batch_d, alpha, temperature)
            loss.backward()
            opt.step()
    student.eval()
    return student


def _distill_grid(
    alpha_cfg: float | None, temperature_cfg: float | None
) -> list[tuple[float, float]]:
    if alpha_cfg is not None or temperature_cfg is not None:
        return [(0.5 if alpha_cfg is None else float(alpha_cfg),
                 2.0 if temperature_cfg is None else float(temperature_cfg))]
    return [(0.5, 2.0), (0.7, 2.0), (0.5, 1.0), (0.3, 2.0)]


def run_distill(
    infos: list[dict[str, Any]],
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    epochs: int,
    seed: int,
    alpha_cfg: float | None,
    temperature_cfg: float | None,
    device: torch.device,
) -> dict[str, Any]:
    ref_dims = _teacher_dims(infos[0])
    for info in infos[1:]:
        dims = _teacher_dims(info)
        for key in ("embed_dim", "num_joints", "num_phases", "num_faults"):
            if dims.get(key) != ref_dims.get(key):
                _fail(
                    "incompatible_parent_models",
                    f"Teacher {info['run_id']} has {key}={dims.get(key)} but teacher "
                    f"{infos[0]['run_id']} has {key}={ref_dims.get(key)}; distillation "
                    "teachers must share embedding/phase/fault shapes.",
                    {"parent_run_id": info["run_id"], "field": key},
                )

    # Teacher targets are generated strictly on train windows (never val/test).
    targets = generate_teacher_targets(list(infos), list(train_samples), device=device)

    val_loader = DataLoader(
        WindowDataset(val_samples), batch_size=min(32, len(val_samples)), shuffle=False
    )
    best_model: MovementEncoder | None = None
    best_alpha, best_temp = 0.5, 2.0
    best_metrics = _zero_metrics()
    best_score = -1.0
    for alpha, temp in _distill_grid(alpha_cfg, temperature_cfg):
        student = train_distill_student(
            train_samples, targets, ref_dims, alpha, temp, epochs, seed, device
        )
        metrics = evaluate_encoder(student, val_loader, device=device)
        score = _combined(metrics)
        if score > best_score:
            best_score = score
            best_model = student
            best_alpha, best_temp = float(alpha), float(temp)
            best_metrics = dict(metrics)
    assert best_model is not None
    return {
        "model": best_model,
        "dims": ref_dims,
        "val_metrics": best_metrics,
        "val_combined_score": float(best_score),
        "selection_extra": {"alpha": float(best_alpha), "temperature": float(best_temp)},
        "warnings": [],
        "model_count": 1,
        "experimental": False,
    }


# --------------------------------------------------------------------------- #
# Strategy 3C: weight average (model soup)
# --------------------------------------------------------------------------- #


def _check_state_dicts_compatible(sds: Sequence[dict[str, Any]], infos: list[dict[str, Any]]) -> None:
    ref = sds[0]
    ref_keys = set(ref.keys())
    for info, sd in zip(infos[1:], sds[1:]):
        keys = set(sd.keys())
        if keys != ref_keys:
            _fail(
                "incompatible_parent_models",
                f"Parent {info['run_id']} state_dict keys differ from parent "
                f"{infos[0]['run_id']} (missing={sorted(ref_keys - keys)}, "
                f"extra={sorted(keys - ref_keys)}); weight averaging requires an "
                "exact key-set match.",
                {
                    "parent_run_id": info["run_id"],
                    "reference_run_id": infos[0]["run_id"],
                    "missing_keys": sorted(ref_keys - keys),
                    "extra_keys": sorted(keys - ref_keys),
                },
            )
        for key in sorted(ref_keys):
            ref_t, other_t = ref[key], sd[key]
            if tuple(ref_t.shape) != tuple(other_t.shape) or ref_t.dtype != other_t.dtype:
                _fail(
                    "incompatible_parent_models",
                    f"Parent {info['run_id']} tensor {key!r} has shape "
                    f"{tuple(other_t.shape)}/{other_t.dtype} but parent "
                    f"{infos[0]['run_id']} has {tuple(ref_t.shape)}/{ref_t.dtype}; "
                    "weight averaging requires exact shape/dtype matches.",
                    {
                        "parent_run_id": info["run_id"],
                        "reference_run_id": infos[0]["run_id"],
                        "key": key,
                        "expected_shape": list(ref_t.shape),
                        "actual_shape": list(other_t.shape),
                    },
                )


def average_state_dicts(
    sds: Sequence[dict[str, Any]], weights: Sequence[float]
) -> dict[str, torch.Tensor]:
    """Convex average; non-float buffers (e.g. BatchNorm counters) come from parent 0."""
    normed = _normalize_weights(list(weights), len(sds))
    out: dict[str, torch.Tensor] = {}
    for key, ref_t in sds[0].items():
        if ref_t.is_floating_point() or ref_t.is_complex():
            acc = torch.zeros_like(ref_t, dtype=torch.float32)
            for w, sd in zip(normed, sds):
                acc = acc + float(w) * sd[key].detach().cpu().float()
            out[key] = acc.to(dtype=ref_t.dtype)
        else:
            out[key] = ref_t.detach().cpu().clone()
    return out


def run_weight_average(
    infos: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    seed: int,
    explicit_weights: Sequence[float] | None,
    device: torch.device,
) -> dict[str, Any]:
    for info in infos:
        if info.get("kind") != "torch" or info.get("checkpoint_kind") != "single":
            _fail(
                "incompatible_parent_models",
                f"Weight-average parent {info['run_id']} must provide a single-model "
                "artifacts/best_encoder.pt state_dict.",
                {"parent_run_id": info["run_id"], "kind": info.get("checkpoint_kind")},
            )
    sds = [info["state_dict"] for info in infos]
    _check_state_dicts_compatible(sds, infos)
    dims = infer_encoder_dims(sds[0], context=infos[0]["run_id"])

    warnings: list[str] = []
    lineages = [_parent_lineage_ids(info["run_dir"], info["report"]) for info in infos]
    shared = set.intersection(*lineages) if lineages else set()
    # A lineage set always contains the parent's own id; shared ancestry means a
    # common recorded ancestor (or one parent descending from another).
    if not shared:
        warnings.append(
            "Parents do not share a common ancestor in their benchmark_report.json "
            f"parent_run_ids (lineages: {[sorted(s) for s in lineages]}); weight "
            "averaging independently trained models (model soup) may fail because "
            "they were not fine-tuned from a shared initialization."
        )

    val_loader = DataLoader(
        WindowDataset(val_samples), batch_size=min(32, len(val_samples)), shuffle=False
    )
    candidates = _soup_weight_candidates(len(sds), seed, explicit_weights)
    best_sd: dict[str, torch.Tensor] | None = None
    best_weights = candidates[0]
    best_metrics = _zero_metrics()
    best_score = -1.0
    for cand in candidates:
        averaged = average_state_dicts(sds, cand)
        model = MovementEncoder(
            num_joints=dims["num_joints"],
            hidden_dim=dims["hidden_dim"],
            embed_dim=dims["embed_dim"],
        )
        model.load_state_dict(averaged)
        model.to(device)
        model.eval()
        metrics = evaluate_encoder(model, val_loader, device=device)
        score = _combined(metrics)
        if score > best_score:
            best_score = score
            best_sd = averaged
            best_weights = list(cand)
            best_metrics = dict(metrics)
    assert best_sd is not None
    final_model = MovementEncoder(
        num_joints=dims["num_joints"],
        hidden_dim=dims["hidden_dim"],
        embed_dim=dims["embed_dim"],
    )
    final_model.load_state_dict(best_sd)
    final_model.to(device)
    final_model.eval()
    return {
        "model": final_model,
        "dims": dims,
        "val_metrics": best_metrics,
        "val_combined_score": float(best_score),
        "selection_extra": {"weights": [float(w) for w in best_weights]},
        "warnings": warnings,
        "model_count": 1,
        "experimental": True,
    }


# --------------------------------------------------------------------------- #
# Export / bundle / latency
# --------------------------------------------------------------------------- #


def export_model_onnx(model: nn.Module, path: Path, num_joints: int) -> Path:
    model.eval()
    dummy_c = torch.zeros((1, 60, int(num_joints), 2), dtype=torch.float32)
    dummy_v = torch.ones((1, 60, int(num_joints)), dtype=torch.float32)
    dummy_t = torch.zeros((1, 60), dtype=torch.float32)
    torch_onnx_model = model.to("cpu")
    torch.onnx.export(
        torch_onnx_model,
        (dummy_c, dummy_v, dummy_t),
        str(path),
        input_names=ONNX_INPUT_NAMES,
        output_names=ONNX_OUTPUT_NAMES,
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    return Path(path)


def _measure_val_latency(
    model: nn.Module, samples: list[dict[str, Any]], device: torch.device
) -> float:
    if not samples:
        return 0.0
    ds = WindowDataset(samples)
    coords = ds.coords.to(device)
    vis = ds.visibility.to(device)
    torso = ds.torso_angle.to(device)
    batch = min(32, len(samples))
    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(samples), batch):
            model(coords[i : i + batch], vis[i : i + batch], torso[i : i + batch])
    elapsed = time.perf_counter() - start
    return float(elapsed * 1000.0 / max(1, len(samples)))


def _own_run_id(out_dir: Path) -> str:
    return out_dir.parent.name if out_dir.name == "artifacts" else out_dir.name


def _write_bundle(
    *,
    bundle_dir: Path,
    out_dir: Path,
    pose_model: Path | None,
    profiles_dir: Path | None,
    strategy: str,
    selected_model: str,
    parent_run_ids: list[str],
    inference_cost: dict[str, Any],
    experimental: bool,
    embed_dim: int,
    num_joints: int,
    label_summary: dict[str, Any],
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    judging_path = bundle_dir / "movement_encoder.onnx"
    src_onnx = out_dir / "movement_encoder.onnx"
    if src_onnx.resolve() != judging_path.resolve():
        shutil.copy2(src_onnx, judging_path)
    for name in ("references.json", "parity_probe.json"):
        src = out_dir / name
        if src.is_file() and src.resolve() != (bundle_dir / name).resolve():
            shutil.copy2(src, bundle_dir / name)

    if pose_model is None:
        return  # manifest needs a pose model; caller already recorded a warning

    pose_dst = bundle_dir / pose_model.name
    if pose_model.resolve() != pose_dst.resolve():
        shutil.copy2(pose_model, pose_dst)
    pose_sha = sha256_file(pose_dst)

    reference_exercise_ids: list[str] = []
    refs_src = out_dir / "references.json"
    if refs_src.is_file():
        try:
            refs_doc = json.loads(refs_src.read_text(encoding="utf-8"))
            if isinstance(refs_doc, dict) and isinstance(refs_doc.get("exercises"), dict):
                reference_exercise_ids = sorted(refs_doc["exercises"].keys())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not read references from {refs_src}: {exc}", file=sys.stderr)

    manifest: dict[str, Any] = {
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
                "version": "1.0.0",
                "sha256": pose_sha,
                "input_size": [1, 3, 256, 256],
                "output_dim": 51,
                "licence_note": "Apache-2.0 (user supplied)",
            },
            "judging": {
                "path": "movement_encoder.onnx",
                "version": "0.1.0",
                "sha256": sha256_file(judging_path),
                "input_size": [1, 60, int(num_joints), 2],
                "output_dim": int(embed_dim),
                "licence_note": "Trained locally on clinician-labeled recordings in project_index.json.",
            },
        },
        "exercises": build_manifest_exercises(reference_exercise_ids, profiles_dir=profiles_dir),
        "output_spec": build_output_spec(),
        "strategy": strategy,
        "selected_model": selected_model,
        "parent_run_ids": list(parent_run_ids),
        "inference_cost": dict(inference_cost),
        "experimental": bool(experimental),
        "training_method": "combine_runs",
        "label_summary": label_summary,
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


# --------------------------------------------------------------------------- #
# CLI / orchestration
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ADR-038 combine: ensemble / distill / weight-average parent runs"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=STRATEGIES,
        help="Combination strategy: ensemble | distill | weight_average.",
    )
    parser.add_argument(
        "--parent-run-dir",
        type=Path,
        action="append",
        required=True,
        dest="parent_run_dir",
        help="Parent run directory (repeatable; 2+ for ensemble/weight_average, 1+ for distill).",
    )
    parser.add_argument("--index-path", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        "--artifacts-dir",
        type=Path,
        default=None,
        dest="out_dir",
        help="Artifacts output directory (best_encoder.pt, references.json, benchmark_report.json, ...).",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Optional shipping bundle dir (movement_encoder.onnx, references.json, manifest.json, parity_probe.json).",
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=None,
        help="Optional path to the pose model ONNX copied into --bundle-dir manifests.",
    )
    parser.add_argument("--rubrics-dir", type=Path, default=None)
    parser.add_argument("--profiles-dir", type=Path, default=None)
    parser.add_argument(
        "--config-json",
        "--config",
        type=str,
        default=None,
        dest="config_json",
        help="Optional JSON string (or config file path) with epochs/seed/alpha/temperature/weights/allow_* keys.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Training accelerator (defaults to auto: CUDA -> MPS -> CPU).",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--line-id", type=str, default=None)
    parser.add_argument("--session-id", type=str, default=None)
    return parser


def _parse_config_json(raw: str | None) -> dict[str, Any]:
    if raw is None or str(raw).strip() == "":
        return {}
    text = str(raw)
    candidate = Path(text)
    if candidate.is_file():
        text = candidate.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("--config-json must be a JSON object")
    return data


def run_combine(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    strategy = str(args.strategy)
    parent_dirs: list[Path] = [Path(p) for p in args.parent_run_dir]
    out_dir = Path(args.out_dir)
    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None
    pose_model = Path(args.pose_model) if args.pose_model else None
    if pose_model is not None and not pose_model.is_file():
        raise SystemExit(f"Pose model not found: {pose_model}")

    epochs = int(config.get("epochs", args.epochs))
    seed = int(config.get("seed", args.seed))
    alpha_cfg = config.get("alpha")
    temp_cfg = config.get("temperature")
    explicit_weights = config.get("weights")

    device = select_device(args.device)
    try:
        device_selftest = run_device_selftest(args.device)
    except Exception as exc:  # pragma: no cover - selftest never raises by design
        device_selftest = {"ok": False, "selftest": "fail", "selftest_error": str(exc)}

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))

    samples, label_summary = load_samples_with_summary(
        Path(args.index_path), rubrics_dir=args.rubrics_dir
    )
    split_summary = verify_no_person_leakage(samples)
    guardrail_stats = validate_fault_supervision_preflight(
        samples, label_summary, config, rubrics_dir=args.rubrics_dir
    )

    train_samples = [s for s in samples if s.get("split") == "train"]
    val_samples = [s for s in samples if s.get("split") == "val"]
    test_samples = [s for s in samples if s.get("split") == "test"]

    # --- Untouched-val lineage guard (fail closed) ------------------------- #
    reports = [_read_parent_report(p) for p in parent_dirs]
    parent_run_ids = [_parent_run_id(p, r) for p, r in zip(parent_dirs, reports)]
    warnings: list[str] = list(guardrail_stats.get("warnings") or [])
    if bundle_dir is not None and pose_model is None:
        warnings.append(
            "bundle-dir given without --pose-model: exported movement_encoder.onnx, "
            "references.json and parity_probe.json only (manifest.json skipped), "
            "because a shipping manifest needs the pose model checksum."
        )
    val_people = sorted({str(s["person_id"]) for s in val_samples})
    if not val_samples:
        _fail(
            "validation_required_for_lineage",
            "Combine requires a non-empty untouched val split for candidate "
            "selection; the current index has no val samples. Assign val people "
            "(person-level splits) before combining runs.",
            {
                "val_samples": 0,
                "train_samples": len(train_samples),
                "test_samples": len(test_samples),
                "parent_run_ids": parent_run_ids,
            },
        )
    recorded: list[list[str]] = []
    for pid, rep in zip(parent_run_ids, reports):
        people = _recorded_train_people(rep)
        recorded.append(people)
        if not people:
            warnings.append(
                f"Parent {pid} does not record train person_ids in its "
                "benchmark_report.json (selection.fit_person_ids); the untouched-val "
                "check is limited to parents with recorded train people."
            )
    overlap = sorted(set(val_people) & set().union(*[set(p) for p in recorded]) if recorded else set())
    if overlap:
        _fail(
            "validation_required_for_lineage",
            "Untouched val split is compromised: val person(s) "
            f"{overlap} appear in a parent run's recorded train people, so val "
            "scores would not be untouched. Re-split people or train parents "
            "without the val people before combining.",
            {
                "overlapping_person_ids": overlap,
                "val_person_ids": val_people,
                "parents": [
                    {"parent_run_id": pid, "train_person_ids": people}
                    for pid, people in zip(parent_run_ids, recorded)
                ],
            },
        )
    if not train_samples:
        raise SystemExit(
            "Combine requires train samples (references/distillation targets); "
            "the current index has no train samples."
        )

    # --- Load parents + parent val metrics on identical current splits ----- #
    infos = [load_parent_info(p, device) for p in parent_dirs]
    parent_run_ids = [str(info["run_id"]) for info in infos]
    parent_val_metrics = [_parent_metrics(info, val_samples, device) for info in infos]

    # --- Strategy (selection on val ONLY; test untouched here) ------------- #
    if strategy == "ensemble":
        outcome = run_ensemble(infos, val_samples, seed, explicit_weights, device)
        selected_model = f"ensemble_{len(infos)}p"
        experimental = False
    elif strategy == "distill":
        outcome = run_distill(
            infos,
            train_samples,
            val_samples,
            epochs,
            seed,
            None if alpha_cfg is None else float(alpha_cfg),
            None if temp_cfg is None else float(temp_cfg),
            device,
        )
        selected_model = f"distill_{len(infos)}t"
        experimental = False
    elif strategy == "weight_average":
        outcome = run_weight_average(infos, val_samples, seed, explicit_weights, device)
        selected_model = f"weight_avg_{len(infos)}p"
        experimental = True
    else:  # pragma: no cover - argparse choices guard this
        raise SystemExit(f"Unknown strategy {strategy!r}")

    warnings.extend(outcome.get("warnings") or [])
    final_model = outcome["model"]
    dims = outcome["dims"]
    val_metrics = dict(outcome["val_metrics"])
    val_combined = float(outcome["val_combined_score"])

    val_avg_ms = _measure_val_latency(final_model, val_samples, device)

    # --- Artifacts: checkpoints, references, ONNX, parity probe ------------ #
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = final_model.to("cpu")
    cpu_model.eval()
    if strategy == "ensemble":
        parent_sds = []
        for info in infos:
            sd = info.get("state_dict")
            if isinstance(sd, dict) and "backbone.net.0.weight" in sd:
                parent_sds.append(sd)
            else:  # pragma: no cover - parents validated as single checkpoints
                parent_sds.append(info["model"].state_dict())
        torch.save(cpu_model.state_dict(), out_dir / "best_encoder.pt")
        torch.save(
            {
                "strategy": "ensemble",
                "weights": [float(w) for w in outcome["selection_extra"]["weights"]],
                "parent_state_dicts": parent_sds,
                "parent_run_ids": parent_run_ids,
                "parent_dims": [info["dims"] for info in infos],
            },
            out_dir / "ensemble_state.pt",
        )
    else:
        torch.save(cpu_model.state_dict(), out_dir / "best_encoder.pt")

    ref_samples = [s for s in train_samples if s.get("is_reference")] or train_samples
    refs = compute_references(cpu_model, ref_samples, device=torch.device("cpu"))
    (out_dir / "references.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")

    parity_windows = [s["window"] for s in train_samples[:3]]
    if parity_windows:
        (out_dir / "parity_windows.json").write_text(
            json.dumps(parity_windows, indent=2) + "\n", encoding="utf-8"
        )

    onnx_path = export_model_onnx(cpu_model, out_dir / "movement_encoder.onnx", int(dims["num_joints"]))
    if parity_windows:
        write_parity_probe(onnx_path, parity_windows, out_dir / "parity_probe.json")

    inference_cost = {
        "model_count": int(outcome["model_count"]),
        "total_model_bytes": int(onnx_path.stat().st_size),
        "relative_latency_factor": float(outcome["model_count"]),
        "val_avg_ms_per_window": float(val_avg_ms),
    }

    # --- Locked test: evaluated ONCE here on the final val-selected model -- #
    if test_samples:
        test_metrics = _eval_torch_model(cpu_model, test_samples, torch.device("cpu"))
        per_exercise = evaluate_encoder_per_exercise(
            cpu_model, test_samples, device=torch.device("cpu")
        )
        per_tag = evaluate_encoder_per_tag(cpu_model, test_samples, device=torch.device("cpu"))
    else:
        test_metrics = _zero_metrics()
        per_exercise = {}
        per_tag = {}
        warnings.append("No test samples in the current index; locked-test metrics are zeroed.")

    parent_comparisons: list[dict[str, Any]] = []
    parent_rows: list[dict[str, Any]] = []
    for idx, info in enumerate(infos):
        p_val = parent_val_metrics[idx]
        p_test = _parent_metrics(info, test_samples, torch.device("cpu")) if test_samples else _zero_metrics()
        recorded_model = info["report"].get("selected_model")
        parent_comparisons.append(
            {
                "parent_run_id": info["run_id"],
                "parent_dir": str(info["run_dir"]),
                "selected_model": recorded_model,
                "val": {**p_val, "combined_score": float(_combined(p_val))},
                "test": {**p_test, "combined_score": float(_combined(p_test))},
                "val_combined_score": float(_combined(p_val)),
            }
        )
        parent_rows.append(
            {
                "model": str(recorded_model) if recorded_model else f"parent_{idx}_{info['run_id']}",
                "label_budget": 1.0,
                **p_test,
                "val_phase_accuracy": float(p_val["phase_accuracy"]),
                "val_quality_f1": float(p_val["quality_f1"]),
                "val_fault_f1": float(p_val["fault_f1"]),
                "val_combined_score": float(_combined(p_val)),
                "parent_run_id": info["run_id"],
                "parent_dir": str(info["run_dir"]),
                "is_parent": True,
            }
        )

    combined_row: dict[str, Any] = {
        "model": selected_model,
        "label_budget": 1.0,
        **test_metrics,
        "val_phase_accuracy": float(val_metrics["phase_accuracy"]),
        "val_quality_f1": float(val_metrics["quality_f1"]),
        "val_fault_f1": float(val_metrics["fault_f1"]),
        "val_combined_score": float(val_combined),
        "per_exercise": per_exercise,
        "per_tag": per_tag,
        "metrics_by_tag": per_tag,
        "strategy": strategy,
    }

    selection: dict[str, Any] = {
        "selected_on": "val",
        "strategy": strategy,
        "val_combined_score": float(val_combined),
        "selection_samples": len(val_samples),
        "train_samples": len(train_samples),
        "test_samples": len(test_samples),
        "selection_person_ids": val_people,
        **outcome["selection_extra"],
    }

    report: dict[str, Any] = {
        "note": "ADR-038 combine output; candidate selected on untouched val only, "
        "test evaluated once at the end on the final selected candidate.",
        "strategy": strategy,
        "selected_model": selected_model,
        "experimental": bool(experimental),
        "parent_run_ids": parent_run_ids,
        "run_id": _own_run_id(out_dir),
        "session_id": args.session_id,
        "line_id": args.line_id,
        "device": str(device),
        "device_selftest": device_selftest,
        "bridge_version": bridge.bridge_version(),
        "split_summary": split_summary,
        "label_summary": label_summary,
        "fault_supervision_guardrail": guardrail_stats,
        "warnings": warnings,
        "inference_cost": inference_cost,
        "selected_on": "val",
        "selection": selection,
        "selected_per_exercise": per_exercise,
        "selected_per_tag": per_tag,
        "parent_comparisons": parent_comparisons,
        "results": [combined_row, *parent_rows],
    }
    (out_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    if bundle_dir is not None:
        _write_bundle(
            bundle_dir=bundle_dir,
            out_dir=out_dir,
            pose_model=pose_model,
            profiles_dir=args.profiles_dir,
            strategy=strategy,
            selected_model=selected_model,
            parent_run_ids=parent_run_ids,
            inference_cost=inference_cost,
            experimental=bool(experimental),
            embed_dim=int(dims["embed_dim"]),
            num_joints=int(dims["num_joints"]),
            label_summary=label_summary,
        )

    print(
        f"Combine ({strategy}) selected {selected_model} "
        f"val_combined={val_combined:.3f} experimental={bool(experimental)} -> {out_dir}"
    )
    return report


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.out_dir:
        parser.error("--out-dir is required")
    n_parents = len(args.parent_run_dir)
    if args.strategy in ("ensemble", "weight_average") and n_parents < 2:
        parser.error(f"--strategy {args.strategy} requires at least 2 --parent-run-dir values")
    if args.strategy == "distill" and n_parents < 1:
        parser.error("--strategy distill requires at least 1 --parent-run-dir value")
    try:
        config = _parse_config_json(args.config_json)
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        parser.error(f"invalid --config-json: {exc}")
    if "alpha" in config and config["alpha"] is not None:
        try:
            alpha_val = float(config["alpha"])
        except (TypeError, ValueError):
            parser.error("--config-json alpha must be a number in [0, 1]")
        if not 0.0 <= alpha_val <= 1.0:
            parser.error("--config-json alpha must be a number in [0, 1]")
        config["alpha"] = alpha_val
    if "temperature" in config and config["temperature"] is not None:
        try:
            temp_val = float(config["temperature"])
        except (TypeError, ValueError):
            parser.error("--config-json temperature must be a positive number")
        if temp_val <= 0:
            parser.error("--config-json temperature must be a positive number")
        config["temperature"] = temp_val
    if config.get("weights") is not None and args.strategy in ("ensemble", "weight_average"):
        try:
            config["weights"] = _normalize_weights(list(config["weights"]), n_parents)
        except (TypeError, ValueError) as exc:
            parser.error(f"invalid --config-json weights: {exc}")
    return run_combine(args, config)


if __name__ == "__main__":
    main()
