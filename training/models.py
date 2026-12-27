"""Lightweight ONNX-clean PyTorch models for the 3-way + MAE benchmark:
- Baseline 2: Supervised 1D TCN (`SupervisedTCN`)
- Candidate 3A: Skeleton JEPA with SIGReg isotropic Gaussian regularizer (`SkeletonJEPA`)
- Candidate 3B: Skeleton Masked Autoencoder predicting hidden (x, y) coords (`SkeletonMAE`)
- Exportable unified encoder (`MovementEncoder`) matching Rust `OnnxJudgingBackend`
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pack_window_features(
    coords: torch.Tensor, visibility: torch.Tensor, torso_angle: torch.Tensor
) -> torch.Tensor:
    """Packs `[B, T, K, 2]`, `[B, T, K]`, `[B, T]` into `[B, C, T]` for Conv1d."""
    bsz, steps, joints, _ = coords.shape
    c_flat = coords.reshape(bsz, steps, joints * 2)
    t_exp = torso_angle.unsqueeze(-1)
    feats = torch.cat([c_flat, visibility, t_exp], dim=-1)  # [B, T, 3K+1]
    return feats.transpose(1, 2)  # [B, 3K+1, T]


class BackboneTCN(nn.Module):
    """Tiny depth-efficient 1D TCN running comfortably at >100 Hz on mobile CPUs."""

    def __init__(self, num_joints: int = 17, hidden_dim: int = 96, embed_dim: int = 64) -> None:
        super().__init__()
        in_dim = num_joints * 3 + 1
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
        )
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward_seq(
        self, coords: torch.Tensor, visibility: torch.Tensor, torso_angle: torch.Tensor
    ) -> torch.Tensor:
        x = pack_window_features(coords, visibility, torso_angle)
        return self.net(x)  # [B, D, T]

    def forward(
        self, coords: torch.Tensor, visibility: torch.Tensor, torso_angle: torch.Tensor
    ) -> torch.Tensor:
        seq = self.forward_seq(coords, visibility, torso_angle)
        pooled = seq.mean(dim=-1)
        return F.normalize(self.proj(pooled), p=2, dim=-1)


class MovementEncoder(nn.Module):
    """Unified exportable module matching `crates/motions-inference/src/judging.rs`.

    Inputs:  coords [B, T, K, 2], visibility [B, T, K], torso_angle [B, T]
    Outputs: embedding [B, D], phase_logits [B, 4], quality_logit [B, 1], joint_fault_logits [B, 12]
    """

    def __init__(self, num_joints: int = 17, hidden_dim: int = 96, embed_dim: int = 64) -> None:
        super().__init__()
        self.backbone = BackboneTCN(num_joints=num_joints, hidden_dim=hidden_dim, embed_dim=embed_dim)
        self.phase_head = nn.Linear(embed_dim, 4)
        self.quality_head = nn.Linear(embed_dim, 1)
        self.fault_head = nn.Linear(embed_dim, 12)

    def forward(
        self, coords: torch.Tensor, visibility: torch.Tensor, torso_angle: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.backbone(coords, visibility, torso_angle)
        phase_logits = self.phase_head(emb)
        quality_logit = self.quality_head(emb)
        joint_fault_logits = self.fault_head(emb)
        return emb, phase_logits, quality_logit, joint_fault_logits


def sigreg_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Simplified SIGReg isotropic Gaussian regularizer preventing silent JEPA collapse.

    Encourages zero-mean, unit-variance features and near-zero off-diagonal covariance.
    """
    bsz, dim = z.shape
    if bsz < 2:
        return z.new_tensor(0.0)
    z_centered = z - z.mean(dim=0, keepdim=True)
    var = z_centered.pow(2).mean(dim=0)
    std = torch.sqrt(var + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z_centered.T @ z_centered) / float(bsz - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(dim)
    return var_loss + cov_loss


class SkeletonJEPA(nn.Module):
    """Self-supervised temporal JEPA with a latent predictor and SIGReg loss."""

    def __init__(self, num_joints: int = 17, embed_dim: int = 64) -> None:
        super().__init__()
        self.encoder = MovementEncoder(num_joints=num_joints, embed_dim=embed_dim)
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def pretrain_loss(
        self, coords: torch.Tensor, visibility: torch.Tensor, torso_angle: torch.Tensor
    ) -> torch.Tensor:
        bsz, steps, _, _ = coords.shape
        # Mask the middle temporal span (context sees start+end; target sees full clean window)
        mask_start = steps // 3
        mask_end = (steps * 2) // 3
        c_ctx = coords.clone()
        v_ctx = visibility.clone()
        c_ctx[:, mask_start:mask_end, :, :] = 0.0
        v_ctx[:, mask_start:mask_end, :] = 0.0

        z_ctx = self.encoder.backbone(c_ctx, v_ctx, torso_angle)
        with torch.no_grad():
            z_tgt = self.encoder.backbone(coords, visibility, torso_angle)
        z_pred = F.normalize(self.predictor(z_ctx), p=2, dim=-1)
        inv_loss = F.mse_loss(z_pred, z_tgt)
        reg_loss = sigreg_loss(z_ctx * 4.0)
        return inv_loss + 0.1 * reg_loss


class SkeletonMAE(nn.Module):
    """Self-supervised Masked Autoencoder reconstructing masked `(x, y)` coordinates."""

    def __init__(self, num_joints: int = 17, embed_dim: int = 64) -> None:
        super().__init__()
        self.encoder = MovementEncoder(num_joints=num_joints, embed_dim=embed_dim)
        self.decoder = nn.Sequential(
            nn.Conv1d(embed_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, num_joints * 2, kernel_size=1),
        )

    def pretrain_loss(
        self, coords: torch.Tensor, visibility: torch.Tensor, torso_angle: torch.Tensor
    ) -> torch.Tensor:
        bsz, steps, joints, _ = coords.shape
        mask = torch.zeros((bsz, steps), device=coords.device, dtype=torch.bool)
        s0 = steps // 4
        s1 = steps // 2
        mask[:, s0:s1] = True

        c_masked = coords.clone()
        v_masked = visibility.clone()
        c_masked[mask] = 0.0
        v_masked[mask] = 0.0

        seq = self.encoder.backbone.forward_seq(c_masked, v_masked, torso_angle)
        recon = self.decoder(seq).transpose(1, 2).reshape(bsz, steps, joints, 2)
        target_mask = mask.unsqueeze(-1).unsqueeze(-1).expand_as(coords)
        return F.mse_loss(recon[target_mask], coords[target_mask])
