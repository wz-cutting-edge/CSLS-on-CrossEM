from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyWeightedLoss(nn.Module):
    """Kendall et al. multi-task uncertainty weighting over two losses."""

    def __init__(self) -> None:
        super().__init__()
        self.log_sigma_bce = nn.Parameter(torch.zeros(()))
        self.log_sigma_clip = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        loss_bce: torch.Tensor,
        loss_clip: torch.Tensor,
        clip_active: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # L = 1/(2σ²) L_i + log σ
        precision_bce = torch.exp(-2.0 * self.log_sigma_bce)
        total = 0.5 * precision_bce * loss_bce + self.log_sigma_bce
        # When CLIP InfoNCE is skipped (<2 positives), omit the clip Kendall
        # terms so log_sigma_clip cannot collapse toward -inf.
        if clip_active:
            precision_clip = torch.exp(-2.0 * self.log_sigma_clip)
            total = total + 0.5 * precision_clip * loss_clip + self.log_sigma_clip
        stats = {
            "loss_bce": float(loss_bce.detach().cpu()),
            "loss_clip": float(loss_clip.detach().cpu()),
            "log_sigma_bce": float(self.log_sigma_bce.detach().cpu()),
            "log_sigma_clip": float(self.log_sigma_clip.detach().cpu()),
            "clip_active": bool(clip_active),
        }
        return total, stats


def clip_contrastive_loss(
    text_embs: torch.Tensor,
    image_embs: torch.Tensor,
    tau: torch.Tensor,
) -> torch.Tensor:
    """
    Symmetric InfoNCE / CLIP loss over a batch of matched pairs.
    Logits are cosine similarities scaled by the same learnable tau used for BCE
    (logits = (text @ image.T) / tau), matching Lima & Ribeiro CLIP-FT.
    """
    logits = (text_embs @ image_embs.t()) / tau.clamp_min(1e-6)
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_t = F.cross_entropy(logits, labels)
    loss_i = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_t + loss_i)


def bce_from_cosine(
    text_embs: torch.Tensor,
    image_embs: torch.Tensor,
    labels: torch.Tensor,
    tau: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CLIP-FT classification: logit = cosine / τ, trained with BCEWithLogits.
    Returns (loss, probabilities).
    """
    cos = (text_embs * image_embs).sum(dim=-1)
    logits = cos / tau.clamp_min(1e-6)
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    probs = torch.sigmoid(logits)
    return loss, probs
