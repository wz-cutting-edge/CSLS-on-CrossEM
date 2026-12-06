from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from src.models.losses import (
    UncertaintyWeightedLoss,
    bce_from_cosine,
    clip_contrastive_loss,
)


@dataclass
class CLIPFTConfig:
    model_name: str = "openai/clip-vit-base-patch32"
    max_text_length: int = 77
    tau_init: float = 0.2
    tau_min: float = 0.01
    tau_max: float = 1.0


class CLIPFT(nn.Module):
    """
    Fine-tuned CLIP without MLP head.
    Match score = sigmoid(cosine(text, image) / τ).
    BCE and in-batch CLIP contrastive both use the same learnable τ.
    """

    def __init__(self, cfg: CLIPFTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.clip = CLIPModel.from_pretrained(cfg.model_name)
        # Learnable temperature τ shared by BCE logits and contrastive softmax
        self.tau = nn.Parameter(torch.tensor(float(cfg.tau_init)))
        self.uncertainty = UncertaintyWeightedLoss()

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.clip.parameters():
            p.requires_grad = not freeze
        # Always keep tau + uncertainty trainable
        self.tau.requires_grad = True
        for p in self.uncertainty.parameters():
            p.requires_grad = True

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        if enabled and hasattr(self.clip, "gradient_checkpointing_enable"):
            self.clip.gradient_checkpointing_enable()
        elif hasattr(self.clip, "gradient_checkpointing_disable"):
            self.clip.gradient_checkpointing_disable()

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.clip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
        )
        text = F.normalize(out.text_embeds, dim=-1)
        image = F.normalize(out.image_embeds, dim=-1)
        return text, image

    def effective_tau(self) -> torch.Tensor:
        """Temperature used in logits; clamped to keep training stable."""
        lo = float(self.cfg.tau_min)
        hi = float(self.cfg.tau_max)
        return self.tau.clamp(lo, hi)

    def losses_from_embeds(
        self,
        text: torch.Tensor,
        image: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """BCE + CLIP contrastive with Kendall uncertainty weighting."""
        tau = self.effective_tau()
        loss_bce, _ = bce_from_cosine(text, image, labels, tau)
        # CLIP InfoNCE assumes diagonal matches. With 1:1 EM batches, only
        # positives are valid; never treat negatives as matched pairs.
        pos_mask = labels > 0.5
        n_pos = int(pos_mask.sum().item())
        if n_pos >= 2:
            loss_clip = clip_contrastive_loss(text[pos_mask], image[pos_mask], tau)
        else:
            loss_clip = text.new_zeros(())
        return self.uncertainty(loss_bce, loss_clip)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        text, image = self.encode(input_ids, attention_mask, pixel_values)
        tau = self.effective_tau()
        cos = (text * image).sum(dim=-1)
        logits = cos / tau
        probs = torch.sigmoid(logits)
        result: dict[str, Any] = {
            "text_embeds": text,
            "image_embeds": image,
            "cosine": cos,
            "logits": logits,
            "probs": probs,
            "tau": tau.detach(),
        }
        if labels is not None:
            total, stats = self.losses_from_embeds(text, image, labels)
            result["loss"] = total
            result["loss_stats"] = stats
        return result

    @staticmethod
    def load_processor(model_name: str) -> CLIPProcessor:
        return CLIPProcessor.from_pretrained(model_name)
