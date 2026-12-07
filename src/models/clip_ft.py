from __future__ import annotations

import math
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
    # "sigmoid": tau param is unconstrained logit mapped into [tau_min, tau_max].
    # "absolute": legacy; param is the temperature, hard-clamped for logits.
    tau_parametrization: str = "sigmoid"


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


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
        self.tau_parametrization = cfg.tau_parametrization
        if cfg.tau_parametrization == "sigmoid":
            lo, hi = float(cfg.tau_min), float(cfg.tau_max)
            frac = (float(cfg.tau_init) - lo) / max(hi - lo, 1e-8)
            self.tau = nn.Parameter(torch.tensor(float(_logit(frac))))
        else:
            self.tau = nn.Parameter(torch.tensor(float(cfg.tau_init)))
        self.uncertainty = UncertaintyWeightedLoss()

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.clip.parameters():
            p.requires_grad = not freeze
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
        """Temperature used in logits; always in [tau_min, tau_max]."""
        lo = float(self.cfg.tau_min)
        hi = float(self.cfg.tau_max)
        if self.tau_parametrization == "sigmoid":
            return lo + (hi - lo) * torch.sigmoid(self.tau)
        return self.tau.clamp(lo, hi)

    def load_tau_from_checkpoint(
        self,
        state: dict[str, Any],
        model_state: dict[str, Any] | None = None,
    ) -> None:
        """
        Restore τ parametrization from a checkpoint. Older runs stored absolute τ
        with hard clamp; new runs store an unconstrained logit ("sigmoid").
        """
        ckpt_cfg = state.get("config") or {}
        model_cfg = ckpt_cfg.get("model") or {}
        batching = state.get("batching") or {}
        param = (
            batching.get("tau_parametrization")
            or model_cfg.get("tau_parametrization")
            or "absolute"
        )
        self.tau_parametrization = str(param)
        self.cfg.tau_parametrization = self.tau_parametrization
        if model_state is not None and "tau" in model_state:
            self.tau.data.copy_(model_state["tau"].to(self.tau.device).reshape(()))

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
            clip_active = True
        else:
            loss_clip = text.new_zeros(())
            clip_active = False
        return self.uncertainty(loss_bce, loss_clip, clip_active=clip_active)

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
