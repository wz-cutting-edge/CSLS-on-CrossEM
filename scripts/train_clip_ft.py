#!/usr/bin/env python3
"""Fine-tune CLIP-FT (BCE + CLIP) for cross-modal EM."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from torch.amp import GradScaler, autocast
except ImportError:  # pragma: no cover
    from torch.cuda.amp import GradScaler, autocast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import EMPairDataset, collate_pairs
from src.eval.metrics import evaluate_at_threshold, threshold_grid, tune_threshold
from src.models.clip_ft import CLIPFT, CLIPFTConfig
from src.utils.device import get_device
from src.utils.io import ensure_dir, load_yaml, merge_seed_results, save_json
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def _pair_dir(cfg: dict) -> Path:
    return Path(cfg["dataset"]["processed_dir"]) / "pairs" / f"stage{cfg['stage']}"


def _model_cfg_from_dict(cfg: dict) -> CLIPFTConfig:
    m = cfg["model"]
    return CLIPFTConfig(
        model_name=m["name"],
        max_text_length=int(m["max_text_length"]),
        tau_init=float(m.get("tau_init", 0.2)),
        tau_min=float(m.get("tau_min", 0.01)),
        tau_max=float(m.get("tau_max", 1.0)),
        tau_parametrization=str(m.get("tau_parametrization", "sigmoid")),
    )


def _choose_micro_batch(cfg: dict, device: str) -> tuple[int, int, bool]:
    """
    Pick the largest true batch that fits. Returns (micro, effective, use_grad_cache).
    Prefer micro == effective so contrastive sees the full paper batch.
    """
    train_cfg = cfg["train"]
    effective = int(train_cfg.get("batch_size") or train_cfg["effective_batch_size"])
    configured = int(train_cfg.get("micro_batch_size") or effective)
    candidates = list(train_cfg.get("try_batch_sizes") or [configured, effective])
    # Unique, prefer larger first, always include configured/effective
    ordered: list[int] = []
    for b in [configured, effective, *candidates]:
        b = int(b)
        if b > 0 and b not in ordered:
            ordered.append(b)
    ordered = sorted(ordered, reverse=True)

    if device != "cuda":
        micro = min(configured, effective)
        return micro, effective, micro < effective and bool(
            train_cfg.get("use_grad_cache_if_micro_lt_batch", True)
        )

    use_gc = bool(train_cfg.get("gradient_checkpointing", False))

    for batch in ordered:
        if batch > effective:
            continue
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = CLIPFT(_model_cfg_from_dict(cfg)).to(device)
            model.enable_gradient_checkpointing(use_gc)
            model.freeze_backbone(False)
            wd = float(train_cfg["weight_decay"])
            opt = torch.optim.AdamW(
                [
                    {
                        "params": [model.tau],
                        "lr": float(train_cfg["lr_tau"]),
                        "weight_decay": 0.0,
                    },
                    {
                        "params": list(model.uncertainty.parameters()),
                        "lr": float(train_cfg.get("lr_sigma", train_cfg["lr_tau"])),
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [p for p in model.clip.parameters() if p.requires_grad],
                        "lr": float(train_cfg["lr_backbone"]),
                        "weight_decay": wd,
                    },
                ],
                weight_decay=wd,
            )
            scaler = GradScaler("cuda", enabled=True)
            input_ids = torch.randint(0, 1000, (batch, 77), device=device)
            attention_mask = torch.ones_like(input_ids)
            pixel_values = torch.randn(batch, 3, 224, 224, device=device)
            labels = torch.randint(0, 2, (batch,), device=device).float()
            # Two steps so Adam moments allocate
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with autocast(device_type="cuda", enabled=True):
                    out = model(input_ids, attention_mask, pixel_values, labels)
                    loss = out["loss"]
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            peak = torch.cuda.max_memory_allocated() / (1024**3)
            del model, opt, scaler
            torch.cuda.empty_cache()
            logger.info("Batch probe OK: batch=%d peak=%.2fGB", batch, peak)
            use_grad_cache = batch < effective and bool(
                train_cfg.get("use_grad_cache_if_micro_lt_batch", True)
            )
            return batch, effective, use_grad_cache
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            logger.warning("Batch %d OOM during probe; trying smaller.", batch)
            torch.cuda.empty_cache()

    # Last resort: configured micro with accumulation / GradCache
    micro = min(configured, 8)
    use_grad_cache = micro < effective and bool(
        train_cfg.get("use_grad_cache_if_micro_lt_batch", True)
    )
    logger.warning(
        "Falling back to micro=%d effective=%d grad_cache=%s",
        micro,
        effective,
        use_grad_cache,
    )
    return micro, effective, use_grad_cache


@torch.no_grad()
def predict_probs(model: CLIPFT, loader: DataLoader, device: str, fp16: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].cpu().numpy()
        with autocast(device_type="cuda", enabled=fp16 and device == "cuda"):
            out = model(input_ids, attention_mask, pixel_values)
        probs_all.append(out["probs"].float().cpu().numpy())
        labels_all.append(labels)
    return np.concatenate(probs_all), np.concatenate(labels_all)


def _chunk_batch(batch: dict, start: int, end: int, device: str) -> dict:
    return {
        "input_ids": batch["input_ids"][start:end].to(device),
        "attention_mask": batch["attention_mask"][start:end].to(device),
        "pixel_values": batch["pixel_values"][start:end].to(device),
        "labels": batch["labels"][start:end].to(device),
    }


def train_step_grad_cache(
    model: CLIPFT,
    batch: dict,
    micro: int,
    device: str,
    fp16: bool,
    scaler: GradScaler,
) -> float:
    """
    GradCache-style step: contrastive loss over the full effective batch while
    encoding in micro-batches (so in-batch negatives match paper batch size).
    """
    n = batch["labels"].shape[0]
    # --- cache embeddings without graph ---
    text_chunks: list[torch.Tensor] = []
    image_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n, micro):
            end = min(start + micro, n)
            mb = _chunk_batch(batch, start, end, device)
            with autocast(device_type="cuda", enabled=fp16):
                t, v = model.encode(mb["input_ids"], mb["attention_mask"], mb["pixel_values"])
            text_chunks.append(t.float())
            image_chunks.append(v.float())
    text = torch.cat(text_chunks, dim=0).detach().requires_grad_(True)
    image = torch.cat(image_chunks, dim=0).detach().requires_grad_(True)
    labels = batch["labels"].to(device)

    with autocast(device_type="cuda", enabled=fp16):
        loss, _ = model.losses_from_embeds(text, image, labels)
    scaler.scale(loss).backward()
    text_grad = text.grad.detach()
    image_grad = image.grad.detach()
    loss_val = float(loss.detach().cpu())

    # --- re-encode chunks and apply cached embedding grads ---
    for start in range(0, n, micro):
        end = min(start + micro, n)
        mb = _chunk_batch(batch, start, end, device)
        with autocast(device_type="cuda", enabled=fp16):
            t, v = model.encode(mb["input_ids"], mb["attention_mask"], mb["pixel_values"])
            # Surrogate so dL/dθ = (dL/dz) * (dz/dθ)
            surrogate = (t.float() * text_grad[start:end]).sum() + (
                v.float() * image_grad[start:end]
            ).sum()
        scaler.scale(surrogate).backward()
    return loss_val


def train_one_seed(cfg: dict, seed: int, output_dir: Path) -> dict:
    set_seed(seed)
    device = get_device()
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    fp16 = bool(train_cfg.get("fp16", True)) and device == "cuda"

    processor = CLIPFT.load_processor(model_cfg["name"])
    pair_dir = _pair_dir(cfg)
    train_ds = EMPairDataset(pair_dir / "train.jsonl", processor, model_cfg["max_text_length"])
    dev_ds = EMPairDataset(pair_dir / "dev.jsonl", processor, model_cfg["max_text_length"])

    micro, effective, use_grad_cache = _choose_micro_batch(cfg, device)
    # DataLoader batch: full effective when GradCache; else true micro (==effective if fits)
    loader_batch = effective if use_grad_cache else micro
    accum = 1 if use_grad_cache or micro >= effective else max(1, effective // micro)

    # Drop incomplete last batch so contrastive steps keep enough positives.
    train_loader = DataLoader(
        train_ds,
        batch_size=loader_batch,
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_pairs,
        pin_memory=device == "cuda",
        drop_last=True,
    )
    eval_batch = min(micro, 32) if micro >= 32 else micro
    dev_loader = DataLoader(
        dev_ds,
        batch_size=eval_batch,
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_pairs,
        pin_memory=device == "cuda",
    )

    ft_cfg = _model_cfg_from_dict(cfg)
    tau_init = ft_cfg.tau_init
    tau_min = ft_cfg.tau_min
    tau_max = ft_cfg.tau_max
    model = CLIPFT(ft_cfg).to(device)
    model.enable_gradient_checkpointing(bool(train_cfg.get("gradient_checkpointing", False)))
    model.freeze_backbone(True)

    lr_sigma = float(train_cfg.get("lr_sigma", train_cfg["lr_tau"]))
    lr_tau = float(train_cfg["lr_tau"])
    lr_tau_freeze = float(train_cfg.get("lr_tau_freeze", lr_tau))
    early_stop_only_after_unfreeze = bool(
        train_cfg.get("early_stop_only_after_unfreeze", True)
    )

    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))

    def build_optimizer(unfrozen: bool) -> torch.optim.Optimizer:
        tau_lr = lr_tau if unfrozen else lr_tau_freeze
        # During freeze, keep sigma lr modest too (only head-free params train).
        sigma_lr = lr_sigma if unfrozen else min(lr_sigma, lr_tau_freeze)
        wd = float(train_cfg["weight_decay"])
        param_groups = [
            {"params": [model.tau], "lr": tau_lr, "weight_decay": 0.0},
            {
                "params": list(model.uncertainty.parameters()),
                "lr": sigma_lr,
                "weight_decay": 0.0,
            },
        ]
        if unfrozen:
            param_groups.append(
                {
                    "params": [p for p in model.clip.parameters() if p.requires_grad],
                    "lr": float(train_cfg["lr_backbone"]),
                    "weight_decay": wd,
                }
            )
        return torch.optim.AdamW(param_groups, weight_decay=wd)

    def build_scheduler(opt: torch.optim.Optimizer, last_epoch: int = -1):
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda, last_epoch=last_epoch)

    def optimizer_step() -> None:
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

    optimizer = build_optimizer(unfrozen=False)
    scaler = GradScaler("cuda", enabled=fp16) if device == "cuda" else GradScaler(enabled=False)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    total_steps = steps_per_epoch * int(train_cfg["epochs"])
    warmup_steps = int(total_steps * float(train_cfg["warmup_ratio"]))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        return 1.0

    scheduler = build_scheduler(optimizer, last_epoch=-1)

    best_f1 = -1.0
    best_path = output_dir / "best_model.pt"
    patience = int(train_cfg.get("early_stop_patience", 5))
    bad_epochs = 0
    history: list[dict] = []
    global_step = 0
    freeze_epochs = int(train_cfg["freeze_epochs"])

    batching_meta = {
        "micro_batch_size": micro,
        "effective_batch_size": effective,
        "loader_batch_size": loader_batch,
        "grad_accumulation_steps": accum,
        "use_grad_cache": use_grad_cache,
        "contrastive_batch_size": effective if (use_grad_cache or micro >= effective) else micro,
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", False)),
        "fp16": fp16,
        "lr_sigma": lr_sigma,
        "lr_tau": lr_tau,
        "lr_tau_freeze": lr_tau_freeze,
        "tau_init": tau_init,
        "tau_min": tau_min,
        "tau_max": tau_max,
        "tau_parametrization": ft_cfg.tau_parametrization,
        "max_grad_norm": max_grad_norm,
        "early_stop_only_after_unfreeze": early_stop_only_after_unfreeze,
        "clip_contrastive": "positives_only",
        "scalar_weight_decay": 0.0,
    }
    logger.info("Batching: %s", batching_meta)

    for epoch in range(int(train_cfg["epochs"])):
        if epoch == freeze_epochs:
            logger.info(
                "Unfreezing CLIP backbone at epoch %d (reset early-stop patience; "
                "continue LR schedule at global_step=%d)",
                epoch,
                global_step,
            )
            model.freeze_backbone(False)
            optimizer = build_optimizer(unfrozen=True)
            # Continue warmup/schedule instead of restarting LambdaLR from step 0.
            scheduler = build_scheduler(optimizer, last_epoch=max(global_step - 1, -1))
            # Allow backbone FT a full patience window even if freeze-phase
            # val F1 dipped while only τ/σ were trainable.
            bad_epochs = 0

        model.train()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(pbar):
            if use_grad_cache:
                loss_val = train_step_grad_cache(model, batch, micro, device, fp16, scaler)
                running += loss_val
                optimizer_step()
                global_step += 1
            else:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)
                with autocast(device_type="cuda", enabled=fp16):
                    out = model(input_ids, attention_mask, pixel_values, labels)
                    loss = out["loss"] / accum
                scaler.scale(loss).backward()
                running += float(out["loss"].detach().cpu())
                if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                    optimizer_step()
                    global_step += 1
            pbar.set_postfix(loss=running / (step + 1), tau=float(model.effective_tau().detach().cpu()))

        probs, labels_np = predict_probs(model, dev_loader, device, fp16)
        grid = threshold_grid(*cfg["scoring"]["threshold_grid"])
        theta, metrics = tune_threshold(probs, labels_np, grid)
        row = {
            "epoch": epoch,
            "train_loss": running / max(len(train_loader), 1),
            "val_f1": metrics["f1"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "theta": theta,
            "tau": float(model.effective_tau().detach().cpu()),
            "tau_raw": float(model.tau.detach().cpu()),
            "backbone_frozen": epoch < freeze_epochs,
        }
        history.append(row)
        logger.info(
            "Epoch %d val F1=%.4f theta=%.2f tau=%.4f frozen=%s",
            epoch,
            metrics["f1"],
            theta,
            row["tau"],
            row["backbone_frozen"],
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "seed": seed,
                    "best_val": row,
                    "batching": batching_meta,
                },
                best_path,
            )
        else:
            # Freeze-phase dips must not burn patience before backbone FT starts.
            if (not early_stop_only_after_unfreeze) or (epoch >= freeze_epochs):
                bad_epochs += 1
                if bad_epochs >= patience:
                    logger.info("Early stop at epoch %d", epoch)
                    break

    summary = {
        "seed": seed,
        "best_val_f1": best_f1,
        "best_checkpoint": str(best_path),
        "history": history,
        "device": device,
        "batching": batching_meta,
        "paper_unspecified_choices": cfg.get("paper_unspecified_choices", {}),
    }
    save_json(summary, output_dir / "train_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run-steps", type=int, default=0, help="If >0, run N train steps then exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_yaml(args.config)
    seeds = [args.seed] if args.seed is not None else list(cfg["train"]["seeds"])
    out_root = ensure_dir(Path(cfg["output_dir"]) / "train")

    if args.dry_run_steps > 0:
        seed = seeds[0]
        set_seed(seed)
        device = get_device()
        train_cfg = cfg["train"]
        model_cfg = cfg["model"]
        fp16 = bool(train_cfg.get("fp16", True)) and device == "cuda"
        pair_dir = _pair_dir(cfg)
        processor = CLIPFT.load_processor(model_cfg["name"])
        train_ds = EMPairDataset(pair_dir / "train.jsonl", processor, model_cfg["max_text_length"])
        micro, effective, use_grad_cache = _choose_micro_batch(cfg, device)
        loader_batch = effective if use_grad_cache else micro
        loader = DataLoader(
            train_ds,
            batch_size=loader_batch,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_pairs,
        )
        model = CLIPFT(_model_cfg_from_dict(cfg)).to(device)
        model.freeze_backbone(True)
        opt = torch.optim.AdamW(
            [
                {
                    "params": [model.tau],
                    "lr": float(train_cfg["lr_tau"]),
                    "weight_decay": 0.0,
                },
                {
                    "params": list(model.uncertainty.parameters()),
                    "lr": float(train_cfg.get("lr_sigma", train_cfg["lr_tau"])),
                    "weight_decay": 0.0,
                },
            ],
            weight_decay=float(train_cfg["weight_decay"]),
        )
        scaler = GradScaler("cuda", enabled=fp16) if device == "cuda" else GradScaler(enabled=False)
        model.train()
        for step, batch in enumerate(loader):
            if step >= args.dry_run_steps:
                break
            opt.zero_grad(set_to_none=True)
            if use_grad_cache:
                loss_val = train_step_grad_cache(model, batch, micro, device, fp16, scaler)
            else:
                with autocast(device_type="cuda", enabled=fp16):
                    out = model(
                        batch["input_ids"].to(device),
                        batch["attention_mask"].to(device),
                        batch["pixel_values"].to(device),
                        batch["labels"].to(device),
                    )
                    loss_val = float(out["loss"].detach().cpu())
                    scaler.scale(out["loss"]).backward()
            scaler.step(opt)
            scaler.update()
            peak = (
                torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
            )
            print(
                {
                    "dry_run_step": step,
                    "loss": loss_val,
                    "micro": micro,
                    "effective": effective,
                    "grad_cache": use_grad_cache,
                    "peak_gb": round(peak, 3),
                    "n_train": len(train_ds),
                }
            )
        print("DRY_RUN_OK")
        return

    results = []
    for seed in seeds:
        seed_dir = ensure_dir(out_root / f"seed{seed}")
        results.append(train_one_seed(cfg, seed, seed_dir))
    merged = merge_seed_results(out_root / "all_seeds.json", results)
    print(merged)


if __name__ == "__main__":
    main()
