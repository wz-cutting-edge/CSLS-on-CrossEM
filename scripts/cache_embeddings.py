#!/usr/bin/env python3
"""Cache L2-normalized CLIP-FT embeddings for all pairs and unique entities."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from torch.amp import autocast
except ImportError:  # pragma: no cover
    from torch.cuda.amp import autocast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import EMPairDataset, collate_pairs
from src.models.clip_ft import CLIPFT, CLIPFTConfig
from src.utils.device import get_device
from src.utils.io import config_fingerprint, ensure_dir, load_yaml, save_json
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


@torch.no_grad()
def encode_loader(model: CLIPFT, loader: DataLoader, device: str, fp16: bool):
    model.eval()
    text_list, image_list = [], []
    meta = {
        "pair_id": [],
        "label": [],
        "text_entity_id": [],
        "image_entity_id": [],
    }
    for batch in tqdm(loader, desc="encode"):
        with autocast(device_type="cuda", enabled=fp16 and device == "cuda"):
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["pixel_values"].to(device),
            )
        text_list.append(out["text_embeds"].float().cpu().numpy())
        image_list.append(out["image_embeds"].float().cpu().numpy())
        meta["pair_id"].extend(batch["pair_id"])
        meta["label"].extend([float(x) for x in batch["labels"].tolist()])
        meta["text_entity_id"].extend(batch["text_entity_id"])
        meta["image_entity_id"].extend(batch["image_entity_id"])
    return (
        np.concatenate(text_list, axis=0),
        np.concatenate(image_list, axis=0),
        meta,
    )


def build_entity_bank_from_train(
    train_text: np.ndarray,
    train_image: np.ndarray,
    train_meta: dict,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Unique train entities: use positive pairs to get each entity's text & image emb.
    """
    entity_text: dict[str, np.ndarray] = {}
    entity_image: dict[str, np.ndarray] = {}
    for i, label in enumerate(train_meta["label"]):
        if label < 0.5:
            continue
        eid = train_meta["text_entity_id"][i]
        entity_text[eid] = train_text[i]
        entity_image[eid] = train_image[i]
    ids = sorted(entity_text.keys())
    text_bank = np.stack([entity_text[e] for e in ids], axis=0)
    image_bank = np.stack([entity_image[e] for e in ids], axis=0)
    return text_bank, image_bank, ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    seed = args.seed if args.seed is not None else cfg["train"]["seeds"][0]
    device = get_device()
    fp16 = bool(cfg["train"].get("fp16", True)) and device == "cuda"

    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else Path(cfg["output_dir"]) / "train" / f"seed{seed}" / "best_model.pt"
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    out_dir = ensure_dir(Path(cfg["output_dir"]) / "embeddings" / f"seed{seed}")
    mcfg = cfg["model"]
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Prefer checkpoint train config for τ parametrization so old absolute-τ
    # checkpoints keep hard-clamp semantics at load time.
    ckpt_model_cfg = (state.get("config") or {}).get("model") or {}
    tau_param = (
        (state.get("batching") or {}).get("tau_parametrization")
        or ckpt_model_cfg.get("tau_parametrization")
        or "absolute"
    )
    model = CLIPFT(
        CLIPFTConfig(
            model_name=mcfg["name"],
            max_text_length=int(mcfg["max_text_length"]),
            tau_init=float(mcfg.get("tau_init", 0.2)),
            tau_min=float(mcfg.get("tau_min", 0.01)),
            tau_max=float(mcfg.get("tau_max", 1.0)),
            tau_parametrization=str(tau_param),
        )
    )
    model.load_state_dict(state["model_state"])
    model.load_tau_from_checkpoint(state)
    model.to(device)
    model.eval()

    processor = CLIPFT.load_processor(cfg["model"]["name"])
    pair_dir = Path(cfg["dataset"]["processed_dir"]) / "pairs" / f"stage{cfg['stage']}"
    micro = int(
        cfg["train"].get("batch_size")
        or cfg["train"].get("micro_batch_size")
        or 32
    )
    # Encoding is inference-only; cap to avoid spikes while staying fast
    micro = min(micro, 64)

    banks = {}
    for split in ("train", "dev", "test"):
        ds = EMPairDataset(pair_dir / f"{split}.jsonl", processor, cfg["model"]["max_text_length"])
        loader = DataLoader(
            ds,
            batch_size=micro,
            shuffle=False,
            num_workers=int(cfg["train"].get("num_workers", 0)),
            collate_fn=collate_pairs,
        )
        text_e, image_e, meta = encode_loader(model, loader, device, fp16)
        np.save(out_dir / f"{split}_text.npy", text_e.astype(np.float32))
        np.save(out_dir / f"{split}_image.npy", image_e.astype(np.float32))
        save_json(meta, out_dir / f"{split}_meta.json")
        if split == "train":
            text_bank, image_bank, entity_ids = build_entity_bank_from_train(text_e, image_e, meta)
            np.save(out_dir / "bank_text.npy", text_bank.astype(np.float32))
            np.save(out_dir / "bank_image.npy", image_bank.astype(np.float32))
            save_json({"entity_ids": entity_ids}, out_dir / "bank_entity_ids.json")
            banks = {
                "n_entities": len(entity_ids),
                "dim": int(text_bank.shape[1]),
            }

    save_json(
        {
            "checkpoint": str(ckpt_path),
            "seed": seed,
            "bank": banks,
            "tau": float(
                state.get("best_val", {}).get("tau", float(model.effective_tau().detach().cpu()))
            ),
            "tau_parametrization": model.tau_parametrization,
            "config_fingerprint": config_fingerprint(cfg),
        },
        out_dir / "cache_meta.json",
    )
    logger.info("Cached embeddings -> %s", out_dir)


if __name__ == "__main__":
    main()
