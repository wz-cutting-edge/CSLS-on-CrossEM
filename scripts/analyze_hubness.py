#!/usr/bin/env python3
"""Hubness N_k analysis and hub-related false-positive comparison."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.hubness import (
    compute_nk_distribution,
    hub_false_positive_stats,
    top_decile_hub_ids,
)
from src.utils.io import ensure_dir, load_json, load_yaml, merge_seed_results, save_json

logger = logging.getLogger(__name__)


def analyze_seed(cfg: dict, seed: int) -> dict:
    emb_dir = Path(cfg["output_dir"]) / "embeddings" / f"seed{seed}"
    score_dir = Path(cfg["output_dir"]) / "scoring" / f"seed{seed}"
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "hubness" / f"seed{seed}")

    hub_k = int(cfg["scoring"].get("hub_k", 10))
    text_bank = np.load(score_dir / "best_bank_text.npy")
    image_bank = np.load(score_dir / "best_bank_image.npy")
    best_meta = load_json(score_dir / "best_csls_meta.json")
    bank_ids = list(best_meta["bank_ids"])
    bank_lookup = {e: i for i, e in enumerate(bank_ids)}

    # Cross-modal hubness using train entity banks:
    # texts querying image bank, images querying text bank
    train_text = np.load(emb_dir / "train_text.npy")
    train_image = np.load(emb_dir / "train_image.npy")
    train_meta = load_json(emb_dir / "train_meta.json")
    # positives only as queries for cleaner N_k
    pos = np.asarray(train_meta["label"]) > 0.5
    q_text = train_text[pos]
    q_image = train_image[pos]
    q_entity_ids = [
        eid for eid, keep in zip(train_meta["text_entity_id"], pos) if keep
    ]
    # Mask each query's own bank slot so self-matches do not inflate N_k.
    exclude = np.array([bank_lookup.get(e, -1) for e in q_entity_ids], dtype=np.int64)

    nk_text_to_img = compute_nk_distribution(
        q_text, image_bank, k=hub_k, exclude_bank_indices=exclude
    )
    nk_img_to_text = compute_nk_distribution(
        q_image, text_bank, k=hub_k, exclude_bank_indices=exclude
    )

    hub_images = top_decile_hub_ids(nk_text_to_img["n_k"])
    hub_texts = top_decile_hub_ids(nk_img_to_text["n_k"])

    test_meta = load_json(emb_dir / "test_meta.json")
    labels = np.asarray(test_meta["label"], dtype=np.int32)
    cos_scores = np.load(score_dir / "cosine_test_scores.npy")
    csls_scores = np.load(score_dir / "csls_test_scores.npy")
    test_text = np.load(emb_dir / "test_text.npy")
    test_image = np.load(emb_dir / "test_image.npy")

    fp_stats = hub_false_positive_stats(
        scores_cosine=cos_scores,
        scores_csls=csls_scores,
        labels=labels,
        text_bank_ids=np.asarray(best_meta["text_bank_index_test"]),
        image_bank_ids=np.asarray(best_meta["image_bank_index_test"]),
        hub_text_ids=hub_texts,
        hub_image_ids=hub_images,
        theta_cosine=float(best_meta["theta_cosine"]),
        theta_csls=float(best_meta["theta_csls"]),
        text_embs=test_text,
        image_embs=test_image,
        text_bank=text_bank,
        image_bank=image_bank,
    )

    report = {
        "seed": seed,
        "hub_k": hub_k,
        "n_k_self_excluded": True,
        "n_k_text_to_image": {
            k: v for k, v in nk_text_to_img.items() if k != "n_k"
        },
        "n_k_image_to_text": {
            k: v for k, v in nk_img_to_text.items() if k != "n_k"
        },
        "n_top_decile_image_hubs": int(len(hub_images)),
        "n_top_decile_text_hubs": int(len(hub_texts)),
        "hub_fp": fp_stats,
        "best_csls": {
            "k": best_meta["k"],
            "theta_csls": best_meta["theta_csls"],
            "theta_cosine": best_meta["theta_cosine"],
            "bank_size": len(best_meta["bank_ids"]),
            "selection": best_meta.get("selection", "unknown"),
            "score_space": best_meta.get("score_space"),
        },
    }
    np.save(out_dir / "n_k_text_to_image.npy", nk_text_to_img["n_k"])
    np.save(out_dir / "n_k_image_to_text.npy", nk_img_to_text["n_k"])
    save_json(report, out_dir / "hubness_report.json")
    logger.info(
        "Hub FP cosine=%d CSLS=%d (reduction=%d)",
        fp_stats["cosine_hub_fp"],
        fp_stats["csls_hub_fp"],
        fp_stats["hub_fp_reduction"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_yaml(args.config)
    seeds = [args.seed] if args.seed is not None else list(cfg["train"]["seeds"])
    reports = [analyze_seed(cfg, s) for s in seeds]
    merged = merge_seed_results(
        Path(cfg["output_dir"]) / "hubness" / "all_seeds.json", reports
    )
    print(merged[-1]["hub_fp"])


if __name__ == "__main__":
    main()
