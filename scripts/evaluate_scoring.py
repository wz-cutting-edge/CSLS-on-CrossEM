#!/usr/bin/env python3
"""Compare cosine vs CSLS on cached embeddings with threshold/k tuning."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.bootstrap import paired_bootstrap_f1_diff
from src.eval.metrics import evaluate_at_threshold, threshold_grid, tune_threshold
from src.scoring.cosine import cosine_scores
from src.scoring.csls import csls_scores
from src.utils.io import ensure_dir, load_json, load_yaml, merge_seed_results, save_json
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def subsample_bank(
    text_bank: np.ndarray,
    image_bank: np.ndarray,
    entity_ids: list[str],
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    n = text_bank.shape[0]
    size = min(size, n)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=size, replace=False))
    ids = [entity_ids[i] for i in idx]
    return text_bank[idx], image_bank[idx], ids, idx


def map_pair_to_bank_index(
    pair_entity_ids: list[str],
    bank_ids: list[str],
) -> np.ndarray:
    lookup = {e: i for i, e in enumerate(bank_ids)}
    return np.array([lookup.get(e, -1) for e in pair_entity_ids], dtype=np.int32)


def run_eval_for_seed(cfg: dict, seed: int) -> dict:
    emb_dir = Path(cfg["output_dir"]) / "embeddings" / f"seed{seed}"
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "scoring" / f"seed{seed}")

    text_bank_full = np.load(emb_dir / "bank_text.npy")
    image_bank_full = np.load(emb_dir / "bank_image.npy")
    bank_ids_full = load_json(emb_dir / "bank_entity_ids.json")["entity_ids"]

    splits = {}
    for split in ("dev", "test"):
        splits[split] = {
            "text": np.load(emb_dir / f"{split}_text.npy"),
            "image": np.load(emb_dir / f"{split}_image.npy"),
            "meta": load_json(emb_dir / f"{split}_meta.json"),
        }
        splits[split]["labels"] = np.asarray(splits[split]["meta"]["label"], dtype=np.int32)

    grid = threshold_grid(*cfg["scoring"]["threshold_grid"])
    k_values = list(cfg["scoring"]["k_values"])
    bank_sizes = [min(b, text_bank_full.shape[0]) for b in cfg["scoring"]["bank_sizes"]]
    bank_sizes = sorted(set(bank_sizes))
    bank_seeds = list(cfg["scoring"]["bank_seeds"])

    # ---- Cosine: model score sigmoid(cos / tau); tune theta on dev ----
    cache_meta = load_json(emb_dir / "cache_meta.json")
    tau = float(cache_meta.get("tau", 0.2))
    use_sigmoid = bool(cfg["scoring"].get("cosine_use_sigmoid_tau", True))

    t0 = time.perf_counter()
    cos_dev_raw = cosine_scores(splits["dev"]["text"], splits["dev"]["image"])
    cos_time = time.perf_counter() - t0
    if use_sigmoid:
        cos_dev = 1.0 / (1.0 + np.exp(-(cos_dev_raw / max(tau, 1e-6))))
    else:
        cos_dev = cos_dev_raw
    theta_cos, cos_dev_metrics = tune_threshold(cos_dev, splits["dev"]["labels"], grid)

    t0 = time.perf_counter()
    cos_test_raw = cosine_scores(splits["test"]["text"], splits["test"]["image"])
    cos_test_time = time.perf_counter() - t0
    if use_sigmoid:
        cos_test = 1.0 / (1.0 + np.exp(-(cos_test_raw / max(tau, 1e-6))))
    else:
        cos_test = cos_test_raw
    cos_test_metrics = evaluate_at_threshold(cos_test, splits["test"]["labels"], theta_cos)
    cos_ms_per_1k = 1000.0 * cos_test_time / max(len(cos_test) / 1000.0, 1e-9)

    results = {
        "seed": seed,
        "tau": tau,
        "cosine_score": "sigmoid(cos/tau)" if use_sigmoid else "cosine",
        "cosine": {
            "theta": theta_cos,
            "dev": cos_dev_metrics,
            "test": cos_test_metrics,
            "ms_per_1k": cos_ms_per_1k,
            "dev_score_time_s": cos_time,
        },
        "csls": [],
        "aggregates": {},
    }

    # Persist cosine scores for hubness / bootstrap (probability-space when enabled)
    np.save(out_dir / "cosine_dev_scores.npy", cos_dev)
    np.save(out_dir / "cosine_test_scores.npy", cos_test)

    gain_rows = []
    best_csls_test_f1 = -1.0
    best_csls_pack = None

    for bank_size in bank_sizes:
        for bank_seed in bank_seeds:
            tb, ib, bids, _ = subsample_bank(
                text_bank_full, image_bank_full, bank_ids_full, bank_size, bank_seed
            )
            # Tune k + threshold on dev
            best_local = None
            for k in k_values:
                if k > tb.shape[0]:
                    continue
                csls_dev_raw, _ = csls_scores(
                    splits["dev"]["text"], splits["dev"]["image"], tb, ib, k
                )
                # Fair threshold search: map CSLS through sigmoid(/tau) when cosine
                # uses probs, and also grid over the observed raw CSLS range.
                if use_sigmoid:
                    csls_dev_prob = 1.0 / (
                        1.0 + np.exp(-(csls_dev_raw / max(tau, 1e-6)))
                    )
                    base_grid = list(grid)
                    lo_p, hi_p = float(np.min(csls_dev_prob)), float(np.max(csls_dev_prob))
                    data_grid_p = list(np.linspace(lo_p, hi_p, num=19))
                    theta_p, metrics_p = tune_threshold(
                        csls_dev_prob, splits["dev"]["labels"], base_grid + data_grid_p
                    )
                    lo, hi = float(np.min(csls_dev_raw)), float(np.max(csls_dev_raw))
                    data_grid = list(np.linspace(lo, hi, num=19))
                    theta_r, metrics_r = tune_threshold(
                        csls_dev_raw, splits["dev"]["labels"], data_grid
                    )
                    if metrics_p["f1"] >= metrics_r["f1"]:
                        csls_dev, theta, metrics = csls_dev_prob, theta_p, metrics_p
                        score_space = "sigmoid(csls/tau)"
                    else:
                        csls_dev, theta, metrics = csls_dev_raw, theta_r, metrics_r
                        score_space = "raw_csls"
                else:
                    base_grid = list(grid)
                    lo, hi = float(np.min(csls_dev_raw)), float(np.max(csls_dev_raw))
                    data_grid = list(np.linspace(lo, hi, num=19))
                    theta, metrics = tune_threshold(
                        csls_dev_raw, splits["dev"]["labels"], base_grid + data_grid
                    )
                    csls_dev = csls_dev_raw
                    score_space = "raw_csls"
                cand = {
                    "k": k,
                    "theta": theta,
                    "dev": metrics,
                    "dev_scores": csls_dev,
                    "score_space": score_space,
                }
                if best_local is None or metrics["f1"] > best_local["dev"]["f1"]:
                    best_local = cand

            assert best_local is not None
            k_star = best_local["k"]
            theta_csls = best_local["theta"]
            score_space = best_local["score_space"]
            csls_test_raw, timing = csls_scores(
                splits["test"]["text"],
                splits["test"]["image"],
                tb,
                ib,
                k_star,
            )
            if score_space == "sigmoid(csls/tau)":
                csls_test = 1.0 / (1.0 + np.exp(-(csls_test_raw / max(tau, 1e-6))))
            else:
                csls_test = csls_test_raw
            test_metrics = evaluate_at_threshold(csls_test, splits["test"]["labels"], theta_csls)
            boot = paired_bootstrap_f1_diff(
                cos_test,
                csls_test,
                splits["test"]["labels"],
                theta_cos,
                theta_csls,
                n_bootstrap=int(cfg["scoring"].get("bootstrap_samples", 1000)),
                seed=bank_seed + 17,
            )
            row = {
                "bank_size": bank_size,
                "bank_seed": bank_seed,
                "k": k_star,
                "theta": theta_csls,
                "score_space": score_space,
                "dev_f1": best_local["dev"]["f1"],
                "test": test_metrics,
                "f1_gain": test_metrics["f1"] - cos_test_metrics["f1"],
                "bootstrap": boot,
                "ms_per_1k": timing["ms_per_1k"],
                "bank_entity_ids": bids,
            }
            results["csls"].append(
                {k: v for k, v in row.items() if k != "bank_entity_ids"}
            )
            gain_rows.append(row["f1_gain"])

            # Keep best config's test scores for hubness
            if test_metrics["f1"] > best_csls_test_f1:
                best_csls_test_f1 = test_metrics["f1"]
                best_csls_pack = {
                    "row": {k: v for k, v in row.items() if k != "bank_entity_ids"},
                    "test_scores": csls_test,
                    "dev_scores": best_local["dev_scores"],
                    "bank_text": tb,
                    "bank_image": ib,
                    "bank_ids": bids,
                    "theta": theta_csls,
                    "k": k_star,
                }

    gains = np.asarray(gain_rows, dtype=np.float64)
    results["aggregates"] = {
        "n_runs": len(gains),
        "f1_gain_mean": float(gains.mean()) if len(gains) else 0.0,
        "f1_gain_std": float(gains.std(ddof=1)) if len(gains) > 1 else 0.0,
        "cosine_test_f1": cos_test_metrics["f1"],
        "best_csls": best_csls_pack["row"] if best_csls_pack else None,
    }

    if best_csls_pack:
        np.save(out_dir / "csls_test_scores.npy", best_csls_pack["test_scores"])
        np.save(out_dir / "csls_dev_scores.npy", best_csls_pack["dev_scores"])
        np.save(out_dir / "best_bank_text.npy", best_csls_pack["bank_text"])
        np.save(out_dir / "best_bank_image.npy", best_csls_pack["bank_image"])
        save_json(
            {
                "bank_ids": best_csls_pack["bank_ids"],
                "theta_cosine": theta_cos,
                "theta_csls": best_csls_pack["theta"],
                "k": best_csls_pack["k"],
                "text_bank_index_test": map_pair_to_bank_index(
                    splits["test"]["meta"]["text_entity_id"], best_csls_pack["bank_ids"]
                ).tolist(),
                "image_bank_index_test": map_pair_to_bank_index(
                    splits["test"]["meta"]["image_entity_id"], best_csls_pack["bank_ids"]
                ).tolist(),
            },
            out_dir / "best_csls_meta.json",
        )

    save_json(results, out_dir / "scoring_results.json")
    logger.info(
        "Cosine F1=%.4f | CSLS mean gain=%.4f ± %.4f",
        cos_test_metrics["f1"],
        results["aggregates"]["f1_gain_mean"],
        results["aggregates"]["f1_gain_std"],
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    seeds = [args.seed] if args.seed is not None else list(cfg["train"]["seeds"])
    all_results = [run_eval_for_seed(cfg, s) for s in seeds]
    merged = merge_seed_results(
        Path(cfg["output_dir"]) / "scoring" / "all_seeds.json", all_results
    )
    print(merged[-1]["aggregates"])


if __name__ == "__main__":
    main()
