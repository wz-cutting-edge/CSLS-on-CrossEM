from __future__ import annotations

import time

import numpy as np


def neighborhood_means(
    queries: np.ndarray,
    bank: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Mean cosine of each query to its k nearest neighbors in `bank`.
    Queries and bank rows must be L2-normalized.
    """
    q = queries.astype(np.float32)
    b = bank.astype(np.float32)
    if b.shape[0] == 0:
        return np.zeros(q.shape[0], dtype=np.float32)
    k_eff = min(k, b.shape[0])
    sims = q @ b.T
    # Take top-k without full sort when possible
    if k_eff == b.shape[0]:
        top = sims
    else:
        part = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
        top = np.take_along_axis(sims, part, axis=1)
    return top.mean(axis=1).astype(np.float32)


def csls_scores(
    text_embs: np.ndarray,
    image_embs: np.ndarray,
    text_bank: np.ndarray,
    image_bank: np.ndarray,
    k: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    CSLS(t, v) = 2*cos(t, v) - r_img(t) - r_txt(v)

    r_img(t): mean cos of text t to k nearest images in image_bank
    r_txt(v): mean cos of image v to k nearest texts in text_bank
    """
    t0 = time.perf_counter()
    cos = np.sum(text_embs.astype(np.float32) * image_embs.astype(np.float32), axis=1)
    r_img = neighborhood_means(text_embs, image_bank, k)
    r_txt = neighborhood_means(image_embs, text_bank, k)
    scores = 2.0 * cos - r_img - r_txt
    elapsed = time.perf_counter() - t0
    timing = {
        "seconds": float(elapsed),
        "pairs": int(len(scores)),
        "ms_per_1k": float(1000.0 * elapsed / max(len(scores) / 1000.0, 1e-9)),
    }
    return scores.astype(np.float32), timing
