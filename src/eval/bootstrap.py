from __future__ import annotations

import numpy as np

from .metrics import evaluate_at_threshold


def paired_bootstrap_f1_diff(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    threshold_a: float,
    threshold_b: float,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for F1(B) - F1(A) on the same pairs."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        f1_a = evaluate_at_threshold(scores_a[idx], labels[idx], threshold_a)["f1"]
        f1_b = evaluate_at_threshold(scores_b[idx], labels[idx], threshold_b)["f1"]
        diffs[i] = f1_b - f1_a
    lo = float(np.quantile(diffs, alpha / 2))
    hi = float(np.quantile(diffs, 1 - alpha / 2))
    point = (
        evaluate_at_threshold(scores_b, labels, threshold_b)["f1"]
        - evaluate_at_threshold(scores_a, labels, threshold_a)["f1"]
    )
    return {
        "f1_diff": float(point),
        "ci_low": lo,
        "ci_high": hi,
        "mean_boot": float(diffs.mean()),
        "std_boot": float(diffs.std(ddof=1)),
        "n_bootstrap": n_bootstrap,
    }
