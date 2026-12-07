from __future__ import annotations

from typing import Iterable

import numpy as np


def precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Binary precision / recall / F1."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
    }


def evaluate_at_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    preds = (np.asarray(scores) > threshold).astype(int)
    out = precision_recall_f1(labels, preds)
    out["threshold"] = float(threshold)
    return out


def threshold_grid(start: float, stop: float, step: float) -> list[float]:
    vals = np.arange(start, stop + 1e-12, step)
    return [float(v) for v in vals]


def adaptive_threshold_grid(
    scores: np.ndarray,
    base_grid: Iterable[float] | None = None,
    n_data: int = 19,
) -> list[float]:
    """
    Fixed base grid plus linspace over the observed score range.
    Used for both cosine and CSLS so threshold search budget stays matched.
    """
    scores = np.asarray(scores, dtype=np.float64)
    grid: list[float] = []
    if base_grid is not None:
        grid.extend(float(x) for x in base_grid)
    if scores.size:
        lo = float(np.min(scores))
        hi = float(np.max(scores))
        if hi > lo:
            grid.extend(float(x) for x in np.linspace(lo, hi, num=n_data))
        else:
            grid.append(lo)
    # Deduplicate while preserving order
    seen: set[float] = set()
    out: list[float] = []
    for t in grid:
        key = round(t, 12)
        if key not in seen:
            seen.add(key)
            out.append(float(t))
    return out


def tune_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    grid: Iterable[float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Pick threshold maximizing F1 on validation scores."""
    if grid is None:
        grid = threshold_grid(0.05, 0.95, 0.05)
    grid_list = list(grid)
    if not grid_list:
        grid_list = [0.5]
    best_theta = float(grid_list[0])
    best_metrics = evaluate_at_threshold(scores, labels, best_theta)
    for theta in grid_list[1:]:
        metrics = evaluate_at_threshold(scores, labels, theta)
        if metrics["f1"] > best_metrics["f1"]:
            best_theta = float(theta)
            best_metrics = metrics
    return best_theta, best_metrics
