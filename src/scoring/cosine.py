from __future__ import annotations

import numpy as np


def cosine_scores(text_embs: np.ndarray, image_embs: np.ndarray) -> np.ndarray:
    """Pairwise cosine for aligned pairs (assumes L2-normalized rows)."""
    t = text_embs.astype(np.float32)
    v = image_embs.astype(np.float32)
    return np.sum(t * v, axis=1)
