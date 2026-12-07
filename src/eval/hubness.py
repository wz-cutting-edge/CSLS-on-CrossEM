from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import skew


def compute_nk_distribution(
    query_embs: np.ndarray,
    bank_embs: np.ndarray,
    k: int = 10,
    exclude_bank_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    k-occurrence (N_k): how often each bank item appears in the k-NN
    of query embeddings (cross-modal).

    exclude_bank_indices: optional length-n_query array; for each query, that
    bank index is masked (e.g. the query entity's own bank slot) so self-matches
    do not inflate hub counts.
    """
    q = query_embs.astype(np.float32)
    b = bank_embs.astype(np.float32)
    sims = q @ b.T  # [n_q, n_bank]
    if exclude_bank_indices is not None:
        excl = np.asarray(exclude_bank_indices, dtype=np.int64)
        for i, j in enumerate(excl):
            if 0 <= int(j) < b.shape[0]:
                sims[i, int(j)] = -np.inf
    k_eff = min(k, b.shape[0])
    if k_eff <= 0:
        n_k = np.zeros(b.shape[0], dtype=np.float64)
        return {
            "n_k": n_k,
            "mean": 0.0,
            "std": 0.0,
            "max": 0.0,
            "skewness": 0.0,
            "k": 0,
        }
    nn_idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
    n_k = np.bincount(nn_idx.ravel(), minlength=b.shape[0]).astype(np.float64)
    return {
        "n_k": n_k,
        "mean": float(n_k.mean()),
        "std": float(n_k.std(ddof=1)) if len(n_k) > 1 else 0.0,
        "max": float(n_k.max()),
        "skewness": float(skew(n_k)) if len(n_k) > 2 else 0.0,
        "k": k_eff,
    }


def top_decile_hub_ids(n_k: np.ndarray) -> np.ndarray:
    """Indices of bank items in the top decile of N_k."""
    if len(n_k) == 0:
        return np.array([], dtype=int)
    thresh = np.quantile(n_k, 0.9)
    return np.where(n_k >= thresh)[0]


def nearest_bank_indices(queries: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Argmax cosine neighbor in bank for each query (L2-normalized rows)."""
    if bank.shape[0] == 0 or queries.shape[0] == 0:
        return np.full(queries.shape[0], -1, dtype=np.int32)
    sims = queries.astype(np.float32) @ bank.astype(np.float32).T
    return np.argmax(sims, axis=1).astype(np.int32)


def hub_false_positive_stats(
    scores_cosine: np.ndarray,
    scores_csls: np.ndarray,
    labels: np.ndarray,
    text_bank_ids: np.ndarray,
    image_bank_ids: np.ndarray,
    hub_text_ids: set[int] | np.ndarray,
    hub_image_ids: set[int] | np.ndarray,
    theta_cosine: float,
    theta_csls: float,
    text_embs: np.ndarray | None = None,
    image_embs: np.ndarray | None = None,
    text_bank: np.ndarray | None = None,
    image_bank: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Count FPs involving top-decile hub items under cosine vs CSLS.

    Entity-ID mapping (text_bank_ids / image_bank_ids) is reported for
    diagnostics, but under entity-level train/test splits those indices are
    almost always -1. The primary hub-FP definition is therefore
    embedding-space attraction: a FP involves a hub if the text's nearest
    bank image is a hub image, or the image's nearest bank text is a hub text.
    """
    hub_text = set(int(x) for x in hub_text_ids)
    hub_img = set(int(x) for x in hub_image_ids)
    text_bank_ids = np.asarray(text_bank_ids)
    image_bank_ids = np.asarray(image_bank_ids)
    n = len(labels)
    map_cov = {
        "text_mapped_frac": float((text_bank_ids >= 0).mean()) if n else 0.0,
        "image_mapped_frac": float((image_bank_ids >= 0).mean()) if n else 0.0,
        "either_mapped_frac": float(((text_bank_ids >= 0) | (image_bank_ids >= 0)).mean())
        if n
        else 0.0,
    }

    def _fp_mask(scores: np.ndarray, theta: float) -> np.ndarray:
        preds = scores > theta
        return preds & (labels == 0)

    def _involves_hub_entity_id(fp_mask: np.ndarray) -> np.ndarray:
        involves = np.zeros(n, dtype=bool)
        for i in np.where(fp_mask)[0]:
            t_id = int(text_bank_ids[i])
            i_id = int(image_bank_ids[i])
            if (t_id >= 0 and t_id in hub_text) or (i_id >= 0 and i_id in hub_img):
                involves[i] = True
        return involves

    nn_img_for_text: np.ndarray | None = None
    nn_txt_for_image: np.ndarray | None = None
    if (
        text_embs is not None
        and image_embs is not None
        and text_bank is not None
        and image_bank is not None
    ):
        nn_img_for_text = nearest_bank_indices(text_embs, image_bank)
        nn_txt_for_image = nearest_bank_indices(image_embs, text_bank)

    def _involves_hub_nn(fp_mask: np.ndarray) -> np.ndarray:
        involves = np.zeros(n, dtype=bool)
        if nn_img_for_text is None or nn_txt_for_image is None:
            return involves
        for i in np.where(fp_mask)[0]:
            if int(nn_img_for_text[i]) in hub_img or int(nn_txt_for_image[i]) in hub_text:
                involves[i] = True
        return involves

    cos_fp = _fp_mask(scores_cosine, theta_cosine)
    csls_fp = _fp_mask(scores_csls, theta_csls)

    cos_hub = _involves_hub_nn(cos_fp)
    csls_hub = _involves_hub_nn(csls_fp)
    cos_hub_eid = _involves_hub_entity_id(cos_fp)
    csls_hub_eid = _involves_hub_entity_id(csls_fp)

    n_cos_fp = int(cos_fp.sum())
    n_csls_fp = int(csls_fp.sum())
    n_cos_hub = int(cos_hub.sum())
    n_csls_hub = int(csls_hub.sum())
    return {
        "definition": "fp_nearest_bank_neighbor_is_top_decile_hub",
        "bank_entity_id_mapping": map_cov,
        "cosine_fp": n_cos_fp,
        "csls_fp": n_csls_fp,
        "cosine_hub_fp": n_cos_hub,
        "csls_hub_fp": n_csls_hub,
        "cosine_hub_fp_share": n_cos_hub / n_cos_fp if n_cos_fp else 0.0,
        "csls_hub_fp_share": n_csls_hub / n_csls_fp if n_csls_fp else 0.0,
        "hub_fp_reduction": n_cos_hub - n_csls_hub,
        "entity_id_hub_fp": {
            "note": "Requires test entities in train bank; expected ~0 with entity-level splits",
            "cosine_hub_fp": int(cos_hub_eid.sum()),
            "csls_hub_fp": int(csls_hub_eid.sum()),
        },
    }
