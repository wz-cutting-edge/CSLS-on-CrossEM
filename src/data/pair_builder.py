from __future__ import annotations

import hashlib
import logging
import random
from pathlib import Path
from typing import Any

from src.utils.io import ensure_dir, load_json, save_json, write_jsonl

logger = logging.getLogger(__name__)


def stable_split_seed_offset(split: str) -> int:
    """Process-stable offset (unlike Python's salted hash())."""
    digest = hashlib.md5(split.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10_000


def load_mimic_kb_entities(kb_entity_path: str | Path) -> list[dict[str, Any]]:
    return load_json(kb_entity_path)


def is_human_entity(entity: dict[str, Any]) -> bool:
    inst = (entity.get("instance") or "").lower()
    return "human" in inst


def entities_with_local_images(
    kb_entities: list[dict[str, Any]],
    image_dir: str | Path,
    human_only: bool = True,
) -> list[dict[str, Any]]:
    """
    Build EM entities from MIMIC kb_entity.json using local kb_image files.
    Text = entity_name + desc; image = first existing file in image_list.
    """
    image_dir = Path(image_dir)
    out: list[dict[str, Any]] = []
    for e in kb_entities:
        if human_only and not is_human_entity(e):
            continue
        imgs = e.get("image_list") or []
        if not imgs:
            continue
        img_path = None
        for name in imgs:
            cand = image_dir / name
            if cand.exists() and cand.stat().st_size > 100:
                img_path = cand
                break
        if img_path is None:
            continue
        name = (e.get("entity_name") or "").strip()
        desc = (e.get("desc") or "").strip()
        if not name:
            continue
        text = f"Person. {name}. {desc}" if desc else f"Person. {name}"
        if len(text) > 400:
            text = text[:400].rsplit(" ", 1)[0]
        qid = str(e.get("qid") or e.get("id"))
        out.append(
            {
                "entity_id": qid,
                "qid": qid,
                "name": name,
                "description": desc,
                "instance": e.get("instance") or "",
                "text": text,
                "image_path": str(img_path),
            }
        )
    logger.info(
        "Local-image entities ready: %d (human_only=%s)",
        len(out),
        human_only,
    )
    return out


def split_entities(
    entities: list[dict[str, Any]],
    n_train: int | None,
    n_dev: int | None,
    n_test: int | None,
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    items = list(entities)
    rng.shuffle(items)
    n = len(items)
    if n_train is None or n_dev is None or n_test is None:
        n_train = int(n * ratios[0])
        n_dev = int(n * ratios[1])
        n_test = n - n_train - n_dev
    need = int(n_train) + int(n_dev) + int(n_test)
    if n < need:
        raise ValueError(
            f"Need {need} entities with images, only have {n}. "
            "Reduce subset sizes in the stage config."
        )
    chosen = items[:need]
    train = chosen[:n_train]
    dev = chosen[n_train : n_train + n_dev]
    test = chosen[n_train + n_dev : n_train + n_dev + n_test]
    return {"train": train, "dev": dev, "test": test}


def build_pairs_for_split(
    entities: list[dict[str, Any]],
    split: str,
    seed: int,
) -> list[dict[str, Any]]:
    """1:1 positives and negatives within a split."""
    rng = random.Random(seed + stable_split_seed_offset(split))
    n = len(entities)
    if n < 2:
        raise ValueError(f"Split {split} needs >=2 entities for negatives")
    shift = rng.randrange(1, n)
    pairs: list[dict[str, Any]] = []
    for i, ent in enumerate(entities):
        pairs.append(
            {
                "pair_id": f"{split}-pos-{ent['entity_id']}",
                "split": split,
                "label": 1,
                "text_entity_id": ent["entity_id"],
                "image_entity_id": ent["entity_id"],
                "text": ent["text"],
                "image_path": ent["image_path"],
            }
        )
        neg = entities[(i + shift) % n]
        if neg["entity_id"] == ent["entity_id"]:
            neg = entities[(i + shift + 1) % n]
        pairs.append(
            {
                "pair_id": f"{split}-neg-{ent['entity_id']}-{neg['entity_id']}",
                "split": split,
                "label": 0,
                "text_entity_id": ent["entity_id"],
                "image_entity_id": neg["entity_id"],
                "text": ent["text"],
                "image_path": neg["image_path"],
            }
        )
    rng.shuffle(pairs)
    return pairs


def build_wdh_dataset(
    kb_entity_path: str | Path,
    image_dir: str | Path,
    processed_dir: str | Path,
    n_entities: dict[str, int | None],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    stage_tag: str = "full",
    human_only: bool = True,
) -> dict[str, Any]:
    """
    Rebuild WD-H (or WD-A if human_only=False) EM pairs from MIMIC WikiDiverse KB.
    """
    processed_dir = ensure_dir(processed_dir)
    kb = load_mimic_kb_entities(kb_entity_path)
    enriched = entities_with_local_images(kb, image_dir, human_only=human_only)
    write_jsonl(enriched, processed_dir / "entities.jsonl")

    splits = split_entities(
        enriched,
        n_train=n_entities.get("train"),
        n_dev=n_entities.get("dev"),
        n_test=n_entities.get("test"),
        seed=seed,
        ratios=ratios,
    )
    split_ids = {k: [e["entity_id"] for e in v] for k, v in splits.items()}
    ensure_dir(processed_dir / "entity_splits")
    save_json(split_ids, processed_dir / "entity_splits" / f"{stage_tag}.json")

    pair_dir = ensure_dir(processed_dir / "pairs" / stage_tag)
    pair_counts: dict[str, Any] = {}
    for split_name, ents in splits.items():
        pairs = build_pairs_for_split(ents, split_name, seed=seed)
        write_jsonl(pairs, pair_dir / f"{split_name}.jsonl")
        pair_counts[split_name] = {
            "entities": len(ents),
            "pairs": len(pairs),
            "positives": sum(1 for p in pairs if p["label"] == 1),
            "negatives": sum(1 for p in pairs if p["label"] == 0),
        }

    meta = {
        "dataset": "WD-H" if human_only else "WD-A",
        "source": str(kb_entity_path),
        "image_dir": str(image_dir),
        "stage_tag": stage_tag,
        "seed": seed,
        "n_entities_requested": n_entities,
        "counts": pair_counts,
        "total_entities_with_images": len(enriched),
        "pair_dir": str(pair_dir),
    }
    save_json(meta, processed_dir / f"meta_{stage_tag}.json")
    logger.info("Built %s stage=%s counts=%s", meta["dataset"], stage_tag, pair_counts)
    return meta

