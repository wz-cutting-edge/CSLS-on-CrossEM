from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def config_fingerprint(cfg: dict[str, Any], keys: Iterable[str] | None = None) -> str:
    """
    Stable hash of the training/scoring-relevant config slice.
    Used to detect stale embedding caches after YAML changes.
    """
    if keys is None:
        keys = ("stage", "seed", "dataset", "model", "train", "scoring")
    payload = {k: cfg.get(k) for k in keys if k in cfg}
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_seed_results(
    path: str | Path,
    new_rows: list[dict[str, Any]],
    seed_key: str = "seed",
) -> list[dict[str, Any]]:
    """Upsert rows by seed into an all_seeds.json list and persist."""
    path = Path(path)
    by_seed: dict[Any, dict[str, Any]] = {}
    if path.exists():
        existing = load_json(path)
        if isinstance(existing, list):
            for row in existing:
                if isinstance(row, dict) and seed_key in row:
                    by_seed[row[seed_key]] = row
    for row in new_rows:
        by_seed[row[seed_key]] = row
    merged = [by_seed[k] for k in sorted(by_seed.keys(), key=lambda x: (str(type(x)), x))]
    save_json(merged, path)
    return merged
