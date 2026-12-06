#!/usr/bin/env python3
"""Build WD-H EM pairs from MIMIC WikiDiverse kb_entity + local kb images."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pair_builder import build_wdh_dataset
from src.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_yaml(args.config)
    ds = cfg["dataset"]
    n_ent = ds["n_entities"]
    ratios = tuple(ds.get("full_split_ratios", [0.6, 0.2, 0.2]))
    stage_tag = f"stage{cfg['stage']}"

    meta = build_wdh_dataset(
        kb_entity_path=ds["kb_entity_path"],
        image_dir=ds["image_dir"],
        processed_dir=ds["processed_dir"],
        n_entities={
            "train": n_ent.get("train"),
            "dev": n_ent.get("dev"),
            "test": n_ent.get("test"),
        },
        seed=cfg.get("seed", 42),
        ratios=ratios,
        stage_tag=stage_tag,
        human_only=bool(ds.get("human_only", True)),
    )
    print(meta)


if __name__ == "__main__":
    main()
