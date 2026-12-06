from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils.io import read_jsonl


class EMPairDataset(Dataset):
    """Text–image pair dataset for cross-modal EM."""

    def __init__(
        self,
        pairs_path: str | Path,
        processor: Any,
        max_text_length: int = 77,
    ) -> None:
        self.pairs = read_jsonl(pairs_path)
        self.processor = processor
        self.max_text_length = max_text_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.pairs[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        text = row["text"]
        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_text_length,
        )
        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": torch.tensor(row["label"], dtype=torch.float32),
            "pair_id": row["pair_id"],
            "text_entity_id": row["text_entity_id"],
            "image_entity_id": row["image_entity_id"],
            "text": text,
            "image_path": row["image_path"],
        }


def collate_pairs(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "pair_id": [b["pair_id"] for b in batch],
        "text_entity_id": [b["text_entity_id"] for b in batch],
        "image_entity_id": [b["image_entity_id"] for b in batch],
        "text": [b["text"] for b in batch],
        "image_path": [b["image_path"] for b in batch],
    }
