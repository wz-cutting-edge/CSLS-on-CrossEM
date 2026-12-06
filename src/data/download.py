from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

USER_AGENT = (
    "CSLS-EM-Replication/0.1 (research; contact: local-educational-use)"
)


def download_image(
    url: str,
    dest: Path,
    timeout: float = 40.0,
    retries: int = 5,
) -> bool:
    """Download a single image URL; return True on success."""
    if dest.exists() and dest.stat().st_size > 100:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(retries):
        try:
            resp = requests.get(
                url,
                headers=headers,
                timeout=timeout,
                stream=True,
                allow_redirects=True,
            )
            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", 5 + attempt * 3))
                time.sleep(min(wait, 60))
                continue
            if resp.status_code != 200:
                time.sleep(0.5 * (attempt + 1))
                continue
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "html" in ctype or "json" in ctype or "text/plain" in ctype:
                time.sleep(0.5 * (attempt + 1))
                continue
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            if tmp.stat().st_size < 100:
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(dest)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("Image download failed: %s", exc)
            time.sleep(0.5 * (attempt + 1))
    return False


def _download_one(ent: dict[str, Any], image_dir: Path) -> dict[str, Any] | None:
    eid = ent["entity_id"]
    url = ent.get("image_url") or ""
    if not url:
        return None
    dest = image_dir / f"{eid}.jpg"
    if download_image(url, dest):
        row = dict(ent)
        row["image_path"] = str(dest)
        return row
    return None


def download_entity_images(
    entities: list[dict[str, Any]],
    image_dir: str | Path,
    workers: int = 2,
) -> list[dict[str, Any]]:
    """
    Download entity images with low concurrency to respect Wikimedia rate limits.
    """
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, ent, image_dir) for ent in entities]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading entity images"):
            row = fut.result()
            if row is not None:
                kept.append(row)
            # polite pacing across completions
            time.sleep(0.05)
    logger.info("Images OK: %d / %d entities", len(kept), len(entities))
    return kept
