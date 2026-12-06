from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

USER_AGENT = "CSLS-EM-Replication/0.1 (research; educational)"
WD_API = "https://www.wikidata.org/w/api.php"
COMMONS_FILEPATH = "https://commons.wikimedia.org/wiki/Special:FilePath/{filename}?width=512"
DEFAULT_CACHE = Path("data/raw/wikidata_enrich_cache.jsonl")


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                qid = row.get("qid")
                if qid:
                    cache[qid] = row
            except json.JSONDecodeError:
                continue
    return cache


def _append_cache(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _commons_url(filename: str) -> str:
    return COMMONS_FILEPATH.format(filename=quote(filename.replace(" ", "_")))


def fetch_entities_batch(
    qids: list[str],
    session: requests.Session,
) -> dict[str, dict[str, str]]:
    """Fetch English label, description, and P18 image for a batch of QIDs."""
    params = {
        "action": "wbgetentities",
        "format": "json",
        "ids": "|".join(qids),
        "props": "labels|descriptions|claims",
        "languages": "en",
    }
    for attempt in range(4):
        try:
            resp = session.get(WD_API, params=params, timeout=60)
            if resp.status_code == 429:
                time.sleep(float(resp.headers.get("Retry-After", "5")))
                continue
            if resp.status_code != 200:
                time.sleep(1.0 * (attempt + 1))
                continue
            data = resp.json()
            break
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
            data = None
    else:
        return {}

    if not data:
        return {}

    out: dict[str, dict[str, str]] = {}
    for qid, ent in data.get("entities", {}).items():
        if "missing" in ent:
            continue
        label = (ent.get("labels", {}).get("en") or {}).get("value") or ""
        desc = (ent.get("descriptions", {}).get("en") or {}).get("value") or ""
        image_url = ""
        claims = ent.get("claims", {})
        p18 = claims.get("P18") or []
        if p18:
            mainsnak = p18[0].get("mainsnak", {})
            datavalue = mainsnak.get("datavalue", {})
            filename = datavalue.get("value")
            if isinstance(filename, str) and filename:
                image_url = _commons_url(filename)
        # Entity type hint from P31 if present
        etype = ""
        p31 = claims.get("P31") or []
        if p31:
            try:
                etype = p31[0]["mainsnak"]["datavalue"]["value"]["id"]
            except (KeyError, IndexError, TypeError):
                etype = ""
        if label and image_url:
            out[qid] = {
                "qid": qid,
                "name": label,
                "description": desc or label,
                "image_url": image_url,
                "instance_of": etype,
            }
    return out


def enrich_qids(
    qids: list[str],
    cache_path: Path | None = None,
    batch_size: int = 40,
    sleep_s: float = 0.2,
) -> dict[str, dict[str, str]]:
    """Enrich Wikidata QIDs with label/description/image; disk-cached."""
    cache_path = cache_path or DEFAULT_CACHE
    cache = _load_cache(cache_path)
    out: dict[str, dict[str, str]] = {}
    pending: list[str] = []
    for qid in qids:
        if qid in cache and cache[qid].get("image_url") and cache[qid].get("name"):
            out[qid] = {
                "qid": qid,
                "name": cache[qid]["name"],
                "description": cache[qid].get("description") or cache[qid]["name"],
                "image_url": cache[qid]["image_url"],
                "instance_of": cache[qid].get("instance_of", ""),
            }
        else:
            pending.append(qid)

    logger.info("Wikidata cache hits=%d pending=%d", len(out), len(pending))
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    for i in tqdm(range(0, len(pending), batch_size), desc="Wikidata enrich"):
        batch = pending[i : i + batch_size]
        got = fetch_entities_batch(batch, session)
        for qid, info in got.items():
            out[qid] = info
            _append_cache(cache_path, info)
        time.sleep(sleep_s)
    return out
