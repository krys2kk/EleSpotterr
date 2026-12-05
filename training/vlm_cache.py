"""
Each train/eval photo sent to the VLM once; answer cached.
    python training/vlm_cache.py [--source archive|emulator|ozcan]   # resumable, retries errors
One JSON per photo in training/vlm_cache/<model>_<thinking>/<source>/: raw answer, px detections, usage.
Resent only if PROMPT_VERSION changes; v2/v3-lines are compatible (v3 only changed non-resistor values).
All training answers use CACHED_CONFIG (3.8-flash, LOW, default media res.), whatever the app uses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import vlm  # noqa: E402
from training.datasets import EMULATOR, archive_samples, emulator_photos, ozcan_samples  # noqa: E402

CACHE_DIR = ROOT / "training" / "vlm_cache"
# config of the cached answers; pinned, so app setting changes don't point training at an empty cache
CACHED_CONFIG = replace(vlm.DEFAULT_CONFIG, model="gemini-3.8-flash", thinking_level="LOW", media_resolution=None)


def config_key(config: vlm.VlmConfig) -> dict:
    return {"prompt_version": vlm.PROMPT_VERSION, "model": config.model,
            "thinking_level": config.thinking_level, "media_resolution": config.media_resolution}


def photo_list(source: str) -> list[tuple[str, Path]]:
    if source == "archive":
        return [(s.rel, s.path) for s in archive_samples()]
    if source == "ozcan":
        return [(s.rel, s.path) for s in ozcan_samples()]
    return [(p.relative_to(EMULATOR).as_posix(), p) for p in emulator_photos()]


def config_dir(config: vlm.VlmConfig) -> Path:
    parts = [config.model, config.thinking_level or "default"] + ([config.media_resolution] if config.media_resolution else [])
    return CACHE_DIR / "_".join(parts)


def cache_path(source: str, rel: str, config: vlm.VlmConfig = CACHED_CONFIG) -> Path:
    return config_dir(config) / source / f"{rel}.json"


def load(source: str, rel: str, config: vlm.VlmConfig = CACHED_CONFIG) -> Optional[dict]:
    """Cached answer or None; detections re-parsed w/ the current vlm.parse (parser fixes need no new queries)."""
    path = cache_path(source, rel, config)
    if not path.exists():
        return None
    entry = json.loads(path.read_text(encoding="utf-8"))
    if entry.get("error"):
        return None
    entry["detections"] = [asdict(d) for d in vlm.parse(entry["raw_text"], entry["width"], entry["height"])]
    return entry


# prompt versions equivalent for banded resistors
COMPATIBLE_PROMPTS = ("v2-lines", "v3-lines")


def _is_current(path: Path, config: vlm.VlmConfig) -> bool:
    if not path.exists():
        return False
    entry = json.loads(path.read_text(encoding="utf-8"))
    saved, wanted = dict(entry.get("config") or {}), config_key(config)
    same_prompt = saved.pop("prompt_version", None) in COMPATIBLE_PROMPTS and \
        wanted.pop("prompt_version") in COMPATIBLE_PROMPTS
    return not entry.get("error") and same_prompt and saved == wanted


def _query_one(client, rel: str, path: Path, config: vlm.VlmConfig) -> dict:
    content = path.read_bytes()
    with Image.open(path) as im:
        width, height = ImageOps.exif_transpose(im).size  # backend uses EXIF-rotated imgs
    entry = {"image": rel, "sha1": hashlib.sha1(content).hexdigest(), "config": config_key(config),
             "width": width, "height": height, "error": None}
    for attempt in range(5):
        try:
            response = vlm.query(client, content, "image/jpeg", config)
            detections = vlm.parse(response.raw_text, width, height)
            entry.update(raw_text=response.raw_text, latency_s=round(response.latency_s, 3), usage=response.usage,
                         detections=[asdict(d) for d in detections], error=None)
            return entry
        except Exception as exc:  # rate limits / transient errors
            entry["error"] = repr(exc)[:300]
            time.sleep(5 * 2 ** attempt)
    return entry


def build(sources: list[str], config: vlm.VlmConfig, workers: int) -> None:
    load_dotenv(ROOT / ".env")
    # 1 client per thread (a shared one ran ~1.7 requests at a time)
    local = threading.local()

    def client():
        if not hasattr(local, "client"):
            local.client = vlm.make_client(os.environ["GEMINI_API_KEY"])
        return local.client

    jobs = [(src, rel, path) for src in sources for rel, path in photo_list(src)
            if not _is_current(cache_path(src, rel, config), config)]
    print(f"{len(jobs)} photos to send ({config.model}, thinking={config.thinking_level}, "
          f"media={config.media_resolution}, prompt {vlm.PROMPT_VERSION})")
    lock = threading.Lock()
    counter = {"done": 0, "errors": 0}

    def one(job):
        src, rel, path = job
        entry = _query_one(client(), rel, path, config)
        out = cache_path(src, rel, config)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(entry, indent=1, ensure_ascii=False), encoding="utf-8")
        with lock:
            counter["done"] += 1
            counter["errors"] += entry["error"] is not None
            if counter["done"] % 25 == 0 or entry["error"]:
                print(f"  {counter['done']}/{len(jobs)} (errors {counter['errors']}) {src}/{rel} "
                      f"{entry.get('error') or ''}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    print(f"done: {counter['done']} sent, {counter['errors']} errors (rerun to retry them)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["archive", "emulator", "ozcan", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build(["archive", "emulator", "ozcan"] if args.source == "all" else [args.source], CACHED_CONFIG, args.workers)
