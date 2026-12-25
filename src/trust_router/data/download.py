"""Download and deterministically sample CFPB consumer complaints with narratives."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import requests

from trust_router.config import AppConfig, load_config, resolve_path


def _extract_hit_source(hit: dict[str, Any]) -> dict[str, Any]:
    """Normalize a CFPB API hit (either ES `_source` wrapper or flat dict)."""
    if "_source" in hit and isinstance(hit["_source"], dict):
        return hit["_source"]
    return hit


def fetch_cfpb_page(
    session: requests.Session,
    base_url: str,
    product: str,
    date_min: str,
    date_max: str,
    frm: int,
    size: int,
    timeout: int = 30,
    max_retries: int = 3,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch a single page from the CFPB Consumer Complaint Database API with retries."""
    params = {
        "product": product,
        "has_narrative": "true",
        "date_received_min": date_min,
        "date_received_max": date_max,
        "frm": frm,
        "size": size,
        "sort": "created_date_desc",
        "format": "json",
        "no_aggs": "true",
    }
    last_exc: Exception | None = None
    payload: dict[str, Any] = {}
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(base_url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            payload = resp.json()
            last_exc = None
            break
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(2**attempt, 8))
    if last_exc is not None:
        raise last_exc

    hits_obj = payload.get("hits", {})
    raw_hits = hits_obj.get("hits", []) if isinstance(hits_obj, dict) else []
    total_obj = hits_obj.get("total", 0) if isinstance(hits_obj, dict) else 0
    total = total_obj.get("value", 0) if isinstance(total_obj, dict) else int(total_obj or 0)

    records = []
    for hit in raw_hits:
        if not isinstance(hit, dict):
            continue
        src = _extract_hit_source(hit)
        cid = str(src.get("complaint_id") or "").strip()
        narrative = (src.get("complaint_what_happened") or "").strip()
        if not cid or not narrative:
            continue
        records.append(
            {
                "complaint_id": cid,
                "date_received": src.get("date_received"),
                "product": src.get("product"),
                "sub_product": src.get("sub_product"),
                "issue": src.get("issue"),
                "sub_issue": src.get("sub_issue"),
                "company": src.get("company"),
                "state": src.get("state"),
                "submitted_via": src.get("submitted_via"),
                "timely": src.get("timely"),
                "complaint_what_happened": narrative,
            }
        )
    return records, total


def download_and_sample(
    cfg: AppConfig,
    sample_size: int | None = None,
    seed: int | None = None,
    pool_size: int = 6000,
    output_path: Path | None = None,
) -> Path:
    """Download a pool of CFPB complaints with narratives and sample N deterministically."""
    target_n = sample_size or cfg.cfpb.sample_size
    rng_seed = seed if seed is not None else cfg.project.random_seed
    out_file = output_path or resolve_path(cfg.cfpb.raw_output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # CFPB API caps frm + size at 10,000
    max_pool = min(max(pool_size, target_n), 10000)
    page_size = min(cfg.cfpb.page_size, 100)

    collected: dict[str, dict[str, Any]] = {}
    session = requests.Session()
    session.headers.update({"User-Agent": "TrustRouterResearch/0.1 (academic project)"})

    frm = 0
    total_available = None
    while len(collected) < max_pool and frm < 10000:
        records, total = fetch_cfpb_page(
            session=session,
            base_url=cfg.cfpb.api_base_url,
            product=cfg.cfpb.product,
            date_min=cfg.cfpb.date_received_min,
            date_max=cfg.cfpb.date_received_max,
            frm=frm,
            size=page_size,
            timeout=cfg.cfpb.request_timeout_sec,
        )
        if total_available is None:
            total_available = total
            print(f"CFPB API reports {total_available} matching complaints for '{cfg.cfpb.product}'.")

        if not records:
            break

        for rec in records:
            cid = rec["complaint_id"]
            if cid and cid not in collected:
                collected[cid] = rec

        frm += page_size
        if total_available and frm >= total_available:
            break
        time.sleep(0.15)  # polite rate limiting

    pool = list(collected.values())
    if len(pool) < target_n:
        print(f"Warning: collected {len(pool)} complaints, fewer than requested {target_n}.")
        sampled = pool
    else:
        # Sort by complaint_id before sampling so pool order is independent of API jitter
        pool.sort(key=lambda r: r["complaint_id"])
        rng = random.Random(rng_seed)
        sampled = rng.sample(pool, target_n)

    with out_file.open("w", encoding="utf-8") as f:
        for rec in sampled:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Saved {len(sampled)} sampled complaints (seed={rng_seed}) to {out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and sample CFPB complaints.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--sample-size", type=int, default=None, help="Number of complaints to sample")
    parser.add_argument("--pool-size", type=int, default=6000, help="Candidate pool size before sampling")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sampling")
    parser.add_argument("--output", type=str, default=None, help="Output JSONL path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.output) if args.output else None
    download_and_sample(
        cfg=cfg,
        sample_size=args.sample_size,
        seed=args.seed,
        pool_size=args.pool_size,
        output_path=out,
    )


if __name__ == "__main__":
    main()
