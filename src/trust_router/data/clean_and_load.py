"""Clean, deduplicate, split (200 tuning / 300 test), and load complaints into PostgreSQL."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

from trust_router.config import AppConfig, load_config, resolve_path
from trust_router.db import get_connection, init_schema

# CFPB redacts PII using sequences of X (e.g., XXXX, XX/XX/XXXX, XXXX-XXXX)
REDACTION_PATTERN = re.compile(r"\bX{2,}(?:[/\-]X{2,})*\b", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_narrative(text: str) -> str:
    """Normalize whitespace and strip control characters while preserving redaction markers."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def compute_redaction_stats(text: str) -> tuple[int, float]:
    """Count CFPB X-redaction tokens and compute ratio relative to total word count."""
    tokens = text.split()
    if not tokens:
        return 0, 0.0
    redactions = REDACTION_PATTERN.findall(text)
    count = len(redactions)
    ratio = round(count / len(tokens), 6)
    return count, ratio


def narrative_hash(text: str) -> str:
    """Compute SHA-256 hash of lowercased, punctuation-normalized narrative."""
    norm = re.sub(r"[^a-z0-9\s]", "", text.lower())
    norm = WHITESPACE_PATTERN.sub(" ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _shingles(text: str, k: int = 5) -> set[str]:
    words = re.sub(r"[^a-z0-9\s]", "", text.lower()).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def detect_duplicates_and_templates(
    df: pd.DataFrame, jaccard_threshold: float = 0.90
) -> pd.DataFrame:
    """Flag exact duplicates (by hash) and near-duplicate template letters (5-shingle Jaccard)."""
    df = df.copy()
    df["is_exact_duplicate"] = df.duplicated(subset=["narrative_hash"], keep="first")

    # Near-duplicate template check among non-exact-duplicate records
    # Bucket by approximate word-count band to keep pairwise comparison fast
    df["is_template_duplicate"] = False
    unique_idx = df.index[~df["is_exact_duplicate"]].tolist()
    shingle_cache: dict[int, set[str]] = {
        idx: _shingles(df.at[idx, "narrative_clean"]) for idx in unique_idx
    }

    accepted_by_band: dict[int, list[int]] = {}
    for idx in unique_idx:
        wc = int(df.at[idx, "word_count"])
        band = wc // 25
        s_curr = shingle_cache[idx]
        is_tmpl = False
        for b in (band - 1, band, band + 1):
            for prev_idx in accepted_by_band.get(b, []):
                if _jaccard(s_curr, shingle_cache[prev_idx]) >= jaccard_threshold:
                    is_tmpl = True
                    break
            if is_tmpl:
                break
        if is_tmpl:
            df.at[idx, "is_template_duplicate"] = True
        else:
            accepted_by_band.setdefault(band, []).append(idx)

    return df


def assign_splits(
    df: pd.DataFrame,
    tuning_size: int,
    test_size: int,
    agreement_overlap_size: int,
    seed: int,
) -> pd.DataFrame:
    """Deterministically assign 'tuning' (200), 'test' (300), and 'unlabelled' splits."""
    df = df.copy()
    df["split"] = "unlabelled"
    df["in_agreement_sample"] = False

    eligible = df.index[(~df["is_exact_duplicate"]) & (~df["is_template_duplicate"])].tolist()
    eligible.sort(key=lambda idx: str(df.at[idx, "complaint_id"]))

    rng = random.Random(seed)
    rng.shuffle(eligible)

    n_tune = min(tuning_size, len(eligible))
    n_test = min(test_size, max(0, len(eligible) - n_tune))

    tune_idx = eligible[:n_tune]
    test_idx = eligible[n_tune : n_tune + n_test]

    df.loc[tune_idx, "split"] = "tuning"
    df.loc[test_idx, "split"] = "test"

    # Second-annotator agreement overlap (100 cases drawn from labelled pool)
    labelled_pool = tune_idx + test_idx
    n_agree = min(agreement_overlap_size, len(labelled_pool))
    agree_idx = rng.sample(labelled_pool, n_agree) if n_agree > 0 else []
    df.loc[agree_idx, "in_agreement_sample"] = True

    return df


def process_raw_complaints(cfg: AppConfig, raw_path: Path | None = None) -> pd.DataFrame:
    """Load raw JSONL, skip malformed records safely, clean text, deduplicate, and split."""
    src = raw_path or resolve_path(cfg.cfpb.raw_output_path)
    if not src.exists():
        raise FileNotFoundError(f"Raw complaints file not found: {src}")

    records: list[dict[str, Any]] = []
    malformed_lines = 0
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict) or not str(rec.get("complaint_id") or "").strip():
                    malformed_lines += 1
                    continue
                records.append(rec)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue

    if malformed_lines:
        print(f"Warning: skipped {malformed_lines} malformed or ID-less JSONL lines in {src}")

    rows = []
    for rec in records:
        raw_text = rec.get("complaint_what_happened", "") or ""
        if not isinstance(raw_text, str):
            continue
        cleaned = clean_narrative(raw_text)
        if len(cleaned) < cfg.dataset.min_narrative_chars:
            continue
        words = cleaned.split()
        red_count, red_ratio = compute_redaction_stats(cleaned)
        rows.append(
            {
                "complaint_id": str(rec["complaint_id"]).strip(),
                "date_received": rec.get("date_received"),
                "product": rec.get("product"),
                "sub_product": rec.get("sub_product"),
                "issue": rec.get("issue"),
                "sub_issue": rec.get("sub_issue"),
                "company": rec.get("company"),
                "state": rec.get("state"),
                "submitted_via": rec.get("submitted_via"),
                "timely_response": rec.get("timely"),
                "narrative": raw_text,
                "narrative_clean": cleaned,
                "narrative_hash": narrative_hash(cleaned),
                "word_count": len(words),
                "char_count": len(cleaned),
                "redaction_token_count": red_count,
                "redaction_ratio": red_ratio,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "complaint_id",
                "date_received",
                "product",
                "sub_product",
                "issue",
                "sub_issue",
                "company",
                "state",
                "submitted_via",
                "timely_response",
                "narrative",
                "narrative_clean",
                "narrative_hash",
                "word_count",
                "char_count",
                "redaction_token_count",
                "redaction_ratio",
                "is_exact_duplicate",
                "is_template_duplicate",
                "split",
                "in_agreement_sample",
            ]
        )

    df = pd.DataFrame(rows)

    df = df.drop_duplicates(subset=["complaint_id"], keep="first").reset_index(drop=True)
    df = detect_duplicates_and_templates(
        df, jaccard_threshold=cfg.dataset.template_jaccard_threshold
    )
    df = assign_splits(
        df=df,
        tuning_size=cfg.dataset.tuning_size,
        test_size=cfg.dataset.test_size,
        agreement_overlap_size=cfg.dataset.agreement_overlap_size,
        seed=cfg.project.random_seed,
    )
    return df


def load_to_postgres(cfg: AppConfig, df: pd.DataFrame) -> int:
    """Upsert cleaned complaints into PostgreSQL."""
    init_schema(cfg)
    cols = [
        "complaint_id",
        "date_received",
        "product",
        "sub_product",
        "issue",
        "sub_issue",
        "company",
        "state",
        "submitted_via",
        "timely_response",
        "narrative",
        "narrative_clean",
        "narrative_hash",
        "word_count",
        "char_count",
        "redaction_token_count",
        "redaction_ratio",
        "is_exact_duplicate",
        "is_template_duplicate",
        "split",
        "in_agreement_sample",
    ]
    placeholders = ", ".join(["%s"] * len(cols))
    col_names = ", ".join(cols)
    sql = (
        f"INSERT INTO complaints ({col_names}) VALUES ({placeholders}) "
        "ON CONFLICT (complaint_id) DO UPDATE SET "
        "narrative_clean = EXCLUDED.narrative_clean, "
        "narrative_hash = EXCLUDED.narrative_hash, "
        "word_count = EXCLUDED.word_count, "
        "char_count = EXCLUDED.char_count, "
        "redaction_token_count = EXCLUDED.redaction_token_count, "
        "redaction_ratio = EXCLUDED.redaction_ratio, "
        "is_exact_duplicate = EXCLUDED.is_exact_duplicate, "
        "is_template_duplicate = EXCLUDED.is_template_duplicate, "
        "split = EXCLUDED.split, "
        "in_agreement_sample = EXCLUDED.in_agreement_sample;"
    )

    data_tuples = []
    for _, row in df[cols].iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                vals.append(None)
            elif hasattr(v, "item"):
                vals.append(v.item())
            else:
                vals.append(v)
        data_tuples.append(tuple(vals))

    with get_connection(cfg) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, data_tuples)
        conn.commit()
    return len(data_tuples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and load complaints.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--raw-path", type=str, default=None)
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Only write processed CSV without connecting to PostgreSQL",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw = Path(args.raw_path) if args.raw_path else None
    df = process_raw_complaints(cfg, raw)

    out_csv = resolve_path("data/processed/complaints_clean.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} cleaned complaints to {out_csv}")
    if df.empty:
        print("Warning: dataset is empty; skipping duplicate summary and PostgreSQL load.")
        return

    print(
        f"Exact duplicates: {int(df['is_exact_duplicate'].sum())}, "
        f"Template duplicates: {int(df['is_template_duplicate'].sum())}"
    )
    print("Split counts:", df["split"].value_counts().to_dict())

    if not args.skip_db:
        n = load_to_postgres(cfg, df)
        print(f"Loaded {n} rows into PostgreSQL table 'complaints'.")


if __name__ == "__main__":
    main()
