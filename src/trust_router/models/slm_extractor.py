"""Resumable Ollama SLM extractor with Pydantic JSON validation and retries."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from pydantic import ValidationError

from trust_router.config import AppConfig, load_config, resolve_path
from trust_router.db import get_connection
from trust_router.schemas import ComplaintExtraction

SYSTEM_PROMPT = """You are a financial complaint triage assistant.
Extract structured facts from the consumer credit card complaint narrative and return ONLY valid JSON matching the schema.

Allowed values:
- problem_type: one of
  "billing_or_fee_dispute", "fraud_or_unauthorized", "account_closure_or_access",
  "customer_service_or_communication", "credit_reporting_or_collections",
  "rewards_or_terms", "other"
- money_amount: non-negative number (USD) of the disputed or harm amount, or null if not stated.
- contacted_company: "yes" (explicitly contacted company before complaining), "no" (explicitly did not), or "unclear".
- urgency: "high" (active fraud/identity theft, frozen/closed account blocking access, imminent collections/default/credit damage, or severe time-critical harm) or "normal".
"""


def strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown ```json ... ``` fences from model output."""
    text = raw_text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def parse_and_validate(raw_text: str) -> ComplaintExtraction:
    """Parse JSON string and validate against ComplaintExtraction schema."""
    cleaned = strip_json_fences(raw_text)
    return ComplaintExtraction.model_validate_json(cleaned)


def call_ollama_extract(
    base_url: str,
    model_name: str,
    narrative: str,
    temperature: float,
    seed: int,
    timeout_sec: int = 120,
) -> tuple[str, float]:
    """Call Ollama /api/chat with structured JSON schema and return (content, latency_ms)."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Complaint narrative:\n{narrative}"},
        ],
        "stream": False,
        "format": ComplaintExtraction.model_json_schema(),
        "options": {
            "temperature": temperature,
            "seed": seed,
        },
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout_sec)
    resp.raise_for_status()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    content = data.get("message", {}).get("content", "")
    return content, round(latency_ms, 2)


def extract_with_retries(
    base_url: str,
    model_name: str,
    narrative: str,
    temperature: float,
    seed: int,
    max_retries: int = 3,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Run extraction with retries on network, JSON, or Pydantic validation failures."""
    last_err = ""
    raw_content = ""
    latency_ms = 0.0

    for attempt in range(1, max_retries + 1):
        try:
            raw_content, latency_ms = call_ollama_extract(
                base_url=base_url,
                model_name=model_name,
                narrative=narrative,
                temperature=temperature,
                seed=seed + (attempt - 1) * 1000,
                timeout_sec=timeout_sec,
            )
            parsed = parse_and_validate(raw_content)
            return {
                "valid_json": True,
                "problem_type": parsed.problem_type,
                "money_amount": parsed.money_amount,
                "contacted_company": parsed.contacted_company,
                "urgency": parsed.urgency,
                "raw_json": parsed.model_dump(),
                "latency_ms": latency_ms,
                "error_message": None,
            }
        except (requests.RequestException, ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_err = f"Attempt {attempt}/{max_retries}: {type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(2**attempt, 8))

    return {
        "valid_json": False,
        "problem_type": None,
        "money_amount": None,
        "contacted_company": None,
        "urgency": None,
        "raw_json": {"raw_text": raw_content} if raw_content else None,
        "latency_ms": latency_ms,
        "error_message": last_err,
    }


def _safe_filename(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_name)


def load_completed_keys(batch_file: Path) -> set[tuple[str, str, int]]:
    """Read already-completed valid runs from JSONL for resumability."""
    completed: set[tuple[str, str, int]] = set()
    if not batch_file.exists():
        return completed
    with batch_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("valid_json"):
                    completed.add(
                        (str(rec["complaint_id"]), str(rec["model_name"]), int(rec["run_index"]))
                    )
            except json.JSONDecodeError:
                continue
    return completed


def upsert_slm_run_db(cfg: AppConfig, record: dict[str, Any]) -> None:
    """Insert or update a single SLM run in PostgreSQL."""
    sql = """
        INSERT INTO slm_runs (
            complaint_id, model_name, run_index,
            problem_type, money_amount, contacted_company, urgency,
            raw_json, valid_json, latency_ms, error_message
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (complaint_id, model_name, run_index) DO UPDATE SET
            problem_type = EXCLUDED.problem_type,
            money_amount = EXCLUDED.money_amount,
            contacted_company = EXCLUDED.contacted_company,
            urgency = EXCLUDED.urgency,
            raw_json = EXCLUDED.raw_json,
            valid_json = EXCLUDED.valid_json,
            latency_ms = EXCLUDED.latency_ms,
            error_message = EXCLUDED.error_message,
            created_at = NOW();
    """
    raw_json_str = json.dumps(record["raw_json"]) if record["raw_json"] is not None else None
    with get_connection(cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    record["complaint_id"],
                    record["model_name"],
                    record["run_index"],
                    record["problem_type"],
                    record["money_amount"],
                    record["contacted_company"],
                    record["urgency"],
                    raw_json_str,
                    record["valid_json"],
                    record["latency_ms"],
                    record["error_message"],
                ),
            )
        conn.commit()


def check_ollama_model_available(
    base_url: str,
    model_name: str,
    timeout_sec: int = 10,
) -> tuple[bool, list[str]]:
    """Query Ollama /api/tags to verify server reachability and model availability."""
    url = f"{base_url.rstrip('/')}/api/tags"
    resp = requests.get(url, timeout=timeout_sec)
    resp.raise_for_status()
    models = resp.json().get("models", [])
    installed = [str(m.get("name", "")) for m in models if isinstance(m, dict)]
    available = any(
        tag == model_name or tag.split(":")[0] == model_name
        for tag in installed
    )
    return available, installed


def run_batch_extraction(
    cfg: AppConfig,
    model_name: str,
    complaints_df: pd.DataFrame,
    splits: tuple[str, ...] = ("tuning", "test"),
    skip_db: bool = False,
    verify_model: bool = True,
) -> Path:
    """Run resumable multi-run extraction for a given Ollama model."""
    if verify_model:
        ok, installed = check_ollama_model_available(cfg.ollama.base_url, model_name)
        if not ok:
            raise RuntimeError(
                f"Ollama model '{model_name}' not found on {cfg.ollama.base_url}. "
                f"Installed tags: {installed}. Run `ollama pull {model_name}` first."
            )

    out_dir = resolve_path(cfg.ollama.batch_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_file = out_dir / f"{_safe_filename(model_name)}.jsonl"

    target_df = complaints_df[complaints_df["split"].isin(splits)].copy()
    completed = load_completed_keys(batch_file)
    total_tasks = len(target_df) * cfg.ollama.runs_per_complaint
    print(
        f"[{model_name}] Target rows: {len(target_df)} x {cfg.ollama.runs_per_complaint} runs "
        f"= {total_tasks} tasks ({len(completed)} already completed)."
    )

    with batch_file.open("a", encoding="utf-8") as f:
        for _, row in target_df.iterrows():
            cid = str(row["complaint_id"])
            narrative = str(row["narrative_clean"])
            for run_idx in range(1, cfg.ollama.runs_per_complaint + 1):
                if (cid, model_name, run_idx) in completed:
                    continue
                res = extract_with_retries(
                    base_url=cfg.ollama.base_url,
                    model_name=model_name,
                    narrative=narrative,
                    temperature=cfg.ollama.temperature,
                    seed=cfg.project.random_seed + run_idx,
                    max_retries=cfg.ollama.max_retries,
                    timeout_sec=cfg.ollama.timeout_sec,
                )
                record = {
                    "complaint_id": cid,
                    "model_name": model_name,
                    "run_index": run_idx,
                    **res,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                if not skip_db:
                    upsert_slm_run_db(cfg, record)

    return batch_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ollama SLM extraction in resumable batches.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--model-key",
        choices=["qwen", "gemma", "both"],
        default="both",
        help="Which configured model to run",
    )
    parser.add_argument("--complaints-csv", type=str, default="data/processed/complaints_clean.csv")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["tuning", "test"],
        help="Splits to process (e.g., tuning test unlabelled)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for smoke tests")
    parser.add_argument("--skip-db", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = pd.read_csv(resolve_path(args.complaints_csv), dtype={"complaint_id": str})
    if args.limit:
        df = df[df["split"].isin(args.splits)].head(args.limit)

    models_to_run = []
    if args.model_key in ("qwen", "both"):
        models_to_run.append(cfg.ollama.models.qwen)
    if args.model_key in ("gemma", "both"):
        models_to_run.append(cfg.ollama.models.gemma)

    for m in models_to_run:
        run_batch_extraction(
            cfg=cfg,
            model_name=m,
            complaints_df=df,
            splits=tuple(args.splits),
            skip_db=args.skip_db,
        )


if __name__ == "__main__":
    main()
