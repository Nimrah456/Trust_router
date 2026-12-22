"""Agreement-based confidence estimation and tuning-only routing threshold selection."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

from trust_router.config import AppConfig, load_config, resolve_path
from trust_router.db import get_connection


def _categorical_consensus(values: list[Any], total_runs: int) -> tuple[Any, float]:
    valid = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not valid or total_runs <= 0:
        return None, 0.0
    counts = Counter(valid)
    winner, count = counts.most_common(1)[0]
    return winner, round(count / total_runs, 6)


def amounts_match(a: float | None, b: float | None, rel_tol: float = 0.05, abs_tol: float = 1.0) -> bool:
    """Compare two optional dollar amounts with tolerance."""
    a_none = a is None or (isinstance(a, float) and np.isnan(a))
    b_none = b is None or (isinstance(b, float) and np.isnan(b))
    if a_none and b_none:
        return True
    if a_none != b_none:
        return False
    assert a is not None and b is not None
    return abs(float(a) - float(b)) <= max(abs_tol, rel_tol * max(abs(float(a)), abs(float(b))))


def _amount_consensus(values: list[Any], total_runs: int) -> tuple[float | None, float]:
    if total_runs <= 0:
        return None, 0.0
    norm: list[float | None] = []
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            norm.append(None)
        else:
            norm.append(float(v))

    if not norm:
        return None, 0.0

    # Find largest agreeing cluster
    best_cluster: list[float | None] = []
    for anchor in norm:
        cluster = [x for x in norm if amounts_match(anchor, x)]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster

    agree_score = round(len(best_cluster) / total_runs, 6)
    non_null = [x for x in best_cluster if x is not None]
    consensus = round(float(median(non_null)), 2) if non_null else None
    return consensus, agree_score


def aggregate_slm_runs(runs_df: pd.DataFrame, runs_per_complaint: int = 3) -> pd.DataFrame:
    """Aggregate repeated SLM runs into consensus predictions and agreement confidence."""
    if runs_df.empty:
        return pd.DataFrame()

    rows = []
    for (cid, model_name), grp in runs_df.groupby(["complaint_id", "model_name"]):
        valid_grp = grp[grp["valid_json"] == True]
        n_runs = max(runs_per_complaint, len(grp))

        pt_val, pt_agr = _categorical_consensus(valid_grp["problem_type"].tolist(), n_runs)
        cc_val, cc_agr = _categorical_consensus(valid_grp["contacted_company"].tolist(), n_runs)
        urg_val, urg_agr = _categorical_consensus(valid_grp["urgency"].tolist(), n_runs)
        amt_val, amt_agr = _amount_consensus(valid_grp["money_amount"].tolist(), n_runs)

        overall_conf = round(float(np.mean([pt_agr, cc_agr, urg_agr, amt_agr])), 6)
        rows.append(
            {
                "complaint_id": str(cid),
                "model_name": str(model_name),
                "pred_problem_type": pt_val,
                "pred_money_amount": amt_val,
                "pred_contacted_company": cc_val,
                "pred_urgency": urg_val,
                "problem_type_agreement": pt_agr,
                "money_amount_agreement": amt_agr,
                "contacted_company_agreement": cc_agr,
                "urgency_agreement": urg_agr,
                "overall_confidence": overall_conf,
            }
        )
    return pd.DataFrame(rows)


def is_case_correct(pred_row: pd.Series, label_row: pd.Series) -> bool:
    """Return True iff all 4 extracted fields match the human label."""
    if pred_row.get("pred_problem_type") != label_row.get("problem_type"):
        return False
    if pred_row.get("pred_contacted_company") != label_row.get("contacted_company"):
        return False
    if pred_row.get("pred_urgency") != label_row.get("urgency"):
        return False
    pred_amt = pred_row.get("pred_money_amount")
    true_amt = label_row.get("money_amount")
    return amounts_match(
        None if pd.isna(pred_amt) else float(pred_amt),
        None if pd.isna(true_amt) else float(true_amt),
    )


def select_threshold_on_tuning(
    agg_df: pd.DataFrame,
    complaints_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    max_error_rate: float = 0.05,
    min_cases: int = 20,
) -> tuple[float, pd.DataFrame]:
    """Select the lowest confidence threshold on tuning data with error <= max_error_rate."""
    primary = labels_df[labels_df["annotator_id"] == "primary"].copy()
    tuning_ids = set(complaints_df[complaints_df["split"] == "tuning"]["complaint_id"].astype(str))

    merged = agg_df[agg_df["complaint_id"].astype(str).isin(tuning_ids)].merge(
        primary, on="complaint_id", how="inner"
    )
    if merged.empty:
        raise ValueError("No labelled tuning cases available for threshold selection.")

    merged["is_correct"] = merged.apply(lambda r: is_case_correct(r, r), axis=1)

    candidates = sorted(set(merged["overall_confidence"].tolist()) | {1.0})
    curve_rows = []
    chosen = 1.0
    found = False

    for t in candidates:
        auto = merged[merged["overall_confidence"] >= t]
        n_auto = len(auto)
        share = n_auto / len(merged)
        err = 1.0 - float(auto["is_correct"].mean()) if n_auto > 0 else 0.0
        curve_rows.append(
            {
                "threshold": round(float(t), 6),
                "tuning_total": len(merged),
                "tuning_automated": n_auto,
                "automation_share": round(share, 4),
                "error_rate": round(err, 4),
            }
        )
        if not found and n_auto >= min(min_cases, len(merged)) and err <= max_error_rate:
            chosen = float(t)
            found = True

    return chosen, pd.DataFrame(curve_rows)


def apply_routing(agg_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Route cases with overall_confidence >= threshold to 'auto', else 'human_review'."""
    out = agg_df.copy()
    out["threshold_used"] = threshold
    out["routed_to"] = np.where(
        out["overall_confidence"] >= threshold, "auto", "human_review"
    )
    return out


def save_routing_decisions_db(cfg: AppConfig, df: pd.DataFrame) -> int:
    """Upsert routing decisions into PostgreSQL."""
    sql = """
        INSERT INTO routing_decisions (
            complaint_id, model_name,
            pred_problem_type, pred_money_amount, pred_contacted_company, pred_urgency,
            problem_type_agreement, money_amount_agreement,
            contacted_company_agreement, urgency_agreement,
            overall_confidence, threshold_used, routed_to
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (complaint_id, model_name) DO UPDATE SET
            pred_problem_type = EXCLUDED.pred_problem_type,
            pred_money_amount = EXCLUDED.pred_money_amount,
            pred_contacted_company = EXCLUDED.pred_contacted_company,
            pred_urgency = EXCLUDED.pred_urgency,
            problem_type_agreement = EXCLUDED.problem_type_agreement,
            money_amount_agreement = EXCLUDED.money_amount_agreement,
            contacted_company_agreement = EXCLUDED.contacted_company_agreement,
            urgency_agreement = EXCLUDED.urgency_agreement,
            overall_confidence = EXCLUDED.overall_confidence,
            threshold_used = EXCLUDED.threshold_used,
            routed_to = EXCLUDED.routed_to,
            created_at = NOW();
    """
    rows = []
    for _, r in df.iterrows():
        amt = None if pd.isna(r["pred_money_amount"]) else float(r["pred_money_amount"])
        rows.append(
            (
                str(r["complaint_id"]),
                str(r["model_name"]),
                r["pred_problem_type"],
                amt,
                r["pred_contacted_company"],
                r["pred_urgency"],
                float(r["problem_type_agreement"]),
                float(r["money_amount_agreement"]),
                float(r["contacted_company_agreement"]),
                float(r["urgency_agreement"]),
                float(r["overall_confidence"]),
                float(r["threshold_used"]),
                str(r["routed_to"]),
            )
        )
    with get_connection(cfg) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def load_slm_jsonl_dir(batch_dir: Path) -> pd.DataFrame:
    """Load all SLM extraction JSONL files from batch directory."""
    records = []
    for path in sorted(batch_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute agreement confidence and route complaints.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--complaints-csv", type=str, default="data/processed/complaints_clean.csv")
    parser.add_argument("--labels-csv", type=str, default="data/labels/human_labels.csv")
    parser.add_argument("--skip-db", action="store_true")
    args = parser.parse_args()

    cfg: AppConfig = load_config(args.config)
    complaints_df = pd.read_csv(resolve_path(args.complaints_csv), dtype={"complaint_id": str})
    labels_df = pd.read_csv(resolve_path(args.labels_csv), dtype={"complaint_id": str})
    runs_df = load_slm_jsonl_dir(resolve_path(cfg.ollama.batch_output_dir))
    if runs_df.empty:
        raise SystemExit("No SLM run files found. Run slm_extractor first.")

    agg_all = aggregate_slm_runs(runs_df, runs_per_complaint=cfg.ollama.runs_per_complaint)
    routed_parts = []
    curve_parts = []

    for model_name, model_agg in agg_all.groupby("model_name"):
        threshold, curve_df = select_threshold_on_tuning(
            agg_df=model_agg,
            complaints_df=complaints_df,
            labels_df=labels_df,
            max_error_rate=cfg.routing.max_allowed_error_rate,
            min_cases=cfg.routing.min_tuning_cases_for_threshold,
        )
        curve_df["model_name"] = model_name
        curve_parts.append(curve_df)
        routed = apply_routing(model_agg, threshold)
        routed_parts.append(routed)
        print(f"[{model_name}] Selected tuning threshold: {threshold:.4f}")

    routed_df = pd.concat(routed_parts, ignore_index=True)
    out_csv = resolve_path("data/processed/routing_decisions.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    routed_df.to_csv(out_csv, index=False)

    curve_all = pd.concat(curve_parts, ignore_index=True)
    curve_csv = resolve_path("data/processed/tuning_threshold_curve.csv")
    curve_all.to_csv(curve_csv, index=False)
    print(f"Saved routing decisions to {out_csv} and tuning curve to {curve_csv}")

    if not args.skip_db:
        n = save_routing_decisions_db(cfg, routed_df)
        print(f"Upserted {n} rows into PostgreSQL 'routing_decisions'.")


if __name__ == "__main__":
    main()
