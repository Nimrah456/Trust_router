"""End-to-end evaluation on the 300 locked test cases (never tuned on)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trust_router.config import AppConfig, load_config, resolve_path
from trust_router.eval.metrics import (
    bootstrap_ci,
    classification_metrics,
    expected_calibration_error,
    mcnemar_test,
)
from trust_router.models.baseline import CLASSIFICATION_FIELDS
from trust_router.routing.confidence import is_case_correct


def evaluate_locked_test(
    cfg: AppConfig,
    complaints_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    routing_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate all models on the 300 locked test cases and return structured metrics."""
    primary = labels_df[labels_df["annotator_id"] == "primary"].copy()
    test_complaints = complaints_df[complaints_df["split"] == "test"].copy()
    test_gt = test_complaints.merge(primary, on="complaint_id", how="inner")

    if test_gt.empty:
        raise ValueError("No labelled 'test' cases found for evaluation.")

    results: dict[str, Any] = {
        "n_test_labelled": len(test_gt),
        "models": {},
    }

    if baseline_df is not None and not baseline_df.empty:
        base_merged = test_gt.merge(baseline_df, on="complaint_id", how="inner")
        base_fields = {}
        for f in CLASSIFICATION_FIELDS:
            y_t = base_merged[f].astype(str).tolist()
            y_p = base_merged[f"pred_{f}"].astype(str).tolist()
            base_fields[f] = classification_metrics(y_t, y_p)
        results["baseline"] = {"fields": base_fields}

    for model_name, m_df in routing_df.groupby("model_name"):
        merged = test_gt.merge(m_df, on="complaint_id", how="inner")
        if merged.empty:
            continue

        merged["is_correct"] = merged.apply(lambda r: is_case_correct(r, r), axis=1)

        # Per-field P / R / Macro-F1 + bootstrap CI on macro-F1
        field_stats: dict[str, Any] = {}
        mcnemar_vs_baseline: dict[str, Any] = {}

        for f in CLASSIFICATION_FIELDS:
            y_t = merged[f].astype(str).tolist()
            y_p = merged[f"pred_{f}"].fillna("missing").astype(str).tolist()
            metrics = classification_metrics(y_t, y_p)
            pt, lo, hi = bootstrap_ci(
                merged,
                lambda d, fld=f: classification_metrics(
                    d[fld].astype(str).tolist(),
                    d[f"pred_{fld}"].fillna("missing").astype(str).tolist(),
                )["macro_f1"],
                n_iter=cfg.evaluation.bootstrap_iterations,
                confidence=cfg.evaluation.confidence_level,
                seed=cfg.project.random_seed,
            )
            metrics["macro_f1_ci95"] = [lo, hi]
            field_stats[f] = metrics

            if baseline_df is not None and not baseline_df.empty:
                paired = merged.merge(
                    baseline_df[["complaint_id", f"pred_{f}"]].rename(
                        columns={f"pred_{f}": f"base_pred_{f}"}
                    ),
                    on="complaint_id",
                    how="inner",
                )
                mcnemar_vs_baseline[f] = mcnemar_test(
                    paired[f].astype(str).tolist(),
                    paired[f"pred_{f}"].fillna("missing").astype(str).tolist(),
                    paired[f"base_pred_{f}"].fillna("missing").astype(str).tolist(),
                )

        # Routing performance & bootstrap CIs
        auto_share, auto_lo, auto_hi = bootstrap_ci(
            merged,
            lambda d: float((d["routed_to"] == "auto").mean()),
            n_iter=cfg.evaluation.bootstrap_iterations,
            confidence=cfg.evaluation.confidence_level,
            seed=cfg.project.random_seed,
        )

        def _auto_err(d: pd.DataFrame) -> float:
            sub = d[d["routed_to"] == "auto"]
            return 1.0 - float(sub["is_correct"].mean()) if len(sub) > 0 else 0.0

        auto_err, err_lo, err_hi = bootstrap_ci(
            merged,
            _auto_err,
            n_iter=cfg.evaluation.bootstrap_iterations,
            confidence=cfg.evaluation.confidence_level,
            seed=cfg.project.random_seed,
        )

        # Calibration (ECE)
        ece, rel_df = expected_calibration_error(
            merged["overall_confidence"].to_numpy(dtype=float),
            merged["is_correct"].to_numpy(dtype=float),
            n_bins=5,
        )

        # Subgroup error rates by text length and redaction
        short_mask = merged["word_count"] <= cfg.evaluation.short_text_max_words
        long_mask = merged["word_count"] >= cfg.evaluation.long_text_min_words
        med_mask = (~short_mask) & (~long_mask)
        heavy_red_mask = merged["redaction_ratio"] >= cfg.evaluation.heavy_redaction_min_ratio

        subgroups = {
            "short_text": _subgroup_stats(merged[short_mask]),
            "medium_text": _subgroup_stats(merged[med_mask]),
            "long_text": _subgroup_stats(merged[long_mask]),
            "heavy_redaction": _subgroup_stats(merged[heavy_red_mask]),
            "low_or_no_redaction": _subgroup_stats(merged[~heavy_red_mask]),
        }

        results["models"][str(model_name)] = {
            "threshold_used": float(merged["threshold_used"].iloc[0]),
            "overall_exact_accuracy": round(float(merged["is_correct"].mean()), 4),
            "automated_share": auto_share,
            "automated_share_ci95": [auto_lo, auto_hi],
            "automated_error_rate": auto_err,
            "automated_error_rate_ci95": [err_lo, err_hi],
            "ece": ece,
            "reliability_bins": rel_df.to_dict(orient="records"),
            "fields": field_stats,
            "mcnemar_vs_baseline": mcnemar_vs_baseline,
            "subgroups": subgroups,
        }

    return results


def _subgroup_stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"count": 0, "error_rate": None}
    return {
        "count": int(len(df)),
        "error_rate": round(1.0 - float(df["is_correct"].mean()), 4),
    }


def write_evaluation_report(results: dict[str, Any], out_md: Path) -> None:
    """Render evaluation metrics into a concise markdown report."""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Trust Router — Locked Test Evaluation Report",
        "",
        f"- Locked test cases evaluated: **{results['n_test_labelled']}**",
        "",
    ]

    if "baseline" in results:
        lines.extend(["## 1. TF-IDF + Logistic Regression Baseline", ""])
        lines.append("| Field | Accuracy | Macro Precision | Macro Recall | Macro F1 |")
        lines.append("|---|---:|---:|---:|---:|")
        for f, m in results["baseline"]["fields"].items():
            lines.append(
                f"| `{f}` | {m['accuracy']:.3f} | {m['macro_precision']:.3f} | "
                f"{m['macro_recall']:.3f} | {m['macro_f1']:.3f} |"
            )
        lines.append("")

    for model_name, mdata in results["models"].items():
        lines.extend(
            [
                f"## Model: `{model_name}`",
                f"- Tuning-selected confidence threshold: **{mdata['threshold_used']:.4f}**",
                f"- Overall exact-case accuracy (all 4 fields): **{mdata['overall_exact_accuracy']:.1%}**",
                f"- Automated share: **{mdata['automated_share']:.1%}** "
                f"(95% CI: [{mdata['automated_share_ci95'][0]:.1%}, {mdata['automated_share_ci95'][1]:.1%}])",
                f"- Error rate on automated cases: **{mdata['automated_error_rate']:.1%}** "
                f"(95% CI: [{mdata['automated_error_rate_ci95'][0]:.1%}, {mdata['automated_error_rate_ci95'][1]:.1%}])",
                f"- Expected Calibration Error (ECE): **{mdata['ece']:.4f}**",
                "",
                "### Per-Field Classification Metrics",
                "| Field | Accuracy | Macro P | Macro R | Macro F1 (95% CI) |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for f, fm in mdata["fields"].items():
            ci = fm["macro_f1_ci95"]
            lines.append(
                f"| `{f}` | {fm['accuracy']:.3f} | {fm['macro_precision']:.3f} | "
                f"{fm['macro_recall']:.3f} | {fm['macro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] |"
            )

        if mdata["mcnemar_vs_baseline"]:
            lines.extend(["", "### McNemar's Test vs Baseline", "| Field | SLM-only | Base-only | p-value |", "|---|---:|---:|---:|"])
            for f, mc in mdata["mcnemar_vs_baseline"].items():
                lines.append(
                    f"| `{f}` | {mc['a_only_correct']} | {mc['b_only_correct']} | {mc['p_value']:.4f} |"
                )

        lines.extend(["", "### Subgroup Error Analysis", "| Subgroup | Count | Error Rate |", "|---|---:|---:|"])
        for sg, sv in mdata["subgroups"].items():
            err_str = f"{sv['error_rate']:.1%}" if sv["error_rate"] is not None else "N/A"
            lines.append(f"| `{sg}` | {sv['count']} | {err_str} |")
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline and SLMs on locked test set.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--complaints-csv", type=str, default="data/processed/complaints_clean.csv")
    parser.add_argument("--labels-csv", type=str, default="data/labels/human_labels.csv")
    parser.add_argument("--routing-csv", type=str, default="data/processed/routing_decisions.csv")
    parser.add_argument("--baseline-csv", type=str, default="data/processed/baseline_predictions.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    complaints_df = pd.read_csv(resolve_path(args.complaints_csv), dtype={"complaint_id": str})
    labels_df = pd.read_csv(resolve_path(args.labels_csv), dtype={"complaint_id": str})
    routing_df = pd.read_csv(resolve_path(args.routing_csv), dtype={"complaint_id": str})
    base_path = resolve_path(args.baseline_csv)
    baseline_df = pd.read_csv(base_path, dtype={"complaint_id": str}) if base_path.exists() else None

    results = evaluate_locked_test(cfg, complaints_df, labels_df, routing_df, baseline_df)

    report_dir = resolve_path(cfg.evaluation.report_output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    json_out = report_dir / "evaluation_metrics.json"
    md_out = report_dir / "evaluation_report.md"

    json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_evaluation_report(results, md_out)
    print(f"Saved evaluation results to {json_out} and {md_out}")


if __name__ == "__main__":
    main()
