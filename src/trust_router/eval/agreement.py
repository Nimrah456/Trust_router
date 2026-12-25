"""Compute inter-annotator agreement (Cohen's kappa & percent agreement) on overlap cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from trust_router.config import load_config, resolve_path
from trust_router.models.baseline import CLASSIFICATION_FIELDS
from trust_router.routing.confidence import amounts_match


def compute_inter_annotator_agreement(
    labels_df: pd.DataFrame,
    primary_id: str = "primary",
    secondary_id: str = "secondary",
) -> dict[str, Any]:
    """Compute percent agreement and Cohen's kappa on paired primary/secondary labels."""
    p_df = labels_df[labels_df["annotator_id"] == primary_id].drop_duplicates("complaint_id")
    s_df = labels_df[labels_df["annotator_id"] == secondary_id].drop_duplicates("complaint_id")
    paired = p_df.merge(s_df, on="complaint_id", suffixes=("_1", "_2"), how="inner")

    if paired.empty:
        return {"n_overlap": 0, "fields": {}, "money_amount_agreement": None}

    fields: dict[str, dict[str, float]] = {}
    for f in CLASSIFICATION_FIELDS:
        y1 = paired[f"{f}_1"].astype(str).tolist()
        y2 = paired[f"{f}_2"].astype(str).tolist()
        pct = float(sum(a == b for a, b in zip(y1, y2)) / len(paired))
        kappa = float(cohen_kappa_score(y1, y2)) if len(set(y1) | set(y2)) > 1 else 1.0
        fields[f] = {
            "percent_agreement": round(pct, 4),
            "cohens_kappa": round(kappa, 4),
        }

    amt_matches = [
        amounts_match(
            None if pd.isna(r["money_amount_1"]) else float(r["money_amount_1"]),
            None if pd.isna(r["money_amount_2"]) else float(r["money_amount_2"]),
        )
        for _, r in paired.iterrows()
    ]
    return {
        "n_overlap": int(len(paired)),
        "fields": fields,
        "money_amount_agreement": round(sum(amt_matches) / len(amt_matches), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute inter-annotator agreement.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--labels-csv", type=str, default="data/labels/human_labels.csv")
    parser.add_argument("--output", type=str, default="reports/inter_annotator_agreement.json")
    args = parser.parse_args()

    _ = load_config(args.config)
    labels_path = resolve_path(args.labels_csv)
    if not labels_path.exists():
        raise SystemExit(f"Labels file not found: {labels_path}")

    labels_df = pd.read_csv(labels_path, dtype={"complaint_id": str})
    report = compute_inter_annotator_agreement(labels_df)
    out_path = resolve_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved inter-annotator agreement report ({report['n_overlap']} overlap cases) to {out_path}")


if __name__ == "__main__":
    main()
