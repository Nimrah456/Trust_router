"""TF-IDF + Logistic Regression baseline trained strictly on the tuning split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from trust_router.config import AppConfig, load_config, resolve_path
from trust_router.db import get_connection

CLASSIFICATION_FIELDS = ("problem_type", "contacted_company", "urgency")


def build_tfidf_logreg_pipeline(seed: int = 42) -> Pipeline:
    """Create a TF-IDF + balanced Logistic Regression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def train_baseline(
    complaints_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Pipeline]:
    """Fit one TF-IDF + LogReg classifier per classification field on tuning data only."""
    merged = complaints_df.merge(
        labels_df[labels_df["annotator_id"] == "primary"],
        on="complaint_id",
        how="inner",
    )
    train_df = merged[merged["split"] == "tuning"].copy()
    if train_df.empty:
        raise ValueError("No labelled 'tuning' cases found to train baseline.")

    models: dict[str, Pipeline] = {}
    texts = train_df["narrative_clean"].astype(str).tolist()
    for field in CLASSIFICATION_FIELDS:
        y = train_df[field].astype(str).tolist()
        if len(set(y)) < 2:
            raise ValueError(f"Field '{field}' needs at least 2 distinct classes in tuning set.")
        pipe = build_tfidf_logreg_pipeline(seed=seed)
        pipe.fit(texts, y)
        models[field] = pipe
    return models


def predict_baseline(
    models: dict[str, Pipeline],
    complaints_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate predictions and max class probabilities for all complaints."""
    texts = complaints_df["narrative_clean"].astype(str).tolist()
    out = pd.DataFrame({"complaint_id": complaints_df["complaint_id"].astype(str)})
    out["model_name"] = "tfidf_logreg"

    for field, pipe in models.items():
        preds = pipe.predict(texts)
        probs = pipe.predict_proba(texts)
        out[f"pred_{field}"] = preds
        out[f"prob_{field}"] = np.max(probs, axis=1)
    return out


def save_baseline_predictions_db(cfg: AppConfig, pred_df: pd.DataFrame) -> int:
    """Upsert baseline predictions into PostgreSQL."""
    sql = """
        INSERT INTO baseline_predictions (
            complaint_id, model_name,
            pred_problem_type, prob_problem_type,
            pred_contacted_company, prob_contacted_company,
            pred_urgency, prob_urgency
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (complaint_id, model_name) DO UPDATE SET
            pred_problem_type = EXCLUDED.pred_problem_type,
            prob_problem_type = EXCLUDED.prob_problem_type,
            pred_contacted_company = EXCLUDED.pred_contacted_company,
            prob_contacted_company = EXCLUDED.prob_contacted_company,
            pred_urgency = EXCLUDED.pred_urgency,
            prob_urgency = EXCLUDED.prob_urgency,
            created_at = NOW();
    """
    rows: list[tuple[Any, ...]] = []
    for _, r in pred_df.iterrows():
        rows.append(
            (
                str(r["complaint_id"]),
                str(r["model_name"]),
                str(r["pred_problem_type"]),
                float(r["prob_problem_type"]),
                str(r["pred_contacted_company"]),
                float(r["prob_contacted_company"]),
                str(r["pred_urgency"]),
                float(r["prob_urgency"]),
            )
        )
    with get_connection(cfg) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & run TF-IDF + LogReg baseline.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--complaints-csv", type=str, default="data/processed/complaints_clean.csv")
    parser.add_argument("--labels-csv", type=str, default="data/labels/human_labels.csv")
    parser.add_argument("--skip-db", action="store_true")
    args = parser.parse_args()

    cfg: AppConfig = load_config(args.config)
    complaints_df = pd.read_csv(resolve_path(args.complaints_csv), dtype={"complaint_id": str})
    labels_df = pd.read_csv(resolve_path(args.labels_csv), dtype={"complaint_id": str})

    models = train_baseline(complaints_df, labels_df, seed=cfg.project.random_seed)
    model_path = resolve_path("data/processed/baseline_model.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_path)
    print(f"Saved baseline model bundle to {model_path}")

    preds_df = predict_baseline(models, complaints_df)
    pred_path = resolve_path("data/processed/baseline_predictions.csv")
    preds_df.to_csv(pred_path, index=False)
    print(f"Saved {len(preds_df)} baseline predictions to {pred_path}")

    if not args.skip_db:
        n = save_baseline_predictions_db(cfg, preds_df)
        print(f"Upserted {n} rows into PostgreSQL 'baseline_predictions'.")


if __name__ == "__main__":
    main()
