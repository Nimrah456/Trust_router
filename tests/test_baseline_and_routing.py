"""Unit tests for baseline, SLM JSON parsing, routing, and evaluation (fake data only)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd

from trust_router.config import load_config
from trust_router.eval.evaluate import evaluate_locked_test
from trust_router.eval.metrics import (
    bootstrap_ci,
    classification_metrics,
    expected_calibration_error,
    mcnemar_test,
)
from trust_router.models.baseline import predict_baseline, train_baseline
from trust_router.models.slm_extractor import extract_with_retries, parse_and_validate
from trust_router.routing.confidence import (
    aggregate_slm_runs,
    apply_routing,
    select_threshold_on_tuning,
)


def _make_fake_dataset():
    """Create clearly marked FAKE tuning and test rows for unit testing."""
    complaints = []
    labels = []
    for i in range(20):
        split = "tuning" if i < 10 else "test"
        is_fraud = i % 2 == 0
        text = (
            f"FAKE-{i}: Unauthorized fraud charge of $200 on my stolen card, called bank."
            if is_fraud
            else f"FAKE-{i}: Unexpected $35 late fee on billing statement, no call yet."
        )
        complaints.append(
            {
                "complaint_id": f"FAKE-{i:03d}",
                "narrative_clean": text,
                "word_count": 12 if i % 3 == 0 else 220,
                "redaction_ratio": 0.08 if i % 4 == 0 else 0.0,
                "split": split,
            }
        )
        labels.append(
            {
                "complaint_id": f"FAKE-{i:03d}",
                "annotator_id": "primary",
                "problem_type": "fraud_or_unauthorized" if is_fraud else "billing_or_fee_dispute",
                "money_amount": 200.0 if is_fraud else 35.0,
                "contacted_company": "yes" if is_fraud else "no",
                "urgency": "high" if is_fraud else "normal",
            }
        )
    return pd.DataFrame(complaints), pd.DataFrame(labels)


def test_parse_and_validate_with_fences():
    raw = """```json
    {"problem_type": "fraud_or_unauthorized", "money_amount": 150, "contacted_company": "yes", "urgency": "high"}
    ```"""
    parsed = parse_and_validate(raw)
    assert parsed.problem_type == "fraud_or_unauthorized"
    assert parsed.money_amount == 150.0


def test_extract_with_retries_recovers_from_bad_json():
    responses = [
        ("not valid json", 10.0),
        ('{"problem_type": "other", "money_amount": null, "contacted_company": "unclear", "urgency": "normal"}', 12.0),
    ]
    with patch("trust_router.models.slm_extractor.call_ollama_extract", side_effect=responses):
        res = extract_with_retries(
            base_url="http://localhost:11434",
            model_name="fake-model",
            narrative="Fake complaint",
            temperature=0.3,
            seed=42,
            max_retries=2,
        )
    assert res["valid_json"] is True
    assert res["problem_type"] == "other"


def test_baseline_routing_and_evaluation_pipeline():
    cfg = load_config()
    complaints_df, labels_df = _make_fake_dataset()

    models = train_baseline(complaints_df, labels_df, seed=42)
    base_preds = predict_baseline(models, complaints_df)
    assert len(base_preds) == len(complaints_df)

    # Fake 3-run SLM outputs
    run_rows = []
    for _, lbl in labels_df.iterrows():
        for r in (1, 2, 3):
            run_rows.append(
                {
                    "complaint_id": lbl["complaint_id"],
                    "model_name": "fake_qwen",
                    "run_index": r,
                    "valid_json": True,
                    "problem_type": lbl["problem_type"],
                    "money_amount": lbl["money_amount"],
                    "contacted_company": lbl["contacted_company"],
                    "urgency": lbl["urgency"],
                }
            )
    runs_df = pd.DataFrame(run_rows)
    agg_df = aggregate_slm_runs(runs_df, runs_per_complaint=3)
    assert (agg_df["overall_confidence"] == 1.0).all()

    threshold, curve_df = select_threshold_on_tuning(
        agg_df, complaints_df, labels_df, max_error_rate=0.05, min_cases=5
    )
    assert threshold == 1.0
    assert not curve_df.empty

    routed_df = apply_routing(agg_df, threshold)
    eval_res = evaluate_locked_test(cfg, complaints_df, labels_df, routed_df, base_preds)
    assert eval_res["n_test_labelled"] == 10
    assert eval_res["models"]["fake_qwen"]["automated_error_rate"] == 0.0


def test_metrics_helpers():
    y_t = ["high", "normal", "high", "normal"]
    y_a = ["high", "normal", "high", "high"]
    y_b = ["normal", "normal", "high", "normal"]
    cm = classification_metrics(y_t, y_a)
    assert 0.0 <= cm["macro_f1"] <= 1.0

    mc = mcnemar_test(y_t, y_a, y_b)
    assert "p_value" in mc

    ece, bins = expected_calibration_error(np.array([0.9, 0.8, 0.4, 0.3]), np.array([1, 1, 0, 0]))
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 5

    df = pd.DataFrame({"val": [1.0, 0.0, 1.0, 1.0]})
    pt, lo, hi = bootstrap_ci(df, lambda d: float(d["val"].mean()), n_iter=50, seed=42)
    assert lo <= pt <= hi
