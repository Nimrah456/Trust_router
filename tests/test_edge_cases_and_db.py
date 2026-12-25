"""Edge-case & isolated integration tests (empty data, malformed JSONL, missing preds, DB mocks)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from trust_router.config import load_config
from trust_router.data.clean_and_load import load_to_postgres, process_raw_complaints
from trust_router.eda import generate_eda_report
from trust_router.eval.agreement import compute_inter_annotator_agreement
from trust_router.eval.evaluate import evaluate_locked_test
from trust_router.models.slm_extractor import check_ollama_model_available, extract_with_retries
from trust_router.routing.confidence import aggregate_slm_runs


def test_malformed_jsonl_and_empty_dataset(tmp_path: Path):
    cfg = load_config()
    raw_file = tmp_path / "bad.jsonl"
    raw_file.write_text(
        "not-json\n"
        '{"complaint_id": "", "complaint_what_happened": "ignored"}\n'
        '{"complaint_id": "FAKE-1", "complaint_what_happened": "short"}\n',
        encoding="utf-8",
    )
    df = process_raw_complaints(cfg, raw_path=raw_file)
    assert df.empty

    eda_out = tmp_path / "eda_empty.md"
    generate_eda_report(df, eda_out)
    assert "No complaints available" in eda_out.read_text(encoding="utf-8")


def test_missing_predictions_not_silently_dropped():
    cfg = load_config()
    complaints_df = pd.DataFrame(
        [
            {"complaint_id": "FAKE-1", "word_count": 50, "redaction_ratio": 0.0, "split": "test"},
            {"complaint_id": "FAKE-2", "word_count": 50, "redaction_ratio": 0.0, "split": "test"},
        ]
    )
    labels_df = pd.DataFrame(
        [
            {
                "complaint_id": "FAKE-1",
                "annotator_id": "primary",
                "problem_type": "other",
                "money_amount": None,
                "contacted_company": "no",
                "urgency": "normal",
            },
            {
                "complaint_id": "FAKE-2",
                "annotator_id": "primary",
                "problem_type": "fraud_or_unauthorized",
                "money_amount": 100.0,
                "contacted_company": "yes",
                "urgency": "high",
            },
        ]
    )
    # Only FAKE-1 has a prediction; FAKE-2 is missing
    routing_df = pd.DataFrame(
        [
            {
                "complaint_id": "FAKE-1",
                "model_name": "fake_qwen",
                "pred_problem_type": "other",
                "pred_money_amount": None,
                "pred_contacted_company": "no",
                "pred_urgency": "normal",
                "overall_confidence": 1.0,
                "threshold_used": 1.0,
                "routed_to": "auto",
            }
        ]
    )
    runs_df = pd.DataFrame(
        [
            {"complaint_id": "FAKE-1", "model_name": "fake_qwen", "valid_json": True, "latency_ms": 120.0},
        ]
    )
    res = evaluate_locked_test(cfg, complaints_df, labels_df, routing_df, runs_df=runs_df)
    mres = res["models"]["fake_qwen"]
    assert mres["missing_prediction_count"] == 1
    assert mres["overall_exact_accuracy"] == 0.5
    assert mres["automated_share"] == 0.5
    assert mres["latency"]["median_latency_ms"] == 120.0


def test_invalid_model_responses_and_all_failed_runs():
    with patch(
        "trust_router.models.slm_extractor.call_ollama_extract",
        side_effect=[("bad", 5.0), ("still bad", 6.0)],
    ):
        res = extract_with_retries(
            base_url="http://localhost:11434",
            model_name="fake-gemma",
            narrative="Fake complaint",
            temperature=0.3,
            seed=42,
            max_retries=2,
        )
    assert res["valid_json"] is False
    assert res["problem_type"] is None

    runs_df = pd.DataFrame(
        [
            {
                "complaint_id": "FAKE-1",
                "model_name": "fake-gemma",
                "run_index": i,
                "valid_json": False,
                "problem_type": None,
                "money_amount": None,
                "contacted_company": None,
                "urgency": None,
            }
            for i in (1, 2, 3)
        ]
    )
    agg = aggregate_slm_runs(runs_df, runs_per_complaint=3)
    assert agg.iloc[0]["overall_confidence"] == 0.0


def test_inter_annotator_agreement():
    labels_df = pd.DataFrame(
        [
            {
                "complaint_id": "FAKE-1",
                "annotator_id": "primary",
                "problem_type": "other",
                "money_amount": 50.0,
                "contacted_company": "yes",
                "urgency": "normal",
            },
            {
                "complaint_id": "FAKE-1",
                "annotator_id": "secondary",
                "problem_type": "other",
                "money_amount": 50.0,
                "contacted_company": "yes",
                "urgency": "normal",
            },
        ]
    )
    rep = compute_inter_annotator_agreement(labels_df)
    assert rep["n_overlap"] == 1
    assert rep["fields"]["urgency"]["cohens_kappa"] == 1.0
    assert rep["money_amount_agreement"] == 1.0


def test_ollama_tag_check_and_mocked_postgres_load():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"models": [{"name": "qwen3.5:4b"}]}
    with patch("trust_router.models.slm_extractor.requests.get", return_value=mock_resp):
        ok, tags = check_ollama_model_available("http://localhost:11434", "qwen3.5:4b")
    assert ok is True
    assert "qwen3.5:4b" in tags

    cfg = load_config()
    df = pd.DataFrame(
        [
            {
                "complaint_id": "FAKE-1",
                "date_received": "2024-01-01",
                "product": "Credit card",
                "sub_product": None,
                "issue": "Fees",
                "sub_issue": None,
                "company": "Fake Bank",
                "state": "CA",
                "submitted_via": "Web",
                "timely_response": "Yes",
                "narrative": "Fake narrative text",
                "narrative_clean": "Fake narrative text",
                "narrative_hash": "abc",
                "word_count": 3,
                "char_count": 19,
                "redaction_token_count": 0,
                "redaction_ratio": 0.0,
                "is_exact_duplicate": False,
                "is_template_duplicate": False,
                "split": "tuning",
                "in_agreement_sample": False,
            }
        ]
    )
    mock_conn = MagicMock()
    with (
        patch("trust_router.data.clean_and_load.init_schema"),
        patch("trust_router.data.clean_and_load.get_connection", return_value=mock_conn),
    ):
        n = load_to_postgres(cfg, df)
    assert n == 1
