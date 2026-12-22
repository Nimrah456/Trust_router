"""Unit tests for schemas, cleaning, deduplication, splitting, and EDA (fake data only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from trust_router.data.clean_and_load import (
    assign_splits,
    clean_narrative,
    compute_redaction_stats,
    detect_duplicates_and_templates,
    narrative_hash,
)
from trust_router.eda import generate_eda_report
from trust_router.schemas import ComplaintExtraction


def test_complaint_extraction_schema_and_money_coercion():
    ext = ComplaintExtraction(
        problem_type="billing_or_fee_dispute",
        money_amount="$1,250.50",
        contacted_company="yes",
        urgency="normal",
    )
    assert ext.money_amount == 1250.50

    ext_null = ComplaintExtraction(
        problem_type="fraud_or_unauthorized",
        money_amount="N/A",
        contacted_company="no",
        urgency="high",
    )
    assert ext_null.money_amount is None

    with pytest.raises(ValidationError):
        ComplaintExtraction(
            problem_type="invalid_category",
            money_amount=10,
            contacted_company="yes",
            urgency="high",
        )


def test_cleaning_and_redaction_counts():
    raw = "I was charged   $50 on XX/XX/XXXX  by XXXX Bank for account XXXX-XXXX."
    cleaned = clean_narrative(raw)
    assert "  " not in cleaned
    count, ratio = compute_redaction_stats(cleaned)
    assert count == 3
    assert ratio > 0.0


def test_deduplication_and_splits():
    # Clearly marked FAKE synthetic records
    base_text = "I was charged an unexpected late fee of $35 on my credit card statement in January."
    rows = []
    for i in range(12):
        text = base_text if i in (0, 1) else f"Unique fake complaint number {i} about billing fee ${i + 10}."
        rows.append(
            {
                "complaint_id": f"FAKE-{i:03d}",
                "narrative_clean": text,
                "narrative_hash": narrative_hash(text),
                "word_count": len(text.split()),
                "redaction_token_count": 0,
                "redaction_ratio": 0.0,
                "issue": "Fees",
                "company": "Fake Bank",
            }
        )
    # Near-duplicate template of FAKE-000
    tmpl = base_text + " Please refund."
    rows.append(
        {
            "complaint_id": "FAKE-999",
            "narrative_clean": tmpl,
            "narrative_hash": narrative_hash(tmpl),
            "word_count": len(tmpl.split()),
            "redaction_token_count": 0,
            "redaction_ratio": 0.0,
            "issue": "Fees",
            "company": "Fake Bank",
        }
    )
    df = pd.DataFrame(rows)
    df = detect_duplicates_and_templates(df, jaccard_threshold=0.70)
    assert int(df["is_exact_duplicate"].sum()) == 1
    assert int(df["is_template_duplicate"].sum()) == 1

    df = assign_splits(df, tuning_size=4, test_size=5, agreement_overlap_size=3, seed=42)
    assert (df["split"] == "tuning").sum() == 4
    assert (df["split"] == "test").sum() == 5
    assert int(df["in_agreement_sample"].sum()) == 3


def test_eda_report_generation(tmp_path: Path):
    df = pd.DataFrame(
        [
            {
                "complaint_id": "FAKE-1",
                "is_exact_duplicate": False,
                "is_template_duplicate": False,
                "word_count": 30,
                "redaction_token_count": 2,
                "redaction_ratio": 0.06,
                "issue": "Billing disputes",
                "company": "Fake Bank",
                "split": "tuning",
            }
        ]
    )
    out = tmp_path / "eda.md"
    generate_eda_report(df, out)
    text = out.read_text(encoding="utf-8")
    assert "Trust Router — Exploratory Data Analysis" in text
    assert "Billing disputes" in text
