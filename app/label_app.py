"""Streamlit labelling interface for 500 CFPB complaints (200 tuning + 300 locked test)."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from trust_router.config import load_config, resolve_path
from trust_router.db import get_connection
from trust_router.schemas import HumanLabel

st.set_page_config(page_title="Trust Router — Labelling Tool", layout="wide")

LABELS_CSV = resolve_path("data/labels/human_labels.csv")
CLEAN_CSV = resolve_path("data/processed/complaints_clean.csv")


def _highlight_redactions(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(
        r"\b(X{2,}(?:[/\-]X{2,})*)\b",
        r'<mark style="background-color:#fde68a;padding:0 3px;border-radius:3px;">\1</mark>',
        escaped,
        flags=re.IGNORECASE,
    )


def load_complaints(cfg) -> pd.DataFrame:
    """Load tuning/test complaints from PostgreSQL or fallback CSV."""
    try:
        with get_connection(cfg) as conn:
            df = pd.read_sql(
                """
                SELECT complaint_id, date_received, company, issue, narrative_clean,
                       word_count, redaction_token_count, split, in_agreement_sample
                FROM complaints
                WHERE split IN ('tuning', 'test')
                ORDER BY split, complaint_id
                """,
                conn,
            )
            if not df.empty:
                return df
    except Exception:
        pass

    if CLEAN_CSV.exists():
        df = pd.read_csv(CLEAN_CSV)
        return df[df["split"].isin(["tuning", "test"])].sort_values(
            ["split", "complaint_id"]
        )
    return pd.DataFrame()


def load_existing_labels(cfg, annotator_id: str) -> dict[str, dict]:
    """Load existing labels from PostgreSQL or CSV backup."""
    labels: dict[str, dict] = {}
    if LABELS_CSV.exists():
        ldf = pd.read_csv(LABELS_CSV, dtype={"complaint_id": str})
        sub = ldf[ldf["annotator_id"] == annotator_id]
        for _, row in sub.iterrows():
            labels[str(row["complaint_id"])] = row.to_dict()

    try:
        with get_connection(cfg) as conn:
            db_df = pd.read_sql(
                "SELECT * FROM human_labels WHERE annotator_id = %s",
                conn,
                params=(annotator_id,),
            )
            for _, row in db_df.iterrows():
                labels[str(row["complaint_id"])] = row.to_dict()
    except Exception:
        pass
    return labels


def save_label(cfg, label: HumanLabel) -> None:
    """Persist a human label to both CSV backup and PostgreSQL (when available)."""
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_row = {
        "complaint_id": label.complaint_id,
        "annotator_id": label.annotator_id,
        "problem_type": label.problem_type,
        "money_amount": label.money_amount,
        "contacted_company": label.contacted_company,
        "urgency": label.urgency,
        "notes": label.notes,
    }
    if LABELS_CSV.exists():
        df = pd.read_csv(LABELS_CSV, dtype={"complaint_id": str})
        mask = (df["complaint_id"] == label.complaint_id) & (
            df["annotator_id"] == label.annotator_id
        )
        df = df[~mask]
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])
    df.to_csv(LABELS_CSV, index=False)

    try:
        with get_connection(cfg) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO human_labels (
                        complaint_id, annotator_id, problem_type,
                        money_amount, contacted_company, urgency, notes
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (complaint_id, annotator_id) DO UPDATE SET
                        problem_type = EXCLUDED.problem_type,
                        money_amount = EXCLUDED.money_amount,
                        contacted_company = EXCLUDED.contacted_company,
                        urgency = EXCLUDED.urgency,
                        notes = EXCLUDED.notes,
                        labeled_at = NOW();
                    """,
                    (
                        label.complaint_id,
                        label.annotator_id,
                        label.problem_type,
                        label.money_amount,
                        label.contacted_company,
                        label.urgency,
                        label.notes,
                    ),
                )
            conn.commit()
    except Exception as exc:
        st.warning(f"Saved to CSV backup; PostgreSQL write skipped ({exc}).")


def main() -> None:
    cfg = load_config()
    st.title("Trust Router — Human Labelling Workbench")

    complaints_df = load_complaints(cfg)
    if complaints_df.empty:
        st.error(
            "No complaints found in 'tuning' or 'test' splits. "
            "Run the downloader and clean_and_load script first."
        )
        st.stop()

    with st.sidebar:
        st.header("Session Controls")
        annotator_id = st.selectbox("Annotator ID", ["primary", "secondary"])
        if annotator_id == "secondary":
            split_filter = "agreement_overlap"
            st.info("Secondary annotator labels the 100-case agreement overlap.")
        else:
            split_filter = st.selectbox("Split", ["tuning", "test", "all"])

        only_unlabelled = st.checkbox("Show only unlabelled cases", value=True)
        with st.expander("Labelling Rules Quick Reference"):
            guide_path = resolve_path("docs/labelling_guide.md")
            if guide_path.exists():
                st.markdown(guide_path.read_text(encoding="utf-8"))

    existing = load_existing_labels(cfg, annotator_id)

    # Progress metrics
    tune_ids = set(complaints_df[complaints_df["split"] == "tuning"]["complaint_id"].astype(str))
    test_ids = set(complaints_df[complaints_df["split"] == "test"]["complaint_id"].astype(str))
    agree_ids = set(
        complaints_df[complaints_df["in_agreement_sample"] == True]["complaint_id"].astype(str)
    )
    labelled_ids = set(existing.keys())

    c1, c2, c3 = st.columns(3)
    c1.metric("Tuning Labelled", f"{len(tune_ids & labelled_ids)} / {len(tune_ids)}")
    c2.metric("Locked Test Labelled", f"{len(test_ids & labelled_ids)} / {len(test_ids)}")
    c3.metric("Agreement Overlap", f"{len(agree_ids & labelled_ids)} / {len(agree_ids)}")

    # Filter view
    view_df = complaints_df.copy()
    if split_filter == "tuning":
        view_df = view_df[view_df["split"] == "tuning"]
    elif split_filter == "test":
        view_df = view_df[view_df["split"] == "test"]
    elif split_filter == "agreement_overlap":
        view_df = view_df[view_df["in_agreement_sample"] == True]

    if only_unlabelled:
        view_df = view_df[~view_df["complaint_id"].astype(str).isin(labelled_ids)]

    view_df = view_df.reset_index(drop=True)
    if view_df.empty:
        st.success("All complaints in this view have been labelled!")
        st.stop()

    if "idx" not in st.session_state:
        st.session_state.idx = 0
    if st.session_state.idx >= len(view_df):
        st.session_state.idx = 0

    nav1, nav2, nav3 = st.columns([1, 2, 1])
    with nav1:
        if st.button("Previous") and st.session_state.idx > 0:
            st.session_state.idx -= 1
    with nav2:
        st.session_state.idx = st.number_input(
            f"Case index (1 to {len(view_df)})",
            min_value=1,
            max_value=len(view_df),
            value=st.session_state.idx + 1,
        ) - 1
    with nav3:
        if st.button("Next") and st.session_state.idx < len(view_df) - 1:
            st.session_state.idx += 1

    row = view_df.iloc[st.session_state.idx]
    cid = str(row["complaint_id"])
    prev_label = existing.get(cid, {})

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Complaint `{cid}` ({row['split']})")
        st.caption(
            f"Date: {row.get('date_received')} | Company: {row.get('company')} | "
            f"Words: {row.get('word_count')} | Redactions: {row.get('redaction_token_count')}"
        )
        st.markdown(
            f'<div style="background:#f8fafc;padding:16px;border-radius:8px;'
            f'border:1px solid #e2e8f0;line-height:1.6;">'
            f'{_highlight_redactions(str(row["narrative_clean"]))}</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("Annotation")
        with st.form(key=f"label_form_{cid}"):
            pt_options = cfg.labels.problem_types
            pt_default = (
                pt_options.index(prev_label["problem_type"])
                if prev_label.get("problem_type") in pt_options
                else 0
            )
            problem_type = st.selectbox("Problem Type", pt_options, index=pt_default)

            prev_amt = prev_label.get("money_amount")
            has_amt = prev_amt is not None and not pd.isna(prev_amt)
            no_amount = st.checkbox("No dollar amount stated", value=not has_amt)
            money_val = st.number_input(
                "Disputed / Harm Amount ($)",
                min_value=0.0,
                value=float(prev_amt) if has_amt else 0.0,
                step=10.0,
            )

            cc_options = cfg.labels.contacted_company_values
            cc_default = (
                cc_options.index(prev_label["contacted_company"])
                if prev_label.get("contacted_company") in cc_options
                else 0
            )
            contacted_company = st.radio(
                "Contacted Company Prior?", cc_options, index=cc_default, horizontal=True
            )

            urg_options = cfg.labels.urgency_values
            urg_default = (
                urg_options.index(prev_label["urgency"])
                if prev_label.get("urgency") in urg_options
                else 1
            )
            urgency = st.radio("Urgency", urg_options, index=urg_default, horizontal=True)

            notes = st.text_area("Notes (optional)", value=str(prev_label.get("notes") or ""))
            submitted = st.form_submit_button("Save & Next", type="primary")

            if submitted:
                label = HumanLabel(
                    complaint_id=cid,
                    annotator_id=annotator_id,
                    problem_type=problem_type,
                    money_amount=None if no_amount else float(money_val),
                    contacted_company=contacted_company,
                    urgency=urgency,
                    notes=notes,
                )
                save_label(cfg, label)
                st.success(f"Saved label for {cid}")
                if not only_unlabelled and st.session_state.idx < len(view_df) - 1:
                    st.session_state.idx += 1
                st.rerun()


if __name__ == "__main__":
    main()
