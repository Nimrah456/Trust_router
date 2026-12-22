"""Streamlit Dashboard: Review Queue, Issue Trends, and Automation vs Error."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from trust_router.config import load_config, resolve_path
from trust_router.db import get_connection

st.set_page_config(page_title="Trust Router — Triage Dashboard", layout="wide")


def load_table_or_csv(cfg, query: str, csv_rel: str) -> pd.DataFrame:
    """Query PostgreSQL first, falling back to local CSV if DB is unavailable."""
    try:
        with get_connection(cfg) as conn:
            df = pd.read_sql(query, conn)
            if not df.empty:
                return df
    except Exception:
        pass

    p = resolve_path(csv_rel)
    if p.exists():
        return pd.read_csv(p, dtype={"complaint_id": str})
    return pd.DataFrame()


def main() -> None:
    cfg = load_config()
    st.title("Trust Router — Complaint Triage & Reliability Dashboard")

    routing_df = load_table_or_csv(
        cfg,
        """
        SELECT rd.*, c.date_received, c.company, c.split, c.word_count, c.redaction_ratio, c.narrative_clean
        FROM routing_decisions rd
        JOIN complaints c ON c.complaint_id = rd.complaint_id
        """,
        "data/processed/routing_decisions.csv",
    )
    complaints_df = load_table_or_csv(
        cfg, "SELECT * FROM complaints", "data/processed/complaints_clean.csv"
    )
    curve_df = load_table_or_csv(
        cfg, "SELECT 1 WHERE FALSE", "data/processed/tuning_threshold_curve.csv"
    )

    if routing_df.empty:
        st.info(
            "No routing decisions available yet. Run the SLM extractor and confidence router "
            "after labelling to populate the dashboard."
        )
        st.stop()

    # Merge complaint metadata if loaded from CSV
    if "date_received" not in routing_df.columns and not complaints_df.empty:
        routing_df = routing_df.merge(
            complaints_df[
                [
                    "complaint_id",
                    "date_received",
                    "company",
                    "split",
                    "word_count",
                    "redaction_ratio",
                    "narrative_clean",
                ]
            ],
            on="complaint_id",
            how="left",
        )

    models = sorted(routing_df["model_name"].dropna().unique().tolist())
    selected_model = st.sidebar.selectbox("Model", models)
    reviewer_cost_per_case = st.sidebar.number_input(
        "Estimated human review cost ($/case)", min_value=0.5, value=3.5, step=0.5
    )

    mdf = routing_df[routing_df["model_name"] == selected_model].copy()
    auto_n = int((mdf["routed_to"] == "auto").sum())
    rev_n = int((mdf["routed_to"] == "human_review").sum())
    total_n = len(mdf)
    auto_pct = (auto_n / total_n) if total_n else 0.0
    est_savings = auto_n * reviewer_cost_per_case

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Triaged", f"{total_n}")
    k2.metric("Automated Share", f"{auto_pct:.1%} ({auto_n})")
    k3.metric("Human Review Queue", f"{rev_n}")
    k4.metric("Est. Review Cost Saved", f"${est_savings:,.2f}")

    tab_queue, tab_trends, tab_auto = st.tabs(
        ["Human Review Queue", "Issue Trends", "Automation vs Error"]
    )

    with tab_queue:
        st.subheader("Cases Routed to Human Review")
        qdf = mdf[mdf["routed_to"] == "human_review"].sort_values(
            ["pred_urgency", "overall_confidence"], ascending=[True, True]
        )
        display_cols = [
            c
            for c in [
                "complaint_id",
                "date_received",
                "company",
                "pred_urgency",
                "pred_problem_type",
                "pred_money_amount",
                "pred_contacted_company",
                "overall_confidence",
                "narrative_clean",
            ]
            if c in qdf.columns
        ]
        st.dataframe(qdf[display_cols], use_container_width=True, height=450)

    with tab_trends:
        st.subheader("Monthly Issue Trends")
        if "date_received" in mdf.columns and mdf["date_received"].notna().any():
            tdf = mdf.copy()
            tdf["month"] = pd.to_datetime(tdf["date_received"], errors="coerce").dt.to_period("M").astype(str)
            grouped = (
                tdf.groupby(["month", "pred_problem_type"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            chart = (
                alt.Chart(grouped)
                .mark_bar()
                .encode(
                    x="month:O",
                    y="count:Q",
                    color="pred_problem_type:N",
                    tooltip=["month", "pred_problem_type", "count"],
                )
                .properties(height=380)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No `date_received` values available for trend charting.")

    with tab_auto:
        st.subheader("Automation Share vs Error Rate (Tuning Curve & Locked Test)")
        if not curve_df.empty:
            csub = curve_df[curve_df["model_name"] == selected_model]
            if not csub.empty:
                line = (
                    alt.Chart(csub)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("automation_share:Q", title="Automation Share (Tuning)"),
                        y=alt.Y("error_rate:Q", title="Error Rate (Tuning)"),
                        tooltip=["threshold", "automation_share", "error_rate"],
                    )
                    .properties(height=340)
                )
                rule = alt.Chart(pd.DataFrame({"y": [0.05]})).mark_rule(color="red", strokeDash=[4, 4]).encode(y="y:Q")
                st.altair_chart(line + rule, use_container_width=True)

        eval_json = resolve_path("reports/evaluation_metrics.json")
        if eval_json.exists():
            metrics = json.loads(eval_json.read_text(encoding="utf-8"))
            model_res = metrics.get("models", {}).get(selected_model)
            if model_res:
                st.json(model_res)
        else:
            st.info("Run `python -m trust_router.eval.evaluate` to populate locked test metrics.")


if __name__ == "__main__":
    main()
