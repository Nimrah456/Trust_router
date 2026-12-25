"""Streamlit Dashboard: Dataset Overview, Model Comparison, Calibration, Routing & Review Queue."""

from __future__ import annotations

import json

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
    st.caption(
        "Investigates when local Small Language Models can be trusted to triage "
        "CFPB consumer complaints within a ≤5% error budget."
    )

    routing_df = load_table_or_csv(
        cfg,
        """
        SELECT rd.*, c.date_received, c.company, c.issue, c.split,
               c.word_count, c.redaction_ratio, c.narrative_clean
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
    eval_json = resolve_path("reports/evaluation_metrics.json")
    eval_data = json.loads(eval_json.read_text(encoding="utf-8")) if eval_json.exists() else None

    if not complaints_df.empty and not routing_df.empty and "date_received" not in routing_df.columns:
        routing_df = routing_df.merge(
            complaints_df[
                [
                    "complaint_id",
                    "date_received",
                    "company",
                    "issue",
                    "split",
                    "word_count",
                    "redaction_ratio",
                    "narrative_clean",
                ]
            ],
            on="complaint_id",
            how="left",
        )

    models = sorted(routing_df["model_name"].dropna().unique().tolist()) if not routing_df.empty else []
    selected_model = st.sidebar.selectbox("Model", models) if models else None
    reviewer_cost_per_case = st.sidebar.number_input(
        "Estimated human review cost ($/case)", min_value=0.5, value=3.5, step=0.5
    )
    show_full_text = st.sidebar.checkbox(
        "Show full complaint text in review queue",
        value=False,
        help="Off by default to avoid unnecessary exposure of narrative text.",
    )

    tab_overview, tab_queue, tab_trends, tab_eval, tab_cal = st.tabs(
        [
            "Dataset Overview",
            "Human Review Queue",
            "Issue & Confidence Trends",
            "Model Comparison & Latency",
            "Calibration & Error Analysis",
        ]
    )

    with tab_overview:
        st.subheader("Dataset & Split Overview")
        if complaints_df.empty:
            st.info("No cleaned complaints loaded yet. Run `download` and `clean_and_load` first.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Cleaned", f"{len(complaints_df)}")
            c2.metric("Tuning Split", f"{int((complaints_df['split'] == 'tuning').sum())}")
            c3.metric("Locked Test Split", f"{int((complaints_df['split'] == 'test').sum())}")
            c4.metric(
                "Exact/Template Dups",
                f"{int(complaints_df['is_exact_duplicate'].sum() + complaints_df['is_template_duplicate'].sum())}",
            )
            if "issue" in complaints_df.columns:
                top_issues = (
                    complaints_df["issue"]
                    .fillna("Unknown")
                    .value_counts()
                    .head(10)
                    .reset_index()
                )
                top_issues.columns = ["issue", "count"]
                st.altair_chart(
                    alt.Chart(top_issues)
                    .mark_bar()
                    .encode(x="count:Q", y=alt.Y("issue:N", sort="-x"), tooltip=["issue", "count"])
                    .properties(height=320, title="Top 10 CFPB Issues"),
                    use_container_width=True,
                )

    with tab_queue:
        st.subheader("Cases Routed to Human Review")
        if routing_df.empty or selected_model is None:
            st.info("No routing decisions available yet.")
        else:
            mdf = routing_df[routing_df["model_name"] == selected_model].copy()
            auto_n = int((mdf["routed_to"] == "auto").sum())
            rev_n = int((mdf["routed_to"] == "human_review").sum())
            total_n = len(mdf)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Triaged", f"{total_n}")
            k2.metric("Automated Share", f"{(auto_n / total_n) if total_n else 0:.1%} ({auto_n})")
            k3.metric("Human Review Queue", f"{rev_n}")
            k4.metric("Est. Review Cost Saved", f"${auto_n * reviewer_cost_per_case:,.2f}")

            qdf = mdf[mdf["routed_to"] == "human_review"].sort_values(
                ["pred_urgency", "overall_confidence"], ascending=[True, True]
            )
            if "narrative_clean" in qdf.columns and not show_full_text:
                qdf["narrative_preview"] = qdf["narrative_clean"].astype(str).str.slice(0, 120) + "..."
                text_col = "narrative_preview"
            else:
                text_col = "narrative_clean"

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
                    text_col,
                ]
                if c in qdf.columns
            ]
            st.dataframe(qdf[display_cols], use_container_width=True, height=420)

    with tab_trends:
        st.subheader("Monthly Issue Trends & Confidence Distribution")
        if routing_df.empty or selected_model is None:
            st.info("No routing decisions available yet.")
        else:
            mdf = routing_df[routing_df["model_name"] == selected_model].copy()
            if "date_received" in mdf.columns and mdf["date_received"].notna().any():
                tdf = mdf.copy()
                tdf["month"] = (
                    pd.to_datetime(tdf["date_received"], errors="coerce")
                    .dt.to_period("M")
                    .astype(str)
                )
                grouped = (
                    tdf.groupby(["month", "pred_problem_type"], as_index=False)
                    .size()
                    .rename(columns={"size": "count"})
                )
                st.altair_chart(
                    alt.Chart(grouped)
                    .mark_bar()
                    .encode(
                        x="month:O",
                        y="count:Q",
                        color="pred_problem_type:N",
                        tooltip=["month", "pred_problem_type", "count"],
                    )
                    .properties(height=320),
                    use_container_width=True,
                )
            conf_chart = (
                alt.Chart(mdf)
                .mark_bar()
                .encode(
                    x=alt.X("overall_confidence:Q", bin=alt.Bin(maxbins=10), title="3-Run Agreement Confidence"),
                    y="count():Q",
                    color="routed_to:N",
                )
                .properties(height=280, title="Confidence Distribution by Routing Decision")
            )
            st.altair_chart(conf_chart, use_container_width=True)

    with tab_eval:
        st.subheader("Model Comparison & Latency (Locked Test)")
        if not eval_data:
            st.info("Run `python -m trust_router.eval.evaluate` to populate evaluation metrics.")
        else:
            rows = []
            for mname, mres in eval_data.get("models", {}).items():
                lat = mres.get("latency") or {}
                rows.append(
                    {
                        "model": mname,
                        "exact_accuracy": mres.get("overall_exact_accuracy"),
                        "automated_share": mres.get("automated_share"),
                        "automated_error_rate": mres.get("automated_error_rate"),
                        "ece": mres.get("ece"),
                        "missing_preds": mres.get("missing_prediction_count"),
                        "median_latency_ms": lat.get("median_latency_ms"),
                        "valid_json_rate": lat.get("valid_json_rate"),
                    }
                )
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            if "baseline" in eval_data:
                st.markdown("**TF-IDF + Logistic Regression Baseline (Per-Field)**")
                st.json(eval_data["baseline"])

    with tab_cal:
        st.subheader("Calibration, Tuning Curve & Subgroup Error Analysis")
        if not curve_df.empty and selected_model:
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
                    .properties(height=300, title="Tuning Curve: Automation vs Error (5% Target)")
                )
                rule = (
                    alt.Chart(pd.DataFrame({"y": [0.05]}))
                    .mark_rule(color="red", strokeDash=[4, 4])
                    .encode(y="y:Q")
                )
                st.altair_chart(line + rule, use_container_width=True)

        if eval_data and selected_model and selected_model in eval_data.get("models", {}):
            mres = eval_data["models"][selected_model]
            st.markdown("**Reliability Bins (3-Run Agreement vs Empirical Accuracy)**")
            st.dataframe(pd.DataFrame(mres.get("reliability_bins", [])), use_container_width=True)
            st.markdown("**Subgroup Error Rates (Text Length & Redaction)**")
            st.json(mres.get("subgroups", {}))


if __name__ == "__main__":
    main()
