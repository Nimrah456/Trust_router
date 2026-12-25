"""Generate an Exploratory Data Analysis (EDA) report from cleaned complaints."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trust_router.config import AppConfig, load_config, resolve_path


def generate_eda_report(
    df: pd.DataFrame,
    output_path: Path,
    short_max_words: int = 75,
    long_min_words: int = 200,
    heavy_redaction_ratio: float = 0.05,
) -> Path:
    """Compute summary statistics on real cleaned data and write a markdown EDA report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(df)
    if total == 0:
        lines = [
            "# Trust Router — Exploratory Data Analysis (EDA) Report",
            "",
            "No complaints available in input dataset.",
        ]
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote empty-dataset EDA report to {output_path}")
        return output_path

    exact_dups = int(df["is_exact_duplicate"].sum())
    tmpl_dups = int(df["is_template_duplicate"].sum())
    unique_df = df[(~df["is_exact_duplicate"]) & (~df["is_template_duplicate"])]

    wc = unique_df["word_count"]
    rr = unique_df["redaction_ratio"]

    short_n = int((wc <= short_max_words).sum())
    long_n = int((wc >= long_min_words).sum())
    heavy_red_n = int((rr >= heavy_redaction_ratio).sum())

    top_issues = unique_df["issue"].fillna("Unknown").value_counts().head(10)
    top_companies = unique_df["company"].fillna("Unknown").value_counts().head(10)
    split_counts = df["split"].value_counts().to_dict()

    lines = [
        "# Trust Router — Exploratory Data Analysis (EDA) Report",
        "",
        "## 1. Dataset Overview",
        f"- Total complaints loaded (after min length filter): **{total}**",
        f"- Exact duplicates flagged: **{exact_dups}**",
        f"- Near-duplicate template letters flagged: **{tmpl_dups}**",
        f"- Unique non-template complaints: **{len(unique_df)}**",
        f"- Split assignment: `{split_counts}`",
        "",
        "## 2. Narrative Length Distribution (Unique Complaints)",
        f"- Mean word count: **{wc.mean():.1f}** (SD: {wc.std():.1f})",
        f"- Median word count: **{wc.median():.1f}** (IQR: {wc.quantile(0.25):.1f} – {wc.quantile(0.75):.1f})",
        f"- Min / Max word count: **{int(wc.min())}** / **{int(wc.max())}**",
        f"- Short narratives (≤ {short_max_words} words): **{short_n}** ({short_n / max(len(unique_df), 1):.1%})",
        f"- Long narratives (≥ {long_min_words} words): **{long_n}** ({long_n / max(len(unique_df), 1):.1%})",
        "",
        "## 3. Redaction Analysis (`XXXX` Tokens)",
        f"- Narratives with ≥1 redaction token: **{int((unique_df['redaction_token_count'] > 0).sum())}**",
        f"- Mean redaction ratio: **{rr.mean():.4f}**",
        f"- Heavily redacted narratives (ratio ≥ {heavy_redaction_ratio:.2f}): **{heavy_red_n}** ({heavy_red_n / max(len(unique_df), 1):.1%})",
        "",
        "## 4. Top 10 CFPB Issues",
        "| Issue | Count | Share |",
        "|---|---:|---:|",
    ]
    for issue, cnt in top_issues.items():
        lines.append(f"| {issue} | {cnt} | {cnt / max(len(unique_df), 1):.1%} |")

    lines.extend(
        [
            "",
            "## 5. Top 10 Companies in Sample",
            "| Company | Count |",
            "|---|---:|",
        ]
    )
    for comp, cnt in top_companies.items():
        lines.append(f"| {comp} | {cnt} |")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote EDA report to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA report from cleaned complaints.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--input-csv",
        type=str,
        default="data/processed/complaints_clean.csv",
    )
    parser.add_argument("--output", type=str, default="reports/eda_report.md")
    args = parser.parse_args()

    cfg: AppConfig = load_config(args.config)
    df = pd.read_csv(resolve_path(args.input_csv))
    generate_eda_report(
        df=df,
        output_path=resolve_path(args.output),
        short_max_words=cfg.evaluation.short_text_max_words,
        long_min_words=cfg.evaluation.long_text_min_words,
        heavy_redaction_ratio=cfg.evaluation.heavy_redaction_min_ratio,
    )


if __name__ == "__main__":
    main()
