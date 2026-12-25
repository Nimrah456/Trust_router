# Trust Router

**Trust Router: When Can a Small Language Model Be Trusted to Triage Financial Complaints?**

---

## 1. Project Overview
Trust Router is an end-to-end NLP triage and reliability engineering pipeline built on the CFPB Consumer Complaint Database. It extracts four structured facts from consumer credit card complaint narratives—`problem_type`, `money_amount`, `contacted_company`, and `urgency`—and routes low-confidence cases to human review so automated decisions stay within a target ≤5% error budget.

## 2. Problem Statement
A single overall accuracy score does not tell a complaints operations team which individual cases are safe to automate. Missing an urgent complaint (e.g., active fraud or an account lockout) can harm a consumer, while manually reviewing every complaint is expensive and slow.

## 3. Research Questions
1. How accurately can local Small Language Models (SLMs) extract `problem_type`, `money_amount`, `contacted_company`, and `urgency`?
2. Do SLMs outperform a TF-IDF + Logistic Regression baseline on the categorical classification fields?
3. Does agreement across 3 repeated SLM runs predict correctness, and how well calibrated is it?
4. What share of cases can be automated at ≤5% error on unseen locked test data?
5. Do error rates differ across short, long, and heavily redacted (`XXXX`) narratives?

## 4. Architecture Diagram

```mermaid
flowchart LR
    A[CFPB API] -->|2,000 sampled, seed=42| B[Clean & Deduplicate]
    B -->|SHA-256 + 5-shingle Jaccard| C[(PostgreSQL)]
    C -->|200 Tuning / 300 Test / 100 Overlap| D[Streamlit Labelling Workbench]
    C -->|200 Tuning Only| E[TF-IDF + LogReg Baseline]
    C -->|3 Runs x 2 Models| F[Ollama SLMs: Qwen & Gemma]
    F -->|Pydantic JSON + Retries| G[3-Run Agreement Confidence]
    G -->|Threshold tuned on 200 Tuning| H{Confidence >= Threshold?}
    H -->|Yes| I[Automated Triage]
    H -->|No| J[Human Review Queue]
    I & J & E -->|300 Locked Test| K[Statistical Evaluation & Dashboard]
```

## 5. Technology Stack
- **Language & Data**: Python 3.10+, pandas, NumPy, Pydantic v2, PyYAML, python-dotenv
- **Database**: PostgreSQL (`sql/schema.sql`, `sql/views.sql`)
- **ML & Local LLMs**: scikit-learn (TF-IDF + Logistic Regression), Ollama (`qwen3.5:4b`, `gemma4:e2b`)
- **Evaluation**: scikit-learn, SciPy, statsmodels (McNemar's test, ECE, bootstrap CIs, Cohen's kappa)
- **UI & CI**: Streamlit, Altair, pytest, GitHub Actions

## 6. Data Pipeline
1. **Download & Sample** (`src/trust_router/data/download.py`): Queries the CFPB API for `Credit card` complaints with narratives (`has_narrative=true`), retries transient HTTP 429/5xx errors, sorts by `complaint_id`, and samples 2,000 records deterministically (`seed=42`).
2. **Clean & Deduplicate** (`src/trust_router/data/clean_and_load.py`): Normalizes whitespace, counts `XXXX` redaction tokens and ratios, flags exact duplicates via SHA-256 and near-duplicate template letters via 5-shingle Jaccard similarity (`>= 0.90`), assigns `200` tuning / `300` locked test / `100` agreement-overlap splits, and upserts into PostgreSQL.
3. **EDA** (`src/trust_router/eda.py`): Outputs word-count, redaction, and top-issue distributions to `reports/eda_report.md`.

## 7. Model Methodology
- **Baseline** (`src/trust_router/models/baseline.py`): Separate TF-IDF (1–2 n-grams, `max_features=5000`) + balanced Logistic Regression classifiers for `problem_type`, `contacted_company`, and `urgency`, trained strictly on the 200 tuning cases.
- **Local SLMs** (`src/trust_router/models/slm_extractor.py`): Verifies model availability via Ollama `/api/tags`, runs structured JSON-schema extraction 3 times per complaint (`temperature=0.3`), validates with Pydantic, retries malformed outputs, and logs `latency_ms` and `valid_json` status in resumable JSONL batches and PostgreSQL. Invalid runs are never treated as valid predictions.

## 8. Confidence and Routing Methodology
- `src/trust_router/routing/confidence.py` computes per-field agreement across the 3 runs (with ±5% / $1 tolerance for `money_amount`) and averages them into `overall_confidence`.
- **Important distinction**: 3-run agreement measures *prediction consistency*, not a calibrated probability of correctness.
- Threshold selection searches candidate thresholds **exclusively on the 200 tuning cases** to find the lowest threshold achieving ≤5% error (`min_cases=20`).

## 9. Evaluation Methodology
- `src/trust_router/eval/evaluate.py` evaluates on the 300 locked test cases using a left join so **missing or invalid predictions are never silently dropped** (they count as errors and route to `human_review`).
- Reports accuracy, macro precision/recall/F1, `money_amount` tolerance accuracy & MAE, Expected Calibration Error (ECE) with 5 reliability bins, McNemar's test vs. baseline, 1,000-iteration bootstrap 95% CIs, subgroup error rates (short/medium/long text and heavy redaction), and per-model latency (median/p95 ms).
- `src/trust_router/eval/agreement.py` computes percent agreement and Cohen's kappa on the 100-case second-annotator overlap.

## 10. Installation Instructions
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
copy .env.example .env
```
Update `.env` with your PostgreSQL credentials, create the `trust_router` database, and pull the local Ollama models:
```powershell
psql -U postgres -c "CREATE DATABASE trust_router;"
ollama pull qwen3.5:4b
ollama pull gemma4:e2b
```

## 11. Usage Instructions
```powershell
# 1. Download, clean, load into PostgreSQL, and generate EDA
python -m trust_router.data.download
python -m trust_router.data.clean_and_load
python -m trust_router.eda

# 2. Label 200 tuning + 300 locked test cases (+ 100 overlap)
streamlit run app/label_app.py

# 3. Run baseline, Ollama SLMs, confidence routing, and evaluation
python -m trust_router.models.baseline
python -m trust_router.models.slm_extractor --model-key both --splits tuning test
python -m trust_router.routing.confidence
python -m trust_router.eval.evaluate
python -m trust_router.eval.agreement

# 4. Apply SQL views & launch dashboard
psql -U postgres -d trust_router -f sql/views.sql
streamlit run app/dashboard.py
```

## 12. Dashboard Screenshots
*(Add screenshots after running `streamlit run app/dashboard.py` on your labelled dataset.)*

## 13. Actual Experimental Results
*(Pending execution of live CFPB download, human labelling of 500 cases, and local Ollama runs. No fabricated metrics are reported here; run the pipeline above to populate `reports/eda_report.md`, `reports/evaluation_report.md`, and `reports/inter_annotator_agreement.json`.)*

## 14. Limitations
- **Sample & Consent Bias**: CFPB narratives are published only when consumers opt in; results do not generalize to all financial consumers or non-credit-card products.
- **Imperfect Redaction**: CFPB `XXXX` scrubbing is automated and may leave residual quasi-identifiers (see [docs/privacy_and_limitations.md](docs/privacy_and_limitations.md)).
- **Statistical Power**: With 300 locked test cases, bootstrap confidence intervals on subgroup error rates and automated error rates will be wide.
- **Agreement ≠ Calibration**: High 3-run agreement can still be systematically wrong on ambiguous or heavily redacted narratives.

## 15. Future Improvements
- Add probability calibration (temperature scaling / isotonic regression on tuning data) on top of agreement features.
- Evaluate quantized 7B–9B models on GPU hardware and compare cost/latency trade-offs.
- Add active learning to prioritize ambiguous `human_review` cases for periodic baseline retraining.
