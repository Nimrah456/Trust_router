# Trust Router

**Trust Router: When Can a Small Language Model Be Trusted to Triage Financial Complaints?**

A reproducible pipeline that downloads CFPB consumer complaint narratives, stores and cleans them in PostgreSQL, supports human labelling of 500 cases (200 tuning + 300 locked test), runs a TF-IDF + Logistic Regression baseline alongside two local Ollama small language models (Qwen & Gemma), estimates confidence from 3-run agreement, selects a routing threshold strictly on tuning data (targeting ≤5% error), and evaluates performance with statistical tests and a Streamlit dashboard.

---

## Project Structure

```text
├── app/
│   ├── label_app.py              # Streamlit labelling workbench (200 tuning / 300 test / 100 overlap)
│   └── dashboard.py              # Streamlit triage dashboard (review queue, trends, auto vs error)
├── docs/
│   └── labelling_guide.md        # Annotation rules for all 4 extracted fields
├── sql/
│   ├── schema.sql                # PostgreSQL tables & indexes
│   └── views.sql                 # Analytical SQL views
├── src/trust_router/
│   ├── config.py                 # YAML + .env configuration loader
│   ├── db.py                     # PostgreSQL connection & schema init
│   ├── schemas.py                # Pydantic schemas
│   ├── eda.py                    # EDA report generator
│   ├── data/
│   │   ├── download.py           # CFPB API downloader + fixed-seed sampler (2,000)
│   │   └── clean_and_load.py     # Cleaning, deduplication, split assignment, DB load
│   ├── models/
│   │   ├── baseline.py           # TF-IDF + Logistic Regression baseline (tuning-only fit)
│   │   └── slm_extractor.py      # Resumable Ollama SLM extractor with JSON validation & retries
│   ├── routing/
│   │   └── confidence.py         # 3-run agreement confidence & tuning-only threshold router
│   └── eval/
│       ├── metrics.py            # P/R/F1, ECE, McNemar's test, bootstrap CIs
│       └── evaluate.py           # Locked test evaluation & report generator
├── tests/                        # Pytest unit tests (fake data only)
├── config.yaml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Setup

1. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install -e .
   ```
2. Copy `.env.example` to `.env` and fill in your PostgreSQL credentials:
   ```powershell
   copy .env.example .env
   ```
3. Ensure PostgreSQL database `trust_router` exists, and pull your two Ollama small models:
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull gemma4:e2b
   ```

---

## Exact Run Commands

### 1. Download & Sample 2,000 CFPB Complaints
```powershell
python -m trust_router.data.download
```

### 2. Clean, Deduplicate, Load into PostgreSQL, and Generate EDA Report
```powershell
python -m trust_router.data.clean_and_load
python -m trust_router.eda
```
*(Add `--skip-db` to `clean_and_load` if running CSV-only without PostgreSQL.)*

### 3. Human Labelling (200 Tuning + 300 Locked Test)
```powershell
streamlit run app/label_app.py
```

### 4. Train TF-IDF Baseline & Run Ollama SLM Extraction (after labelling)
```powershell
python -m trust_router.models.baseline
python -m trust_router.models.slm_extractor --model-key both --splits tuning test
```

### 5. Confidence Routing (Tuning-Only Threshold) & Locked Test Evaluation
```powershell
python -m trust_router.routing.confidence
python -m trust_router.eval.evaluate
```

### 6. Apply SQL Views & Launch Dashboard
```powershell
psql -U postgres -d trust_router -f sql/views.sql
streamlit run app/dashboard.py
```

### 7. Run Tests
```powershell
pytest -v
```

---

## Results

*(Pending real data download, human labelling, and model runs — will be populated by `reports/eda_report.md` and `reports/evaluation_report.md`.)*
