# Portfolio & Interview Preparation (Verified Implementation Only)

## Verified Resume Bullet Points
- Built **Trust Router**, an end-to-end NLP complaint triage pipeline (Python, PostgreSQL, Pydantic, scikit-learn, Ollama, Streamlit) that extracts 4 structured fields from CFPB consumer narratives and routes uncertain cases to human review under a ≤5% error target.
- Engineered a deterministic data pipeline featuring CFPB API retry pagination, SHA-256 exact deduplication, 5-shingle Jaccard template filtering, `XXXX` redaction quantification, and strict `200` tuning / `300` locked test / `100` overlap split isolation.
- Implemented resumable multi-run local SLM inference via Ollama with Pydantic JSON-schema validation, retry logic, latency tracking, and a TF-IDF + Logistic Regression baseline fit strictly on tuning data.
- Developed a statistical evaluation suite (macro-F1, ECE calibration, McNemar's test, 1,000-sample bootstrap 95% CIs, Cohen's kappa, and missing-prediction accounting) backed by PostgreSQL views, a 5-tab Streamlit dashboard, and GitHub Actions CI (`pytest`).

## Technical Interview Q&A
1. **Why separate 200 tuning cases from 300 locked test cases?**
   To prevent threshold-selection leakage: both the TF-IDF baseline and the SLM confidence threshold are fit/selected strictly on the 200 tuning cases, leaving the 300 test cases unseen for unbiased error and automation-share estimation.
2. **Why is 3-run agreement not a calibrated probability?**
   Agreement measures *consistency* across stochastic samples (`temperature=0.3`). A model can be consistently wrong (high agreement, low accuracy), which is why we separately compute Expected Calibration Error (ECE) and reliability bins.
3. **How are missing or invalid SLM outputs handled?**
   `slm_extractor.py` records `valid_json=False` without fabricating values, `confidence.py` assigns `0.0` confidence and routes to `human_review`, and `evaluate.py` left-joins on the 300 test cases so missing predictions are counted explicitly rather than silently dropped.
