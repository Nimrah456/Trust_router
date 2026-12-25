# Privacy, Security, and Dataset Limitations

## 1. Data Storage & Secrets Hygiene
- **Credentials**: All PostgreSQL connection parameters (`PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD`) are loaded from environment variables / `.env` via [config.py](file:///c:/Users/Nimmu/Documents/pro22/src/trust_router/config.py). Secrets are never hardcoded in source files, and `.env` is excluded by [.gitignore](file:///c:/Users/Nimmu/Documents/pro22/.gitignore).
- **Local Inference Only**: Complaint narratives are never sent to external third-party LLM APIs. All SLM inference runs locally via Ollama (`http://localhost:11434`).
- **Repository Exclusion**: Raw, processed, and human-labelled datasets (`data/raw/`, `data/processed/`, `data/labels/`, `*.csv`, `*.jsonl`) are gitignored so complaint text is not committed to version control.
- **Dashboard Display**: By default, the Streamlit dashboard masks or truncates complaint narratives in the review queue table unless a reviewer explicitly enables full-text preview.

## 2. Limitations of CFPB Redaction
- The CFPB Consumer Complaint Database publishes narratives **only where the consumer consented** to public disclosure and applies automated scrubbing (replacing detected PII with `XXXX` tokens).
- **Do not assume full anonymization**: Automated redaction can miss uncommon names, contextual quasi-identifiers, employer names, or specific transaction dates/amounts that could re-identify an individual when combined with other records.
- **Sample Bias**: Because narratives require consumer opt-in and are filtered to a single product (`Credit card`) within a bounded date window, findings cannot be generalized to all financial consumers or all complaint products.
