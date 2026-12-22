-- Trust Router PostgreSQL Schema

CREATE TABLE IF NOT EXISTS complaints (
    complaint_id TEXT PRIMARY KEY,
    date_received DATE,
    product TEXT,
    sub_product TEXT,
    issue TEXT,
    sub_issue TEXT,
    company TEXT,
    state TEXT,
    submitted_via TEXT,
    timely_response TEXT,
    narrative TEXT NOT NULL,
    narrative_clean TEXT NOT NULL,
    narrative_hash TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    redaction_token_count INTEGER NOT NULL DEFAULT 0,
    redaction_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    is_exact_duplicate BOOLEAN NOT NULL DEFAULT FALSE,
    is_template_duplicate BOOLEAN NOT NULL DEFAULT FALSE,
    split TEXT NOT NULL DEFAULT 'unlabelled' CHECK (split IN ('tuning', 'test', 'unlabelled')),
    in_agreement_sample BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_complaints_split ON complaints(split);
CREATE INDEX IF NOT EXISTS idx_complaints_hash ON complaints(narrative_hash);
CREATE INDEX IF NOT EXISTS idx_complaints_date ON complaints(date_received);
CREATE INDEX IF NOT EXISTS idx_complaints_issue ON complaints(issue);

CREATE TABLE IF NOT EXISTS human_labels (
    complaint_id TEXT NOT NULL REFERENCES complaints(complaint_id) ON DELETE CASCADE,
    annotator_id TEXT NOT NULL DEFAULT 'primary',
    problem_type TEXT NOT NULL CHECK (
        problem_type IN (
            'billing_or_fee_dispute',
            'fraud_or_unauthorized',
            'account_closure_or_access',
            'customer_service_or_communication',
            'credit_reporting_or_collections',
            'rewards_or_terms',
            'other'
        )
    ),
    money_amount DOUBLE PRECISION,
    contacted_company TEXT NOT NULL CHECK (contacted_company IN ('yes', 'no', 'unclear')),
    urgency TEXT NOT NULL CHECK (urgency IN ('high', 'normal')),
    notes TEXT DEFAULT '',
    labeled_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (complaint_id, annotator_id)
);

CREATE TABLE IF NOT EXISTS slm_runs (
    complaint_id TEXT NOT NULL REFERENCES complaints(complaint_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    run_index INTEGER NOT NULL CHECK (run_index >= 1),
    problem_type TEXT,
    money_amount DOUBLE PRECISION,
    contacted_company TEXT,
    urgency TEXT,
    raw_json JSONB,
    valid_json BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms DOUBLE PRECISION,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (complaint_id, model_name, run_index)
);

CREATE INDEX IF NOT EXISTS idx_slm_runs_model ON slm_runs(model_name);

CREATE TABLE IF NOT EXISTS routing_decisions (
    complaint_id TEXT NOT NULL REFERENCES complaints(complaint_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    pred_problem_type TEXT,
    pred_money_amount DOUBLE PRECISION,
    pred_contacted_company TEXT,
    pred_urgency TEXT,
    problem_type_agreement DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    money_amount_agreement DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    contacted_company_agreement DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    urgency_agreement DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    overall_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    threshold_used DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    routed_to TEXT NOT NULL CHECK (routed_to IN ('auto', 'human_review')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (complaint_id, model_name)
);

CREATE TABLE IF NOT EXISTS baseline_predictions (
    complaint_id TEXT NOT NULL REFERENCES complaints(complaint_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL DEFAULT 'tfidf_logreg',
    pred_problem_type TEXT,
    prob_problem_type DOUBLE PRECISION,
    pred_contacted_company TEXT,
    prob_contacted_company DOUBLE PRECISION,
    pred_urgency TEXT,
    prob_urgency DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (complaint_id, model_name)
);
