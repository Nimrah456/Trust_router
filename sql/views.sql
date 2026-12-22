-- Trust Router Analytical Views for Dashboard & Reporting

CREATE OR REPLACE VIEW vw_review_queue AS
SELECT
    rd.complaint_id,
    rd.model_name,
    c.date_received,
    c.company,
    c.state,
    c.split,
    rd.pred_problem_type,
    rd.pred_money_amount,
    rd.pred_contacted_company,
    rd.pred_urgency,
    rd.overall_confidence,
    rd.threshold_used,
    rd.routed_to,
    c.word_count,
    c.redaction_ratio,
    c.narrative_clean
FROM routing_decisions rd
JOIN complaints c ON c.complaint_id = rd.complaint_id
WHERE rd.routed_to = 'human_review'
ORDER BY
    CASE WHEN rd.pred_urgency = 'high' THEN 0 ELSE 1 END,
    rd.overall_confidence ASC,
    c.date_received DESC;

CREATE OR REPLACE VIEW vw_issue_trends AS
SELECT
    DATE_TRUNC('month', c.date_received)::DATE AS month,
    rd.model_name,
    rd.pred_problem_type AS problem_type,
    COUNT(*) AS complaint_count,
    SUM(CASE WHEN rd.pred_urgency = 'high' THEN 1 ELSE 0 END) AS high_urgency_count,
    ROUND(AVG(COALESCE(rd.pred_money_amount, 0))::NUMERIC, 2) AS avg_money_amount
FROM routing_decisions rd
JOIN complaints c ON c.complaint_id = rd.complaint_id
WHERE c.date_received IS NOT NULL
GROUP BY 1, 2, 3
ORDER BY 1 DESC, 4 DESC;

CREATE OR REPLACE VIEW vw_automation_vs_error AS
SELECT
    rd.model_name,
    c.split,
    rd.routed_to,
    COUNT(*) AS n_cases,
    ROUND(AVG(rd.overall_confidence)::NUMERIC, 4) AS mean_confidence,
    SUM(
        CASE
            WHEN hl.complaint_id IS NOT NULL AND (
                rd.pred_problem_type = hl.problem_type
                AND rd.pred_contacted_company = hl.contacted_company
                AND rd.pred_urgency = hl.urgency
                AND (
                    (rd.pred_money_amount IS NULL AND hl.money_amount IS NULL)
                    OR (
                        rd.pred_money_amount IS NOT NULL
                        AND hl.money_amount IS NOT NULL
                        AND ABS(rd.pred_money_amount - hl.money_amount)
                            <= GREATEST(1.0, 0.05 * GREATEST(ABS(rd.pred_money_amount), ABS(hl.money_amount)))
                    )
                )
            ) THEN 1 ELSE 0
        END
    ) AS exact_correct_count
FROM routing_decisions rd
JOIN complaints c ON c.complaint_id = rd.complaint_id
LEFT JOIN human_labels hl
    ON hl.complaint_id = rd.complaint_id AND hl.annotator_id = 'primary'
GROUP BY rd.model_name, c.split, rd.routed_to;
