# Trust Router — Human Labelling Guide

This guide defines consistent rules for labelling the 500 sampled CFPB credit card complaint narratives (200 **tuning**, 300 **locked test**, plus 100 overlap cases for inter-annotator agreement).

---

## 1. `problem_type` (Primary Complaint Category)
Choose the **single primary** issue described in the narrative:

| Label | Definition & Examples |
|---|---|
| `billing_or_fee_dispute` | Unexpected late fees, annual fees, interest charges, balance calculation errors, billing statement disputes, or payment processing errors. |
| `fraud_or_unauthorized` | Unrecognized charges, stolen card/account takeover, identity theft, or disputed fraudulent transactions. |
| `account_closure_or_access` | Account closed without notice, frozen/locked card, login/app access blocked, or credit limit slashed unexpectedly. |
| `customer_service_or_communication` | Rude/unhelpful agents, long hold times, contradictory information, failure to respond to inquiries or mail. |
| `credit_reporting_or_collections` | Incorrect late payment reported to credit bureaus, debt collection harassment, charge-off reporting errors. |
| `rewards_or_terms` | Missing cash back/points/miles, sign-up bonus not honored, APR promotional term changes. |
| `other` | Any complaint that does not clearly fit the six categories above. |

---

## 2. `money_amount` (Disputed or Harm Amount in USD)
- Enter the **primary dollar amount** explicitly stated as disputed, lost, overcharged, or owed (e.g., `450.00`).
- If multiple small fees are itemized, sum them only if the narrative clearly frames them as a single total dispute; otherwise enter the main disputed amount.
- If **no dollar amount** is stated (or only a credit limit is mentioned without a disputed sum), leave it blank / `null`.

---

## 3. `contacted_company` (`yes` / `no` / `unclear`)
- `yes`: The consumer explicitly states they called, chatted, emailed, or wrote to the company/bank before filing this complaint.
- `no`: The consumer explicitly states they have **not** contacted the company yet.
- `unclear`: The narrative does not state whether prior contact occurred.

---

## 4. `urgency` (`high` / `normal`)
Because urgency can be subjective, apply these strict rules:
- `high`: At least one of the following is present:
  1. Active fraud / unauthorized charges / identity theft with ongoing financial exposure.
  2. Account frozen or closed causing immediate inability to pay bills or access funds.
  3. Imminent deadline (e.g., impending collections, default, legal action, or credit bureau damage).
  4. Severe financial distress or explicit time-critical harm.
- `normal`: Standard fee disputes, rewards issues, past billing questions, or general customer service dissatisfaction without immediate ongoing harm.
