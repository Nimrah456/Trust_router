"""Pydantic schemas for complaint records, extractions, and human labels."""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


ProblemType = Literal[
    "billing_or_fee_dispute",
    "fraud_or_unauthorized",
    "account_closure_or_access",
    "customer_service_or_communication",
    "credit_reporting_or_collections",
    "rewards_or_terms",
    "other",
]

ContactedCompany = Literal["yes", "no", "unclear"]
UrgencyLevel = Literal["high", "normal"]


class ComplaintExtraction(BaseModel):
    """Structured facts extracted from a consumer complaint narrative."""

    problem_type: ProblemType = Field(
        description="Primary category of the consumer's complaint."
    )
    money_amount: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Dollar amount disputed or mentioned as harm (null if none stated).",
    )
    contacted_company: ContactedCompany = Field(
        description="Whether the consumer states they contacted the company prior to complaining."
    )
    urgency: UrgencyLevel = Field(
        description="high if immediate harm/deadline/account lockout/collections/fraud; else normal."
    )

    @field_validator("money_amount", mode="before")
    @classmethod
    def coerce_money_amount(cls, value):
        if value is None or value == "" or str(value).strip().lower() in {"null", "none", "n/a"}:
            return None
        if isinstance(value, str):
            cleaned = value.replace("$", "").replace(",", "").strip()
            return float(cleaned)
        return float(value)


class ComplaintRecord(BaseModel):
    """Normalized CFPB complaint record."""

    complaint_id: str
    date_received: Optional[date] = None
    product: Optional[str] = None
    sub_product: Optional[str] = None
    issue: Optional[str] = None
    sub_issue: Optional[str] = None
    company: Optional[str] = None
    state: Optional[str] = None
    submitted_via: Optional[str] = None
    timely_response: Optional[str] = None
    narrative: str
    narrative_clean: str = ""
    word_count: int = 0
    char_count: int = 0
    redaction_token_count: int = 0
    redaction_ratio: float = 0.0
    is_template_duplicate: bool = False
    split: Optional[Literal["tuning", "test", "unlabelled"]] = "unlabelled"


class HumanLabel(BaseModel):
    """Human annotation for a single complaint."""

    complaint_id: str
    annotator_id: str = "primary"
    problem_type: ProblemType
    money_amount: Optional[float] = Field(default=None, ge=0.0)
    contacted_company: ContactedCompany
    urgency: UrgencyLevel
    notes: str = ""
