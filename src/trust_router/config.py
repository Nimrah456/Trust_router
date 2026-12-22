"""Configuration loader for Trust Router."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProjectConfig(BaseModel):
    name: str = "Trust Router"
    random_seed: int = 42


class CFPBConfig(BaseModel):
    api_base_url: str
    product: str = "Credit card"
    date_received_min: str = "2023-01-01"
    date_received_max: str = "2025-12-31"
    sample_size: int = 2000
    page_size: int = 100
    request_timeout_sec: int = 30
    raw_output_path: str = "data/raw/cfpb_complaints_sample.jsonl"


class DatasetConfig(BaseModel):
    tuning_size: int = 200
    test_size: int = 300
    agreement_overlap_size: int = 100
    min_narrative_chars: int = 40
    template_jaccard_threshold: float = 0.90


class LabelsConfig(BaseModel):
    problem_types: list[str]
    contacted_company_values: list[str]
    urgency_values: list[str]


class OllamaModelsConfig(BaseModel):
    qwen: str = "qwen3.5:4b"
    gemma: str = "gemma4:e2b"


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    models: OllamaModelsConfig = Field(default_factory=OllamaModelsConfig)
    runs_per_complaint: int = 3
    temperature: float = 0.3
    max_retries: int = 3
    timeout_sec: int = 120
    batch_output_dir: str = "data/processed/slm_extractions"


class RoutingConfig(BaseModel):
    max_allowed_error_rate: float = 0.05
    min_tuning_cases_for_threshold: int = 20


class EvaluationConfig(BaseModel):
    bootstrap_iterations: int = 1000
    confidence_level: float = 0.95
    short_text_max_words: int = 75
    long_text_min_words: int = 200
    heavy_redaction_min_ratio: float = 0.05
    report_output_dir: str = "reports"


class DatabaseConfig(BaseModel):
    host: str = "localhost"
    port: int = 5432
    dbname: str = "trust_router"
    user: str = "postgres"
    password: str = ""

    def dsn(self) -> str:
        return (
            f"host={self.host} port={self.port} dbname={self.dbname} "
            f"user={self.user} password={self.password}"
        )


class AppConfig(BaseModel):
    project: ProjectConfig
    cfpb: CFPBConfig
    dataset: DatasetConfig
    labels: LabelsConfig
    ollama: OllamaConfig
    routing: RoutingConfig
    evaluation: EvaluationConfig
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML config and merge environment overrides from .env."""
    load_dotenv(PROJECT_ROOT / ".env")

    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    # Environment overrides
    ollama_url = os.getenv("OLLAMA_BASE_URL")
    if ollama_url:
        raw.setdefault("ollama", {})["base_url"] = ollama_url

    qwen_model = os.getenv("QWEN_MODEL")
    if qwen_model:
        raw.setdefault("ollama", {}).setdefault("models", {})["qwen"] = qwen_model

    gemma_model = os.getenv("GEMMA_MODEL")
    if gemma_model:
        raw.setdefault("ollama", {}).setdefault("models", {})["gemma"] = gemma_model

    db_cfg = DatabaseConfig(
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=os.getenv("PGDATABASE", "trust_router"),
        user=os.getenv("PGUSER", "postgres"),
        password=os.getenv("PGPASSWORD", ""),
    )
    raw["database"] = db_cfg.model_dump()
    return AppConfig(**raw)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
