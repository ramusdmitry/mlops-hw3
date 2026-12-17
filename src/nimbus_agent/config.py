"""Versioned configuration loader and runtime settings."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _interpolate_env(value: Any) -> Any:
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            env_val = os.environ.get(var_name)
            return env_val if (env_val is not None and env_val != "") else default

        return _ENV_PATTERN.sub(_repl, value)
    if isinstance(value, dict):
        return {k: _interpolate_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env(v) for v in value]
    return value


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class PricingConfig(BaseModel):
    currency: str = "RUB"
    input_per_1m_tokens: float = 0.0
    output_per_1m_tokens: float = 0.0
    source: str = ""
    effective_date: str = ""


class ModelConfig(BaseModel):
    provider: Literal["openai_compatible", "mock"] = "openai_compatible"
    api_base: str = "https://foundation-models.api.cloud.ru/v1"
    model_id: str = "GigaChat/GigaChat-4-708B-A41"
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = 42
    max_output_tokens: int = 768
    timeout_seconds: float = 60.0
    max_retries: int = 2
    retry_backoff_base_seconds: float = 1.0
    supports_streaming: bool = True
    supports_tool_calling: bool = True
    context_window_tokens: int = 1000000
    pricing: PricingConfig = Field(default_factory=PricingConfig)


class PromptConfig(BaseModel):
    version: str = "v1"
    file: str = "configs/prompts/v1_support_agent.txt"


class ToolsConfig(BaseModel):
    schema_version: str = "v1"


class EmbeddingsConfig(BaseModel):
    provider: Literal["local_fastembed", "openai_compatible", "mock"] = "local_fastembed"
    local_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    api_base: str = "https://foundation-models.api.cloud.ru/v1"
    api_model: str = "BAAI/bge-m3"
    vector_size: int = 384
    api_vector_size: int = 1024
    pricing: PricingConfig = Field(default_factory=PricingConfig)

    @property
    def active_model_name(self) -> str:
        if self.provider == "openai_compatible":
            return self.api_model
        if self.provider == "mock":
            return "mock-hash-embedder-v1"
        return self.local_model

    @property
    def active_vector_size(self) -> int:
        if self.provider == "openai_compatible":
            return self.api_vector_size
        return self.vector_size


class RetrievalConfig(BaseModel):
    index_version: str = "idx-v1"
    mode: Literal["dense", "hybrid_rrf"] = "dense"
    top_k: int = 5
    chunk_size_chars: int = 600
    chunk_overlap_chars: int = 100
    min_dense_score: float = 0.15
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 0.0
    auto_prefetch_knowledge: bool = True


class MemoryConfig(BaseModel):
    top_k: int = 5
    min_score: float = 0.10


class BudgetsConfig(BaseModel):
    max_input_chars: int = 8000
    max_context_tokens: int = 6000
    max_history_messages: int = 10
    max_agent_steps: int = 5
    max_tool_calls: int = 6
    max_repeated_tool_calls: int = 2
    request_deadline_seconds: float = 90.0
    max_concurrent_requests: int = 8
    domain_api_timeout_seconds: float = 5.0
    domain_api_max_retries: int = 2


class AgentConfig(BaseModel):
    config_name: str
    config_version: str
    description: str = ""
    model: ModelConfig = Field(default_factory=ModelConfig)
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)


class RuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    agent_config: str = Field(default="baseline", alias="AGENT_CONFIG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    database_url: str = Field(
        default="postgresql://nimbus:nimbus_dev_password@localhost:5432/nimbusdesk",
        alias="DATABASE_URL",
    )
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    domain_api_url: str = Field(default="http://localhost:8001", alias="DOMAIN_API_URL")
    agent_app_url: str = Field(default="http://localhost:8000", alias="AGENT_APP_URL")

    otel_exporter_otlp_traces_endpoint: str = Field(
        default="http://localhost:6006/v1/traces",
        alias="OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    )
    phoenix_ui_url: str = Field(default="http://localhost:6006", alias="PHOENIX_UI_URL")
    otel_service_name: str = Field(default="nimbus-support-agent", alias="OTEL_SERVICE_NAME")
    enable_otlp_export: bool = Field(default=True, alias="ENABLE_OTLP_EXPORT")

    token_alice: str = Field(default="tok_alice_aurora_dev", alias="TOKEN_ALICE")
    token_anton: str = Field(default="tok_anton_aurora_dev", alias="TOKEN_ANTON")
    token_olga: str = Field(default="tok_olga_aurora_op_dev", alias="TOKEN_OLGA")
    token_boris: str = Field(default="tok_boris_borealis_dev", alias="TOKEN_BORIS")
    admin_token: str = Field(default="tok_admin_internal_dev", alias="ADMIN_TOKEN")

    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")
    fastembed_cache_dir: str = Field(default=".fastembed_cache", alias="FASTEMBED_CACHE_DIR")

    data_dir: str = Field(default="data", alias="DATA_DIR")
    configs_dir: str = Field(default="configs", alias="CONFIGS_DIR")

    def resolve_data_dir(self) -> Path:
        p = Path(self.data_dir)
        if p.is_absolute():
            return p
        return Path.cwd() / p

    def resolve_configs_dir(self) -> Path:
        p = Path(self.configs_dir)
        if p.is_absolute():
            return p
        return Path.cwd() / p

    def secret_values(self) -> list[str]:
        candidates = [
            self.llm_api_key,
            self.embedding_api_key,
            self.token_alice,
            self.token_anton,
            self.token_olga,
            self.token_boris,
            self.admin_token,
        ]
        return [s for s in candidates if s and len(s) >= 6]


def agent_code_hash() -> str:
    """Identify packaged Python sources independently of checkout/install location."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class VersionManifest(BaseModel):
    code_hash: str
    config_name: str
    config_version: str
    config_hash: str
    prompt_version: str
    prompt_hash: str
    tools_schema_version: str
    index_version: str
    retrieval_mode: str
    embedding_provider: str
    embedding_model: str
    model_provider: str
    model_id: str
    corpus_hash: str


def load_agent_config(
    config_name: str | None = None,
    settings: RuntimeSettings | None = None,
) -> tuple[AgentConfig, str, VersionManifest]:
    """Load YAML config, system prompt text, and version manifest."""
    settings = settings or RuntimeSettings()
    name = config_name or settings.agent_config
    configs_dir = settings.resolve_configs_dir()
    config_path = Path(name)
    if not config_path.exists():
        config_path = configs_dir / f"{name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Agent config not found: {config_path}")

    raw_text = config_path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text)
    interpolated = _interpolate_env(raw_data)
    cfg = AgentConfig.model_validate(interpolated)

    prompt_path = Path(cfg.prompt.file)
    if not prompt_path.is_absolute():
        # Try relative to cwd, then parent of configs_dir
        if not prompt_path.exists():
            alt = configs_dir.parent / cfg.prompt.file
            if alt.exists():
                prompt_path = alt
    prompt_text = prompt_path.read_text(encoding="utf-8")

    corpus_path = settings.resolve_data_dir() / "knowledge.jsonl"
    manifest = VersionManifest(
        code_hash=agent_code_hash(),
        config_name=cfg.config_name,
        config_version=cfg.config_version,
        config_hash=sha256_text(cfg.model_dump_json()),
        prompt_version=cfg.prompt.version,
        prompt_hash=sha256_text(prompt_text),
        tools_schema_version=cfg.tools.schema_version,
        index_version=cfg.retrieval.index_version,
        retrieval_mode=cfg.retrieval.mode,
        embedding_provider=cfg.embeddings.provider,
        embedding_model=cfg.embeddings.active_model_name,
        model_provider=cfg.model.provider,
        model_id=cfg.model.model_id,
        corpus_hash=sha256_file(corpus_path),
    )
    return cfg, prompt_text, manifest
