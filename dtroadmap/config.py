"""Central configuration: paths, model registry (price / quality / latency / energy priors) and run settings.

Every tunable of the system lives here so that the report, the router and the UI all read the same numbers.
Secrets (API keys) come from environment variables or a local `.env` file and are never hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path | None = None) -> None:
    """Tiny .env loader (avoids an extra dependency). Existing environment variables win."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()

DATA_DIR = Path(os.getenv("DT_DATA_DIR", ROOT / "data"))
CORPUS_DIR = DATA_DIR / "corpus"
STORE_DIR = DATA_DIR / "vector_store"
CACHE_DIR = DATA_DIR / "cache"
RUNS_DIR = DATA_DIR / "runs"
EXAMPLES_DIR = ROOT / "examples"


# --------------------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Static description of one LLM the router can choose from.

    `quality` (1-10) is a *prior* used by the routing policy, not a benchmark score.
    `usd_per_m_*` are indicative list prices (USD per million tokens); check the provider page before quoting them.
    `wh_per_1k_tokens` is a *planning assumption* used only to compare strategies (Green-AI view), not a measurement.
    """

    key: str
    label: str
    provider: str  # "gemini" | "ollama"
    model_id: str
    tier: str  # "fast" | "strong" | "local"
    quality: float
    usd_per_m_in: float
    usd_per_m_out: float
    latency_s: float  # typical latency for a ~1k-token answer
    wh_per_1k_tokens: float
    is_local: bool = False


def get_models() -> dict[str, ModelSpec]:
    return {
        "gemini-flash": ModelSpec(
            key="gemini-flash", label="Gemini Flash", provider="gemini",
            model_id=os.getenv("GEMINI_FLASH_MODEL", "gemini-2.5-flash"), tier="fast", quality=7.0,
            usd_per_m_in=0.30, usd_per_m_out=2.50, latency_s=4.0, wh_per_1k_tokens=0.10),
        "gemini-pro": ModelSpec(
            key="gemini-pro", label="Gemini Pro", provider="gemini",
            model_id=os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-pro"), tier="strong", quality=9.0,
            usd_per_m_in=1.25, usd_per_m_out=10.00, latency_s=15.0, wh_per_1k_tokens=0.40),
        "llama-local": ModelSpec(
            key="llama-local", label="Llama (local, Ollama)", provider="ollama",
            model_id=os.getenv("OLLAMA_MODEL", "llama3.2"), tier="local", quality=4.5,
            usd_per_m_in=0.0, usd_per_m_out=0.0, latency_s=9.0, wh_per_1k_tokens=0.30, is_local=True),
    }


# --------------------------------------------------------------------------------------
# Routing profiles: weights of the (normalised) cost / latency / energy terms and quality slack
# --------------------------------------------------------------------------------------
ROUTING_PROFILES = {
    # slack = how far below the "required quality" a model may be and still be eligible
    "economy": {"w_cost": 0.5, "w_latency": 0.2, "w_energy": 0.3, "slack": 1.5},
    "balanced": {"w_cost": 0.4, "w_latency": 0.3, "w_energy": 0.3, "slack": 1.0},
    "quality": {"w_cost": 0.1, "w_latency": 0.1, "w_energy": 0.1, "slack": 0.0},
}


@dataclass
class Settings:
    """Run-time settings. Defaults are chosen for a free-tier / credit-limited Gemini account."""

    # --- RAG ---
    chunk_words: int = 200
    overlap_words: int = 40
    embedder: str = field(default_factory=lambda: os.getenv("DT_EMBEDDER", "lsa"))  # lsa | gemini | st
    top_k: int = 5
    pack_token_budget: int = 900  # max tokens of retrieved context injected into ONE agent prompt
    # --- LLM / routing ---
    llm_mode: str = field(default_factory=lambda: os.getenv("DT_LLM_MODE", "auto"))  # auto | live | mock
    routing_profile: str = "balanced"
    max_strong_calls_per_run: int = 6  # budget guard for the expensive model
    force_model: str | None = None  # ablation: send every call to one model (baseline experiments)
    use_cache: bool = True
    # --- pipeline ---
    depth: str = "auto"  # auto | quick | standard | deep
    horizon_quarters: int = 12
    eval_threshold: float = 70.0  # below this score a revision pass is triggered (standard/deep)
    seed: int = 42


def settings_from_env() -> Settings:
    return Settings()
