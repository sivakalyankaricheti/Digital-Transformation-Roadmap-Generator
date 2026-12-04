"""LLM gateway: the single place where agents call models.

Responsibilities
  1. ask the Router which model to use,
  2. look the answer up in the cache (zero cost on a hit),
  3. call the model (real client, or the offline simulator when the real one is unavailable and mode != "live"),
  4. parse + validate JSON against the agent's Pydantic schema (one automatic repair attempt),
  5. fall back along the routing chain if a model fails,
  6. record a TraceRecord (model, tokens, latency, cost, energy, cache hit ...) for the UI, the report and the audit log.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Type

from pydantic import BaseModel, ValidationError

from ..cache.store import ResultCache
from ..config import ModelSpec, Settings, get_models
from ..routing.router import Router, RoutingDecision, TaskSpec
from ..utils.helpers import estimate_tokens, extract_json, get_logger, sha
from .base import LLMClient, LLMRequest, LLMResponse, LLMUnavailable
from .gemini_client import GeminiClient
from .mock_client import MockClient
from .ollama_client import OllamaClient

log = get_logger("gateway")


@dataclass
class TraceRecord:
    stage: str
    agent: str
    task: str
    model: str
    model_id: str
    provider: str
    simulated: bool
    cache_hit: bool
    tokens_in: int
    tokens_out: int
    latency_s: float
    cost_usd: float
    energy_wh: float
    reason: str
    routing: dict = field(default_factory=dict)
    note: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


class LLMGateway:
    def __init__(self, settings: Settings, cache: ResultCache):
        self.settings = settings
        self.cache = cache
        self.models: dict[str, ModelSpec] = get_models()
        self.clients: dict[str, LLMClient] = {}
        self.availability: dict[str, bool] = {}
        self.real: dict[str, bool] = {}
        for key, spec in self.models.items():
            real = GeminiClient(spec) if spec.provider == "gemini" else OllamaClient(spec)
            real_ok = settings.llm_mode != "mock" and real.available()
            if real_ok:
                self.clients[key], self.availability[key], self.real[key] = real, True, True
            elif settings.llm_mode == "live":
                self.clients[key], self.availability[key], self.real[key] = real, False, False
            else:  # auto / mock: transparent offline simulator, flagged "simulated" everywhere
                self.clients[key], self.availability[key], self.real[key] = MockClient(spec), True, False
        self.router = self.new_router()
        self.trace: list[TraceRecord] = []

    def new_router(self) -> Router:
        return Router(self.models, self.availability, self.settings.routing_profile, self.settings.max_strong_calls_per_run,
                      self.settings.force_model)

    def reset_run(self) -> None:
        """Start of a pipeline run: fresh budget counters and an empty trace."""
        self.router = self.new_router()
        self.trace = []

    def status(self) -> dict:
        return {k: {"label": m.label, "model_id": m.model_id, "provider": m.provider, "tier": m.tier,
                    "mode": "live" if self.real[k] else ("simulated" if self.availability[k] else "unavailable")}
                for k, m in self.models.items()}

    # ------------------------------------------------------------------
    def call(self, *, stage: str, agent: str, task: TaskSpec, system: str, prompt: str, payload: dict[str, Any] | None = None,
             schema: Optional[Type[BaseModel]] = None, json_mode: bool = True, max_output_tokens: int = 4096,
             temperature: float = 0.2) -> tuple[Any, TraceRecord]:
        decision = self.router.route(task)
        req = LLMRequest(task=task.name, system=system, prompt=prompt, json_mode=json_mode, temperature=temperature,
                         max_output_tokens=max_output_tokens, payload=payload or {})
        last_err: Exception | None = None
        for model_key in decision.chain:
            spec = self.models[model_key]
            client = self.clients[model_key]
            if not self.availability.get(model_key, False) and not self.settings.force_model:
                continue
            cache_key = "llm:" + sha(model_key, spec.model_id, system, prompt, json_mode, temperature)
            if self.settings.use_cache:
                hit = self.cache.get(cache_key)
                if hit is not None:
                    parsed = self._parse(hit["text"], schema, json_mode)
                    rec = self._record(stage, agent, task, spec, decision, model_key, LLMResponse(hit["text"], 0, 0, 0.0, hit.get("simulated", False)),
                                       cache_hit=True, note="served from cache")
                    return parsed, rec
            try:
                resp = client.generate(req)
                parsed = self._parse(resp.text, schema, json_mode)
            except (LLMUnavailable, ValueError, ValidationError) as exc:
                # one repair attempt on the same model for malformed JSON, then fall back along the chain
                if isinstance(exc, (ValueError, ValidationError)) and json_mode:
                    try:
                        repair = LLMRequest(task=task.name, system=system, json_mode=True, temperature=0.0,
                                            max_output_tokens=max_output_tokens, payload=req.payload,
                                            prompt=prompt + "\n\nYour previous answer was not valid for the required JSON schema "
                                                   f"({str(exc)[:200]}). Return ONLY the corrected JSON object.")
                        resp = client.generate(repair)
                        parsed = self._parse(resp.text, schema, json_mode)
                        rec = self._record(stage, agent, task, spec, decision, model_key, resp, note="repaired after invalid JSON")
                        self._store(cache_key, resp)
                        return parsed, rec
                    except Exception as exc2:  # noqa: BLE001
                        exc = exc2
                last_err = exc
                log.warning("%s failed on %s (%s); trying next model in chain", task.name, model_key, str(exc)[:120])
                continue
            note = "" if model_key == decision.model else f"fallback from '{decision.model}'"
            rec = self._record(stage, agent, task, spec, decision, model_key, resp, note=note)
            self._store(cache_key, resp)
            return parsed, rec
        raise RuntimeError(f"All models failed for task '{task.name}': {last_err}")

    # ------------------------------------------------------------------
    def _store(self, key: str, resp: LLMResponse) -> None:
        if self.settings.use_cache:
            self.cache.put(key, {"text": resp.text, "simulated": resp.simulated})

    @staticmethod
    def _parse(text: str, schema: Optional[Type[BaseModel]], json_mode: bool) -> Any:
        if not json_mode:
            return text
        data = extract_json(text)
        return schema.model_validate(data) if schema else data

    def _record(self, stage, agent, task: TaskSpec, spec: ModelSpec, decision: RoutingDecision, model_key: str,
                resp: LLMResponse, cache_hit: bool = False, note: str = "") -> TraceRecord:
        t_in, t_out = (0, 0) if cache_hit else (resp.tokens_in, resp.tokens_out)
        cost = (t_in * spec.usd_per_m_in + t_out * spec.usd_per_m_out) / 1e6
        energy = (t_in + t_out) / 1000.0 * spec.wh_per_1k_tokens
        rec = TraceRecord(stage=stage, agent=agent, task=task.name, model=model_key, model_id=spec.model_id, provider=spec.provider,
                          simulated=resp.simulated or not self.real.get(model_key, False), cache_hit=cache_hit, tokens_in=t_in,
                          tokens_out=t_out, latency_s=round(resp.latency_s, 3), cost_usd=cost, energy_wh=energy,
                          reason=decision.reason, routing=decision.to_dict(), note=note)
        self.trace.append(rec)
        return rec
