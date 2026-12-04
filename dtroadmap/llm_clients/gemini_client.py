"""Gemini back-end (google-genai SDK) used for the `gemini-flash` and `gemini-pro` models.

Free-tier friendly: automatic retry with exponential back-off on rate limits (HTTP 429) / transient errors (503),
optional minimum interval between calls (GEMINI_MIN_INTERVAL_S), and thinking disabled on Flash for simple tasks
so that "thought" tokens do not eat the quota.
"""
from __future__ import annotations

import os
import time

from ..config import ModelSpec
from ..utils.helpers import estimate_tokens, get_logger
from .base import LLMClient, LLMRequest, LLMResponse, LLMUnavailable

log = get_logger("gemini")
_last_call = 0.0


class GeminiClient(LLMClient):
    def __init__(self, spec: ModelSpec, max_retries: int = 4):
        super().__init__(spec)
        self.max_retries = max_retries
        self._client = None

    def available(self) -> bool:
        if not os.getenv("GEMINI_API_KEY"):
            return False
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return False
        return True

    def _c(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return self._client

    def generate(self, req: LLMRequest) -> LLMResponse:
        global _last_call
        if not self.available():
            raise LLMUnavailable("GEMINI_API_KEY not set or google-genai not installed")
        from google.genai import types

        cfg = dict(system_instruction=req.system, temperature=req.temperature, max_output_tokens=req.max_output_tokens)
        if req.json_mode:
            cfg["response_mime_type"] = "application/json"
        if self.spec.tier == "fast":
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)  # no hidden reasoning tokens on Flash
        config = types.GenerateContentConfig(**cfg)

        min_gap = float(os.getenv("GEMINI_MIN_INTERVAL_S", "0"))
        delay = 5.0
        for attempt in range(self.max_retries + 1):
            wait = min_gap - (time.time() - _last_call)
            if wait > 0:
                time.sleep(wait)
            t0 = time.perf_counter()
            try:
                _last_call = time.time()
                res = self._c().models.generate_content(model=self.spec.model_id, contents=req.prompt, config=config)
                text = res.text or ""
                u = getattr(res, "usage_metadata", None)
                if u and getattr(u, "prompt_token_count", None) is not None:
                    t_in = int(u.prompt_token_count)
                    t_out = int((u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0))
                    reported = True
                else:
                    t_in, t_out, reported = estimate_tokens(req.system + req.prompt), estimate_tokens(text), False
                return LLMResponse(text, t_in, t_out, time.perf_counter() - t0, simulated=False, usage_reported=reported)
            except Exception as exc:  # SDK raises several error types; classify by message
                msg = str(exc)
                transient = any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "timed out"))
                if transient and attempt < self.max_retries:
                    log.warning("%s transient error (%s); retry %d in %.0fs", self.spec.model_id, msg[:80], attempt + 1, delay)
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LLMUnavailable(f"{self.spec.model_id}: {msg[:300]}") from exc
        raise LLMUnavailable("retries exhausted")
