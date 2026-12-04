"""Local open-source model through Ollama (e.g. `ollama pull llama3.2`). No API credit, data never leaves the machine."""
from __future__ import annotations

import os
import time

import requests

from ..config import ModelSpec
from ..utils.helpers import estimate_tokens
from .base import LLMClient, LLMRequest, LLMResponse, LLMUnavailable


class OllamaClient(LLMClient):
    def __init__(self, spec: ModelSpec, host: str | None = None, timeout: float = 180.0):
        super().__init__(spec)
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self._available: bool | None = None

    def available(self) -> bool:
        if self._available is None:
            try:
                r = requests.get(f"{self.host}/api/tags", timeout=1.5)
                names = [m.get("name", "") for m in r.json().get("models", [])]
                self._available = r.ok and any(n.split(":")[0] == self.spec.model_id.split(":")[0] for n in names)
            except Exception:
                self._available = False
        return self._available

    def generate(self, req: LLMRequest) -> LLMResponse:
        body = {
            "model": self.spec.model_id,
            "stream": False,
            "messages": [{"role": "system", "content": req.system}, {"role": "user", "content": req.prompt}],
            "options": {"temperature": req.temperature, "num_predict": req.max_output_tokens, "num_ctx": 8192},
        }
        if req.json_mode:
            body["format"] = "json"
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
        except Exception as exc:
            raise LLMUnavailable(f"ollama {self.spec.model_id}: {str(exc)[:200]}") from exc
        text = data.get("message", {}).get("content", "")
        t_in = data.get("prompt_eval_count") or estimate_tokens(req.system + req.prompt)
        t_out = data.get("eval_count") or estimate_tokens(text)
        return LLMResponse(text, int(t_in), int(t_out), time.perf_counter() - t0, simulated=False,
                           usage_reported="eval_count" in data)
