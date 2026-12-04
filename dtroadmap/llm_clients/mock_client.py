"""Offline simulator back-end (see mock_logic.py for what it is and is not)."""
from __future__ import annotations

import json

from ..config import ModelSpec
from ..utils.helpers import estimate_tokens
from . import mock_logic
from .base import LLMClient, LLMRequest, LLMResponse


class MockClient(LLMClient):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec)

    def available(self) -> bool:
        return True

    def generate(self, req: LLMRequest) -> LLMResponse:
        task = req.task
        handler = mock_logic.condense if task.startswith("condense") else mock_logic.HANDLERS.get(task)
        if handler is None:
            raise ValueError(f"simulator has no handler for task '{task}'")
        payload = dict(req.payload)
        if task == "roadmap_revise":
            payload["draft"] = payload.get("draft")
        if task == "evaluator":
            payload["plan_text"] = payload.get("plan_text") or " ".join(payload.get("plan", {}).get("constraints", []))
        data = handler(payload)
        text = json.dumps(data, ensure_ascii=False)
        t_in, t_out = estimate_tokens(req.system + req.prompt), estimate_tokens(text)
        # latency is an ESTIMATE from the model prior (no sleeping); the response is flagged simulated
        latency = self.spec.latency_s * (0.5 + t_out / 1000.0)
        return LLMResponse(text, t_in, t_out, latency, simulated=True, usage_reported=False)
