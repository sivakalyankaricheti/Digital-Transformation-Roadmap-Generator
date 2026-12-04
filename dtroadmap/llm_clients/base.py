"""Common interface of all LLM back-ends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..config import ModelSpec


@dataclass
class LLMRequest:
    """One generation request.

    `payload` carries the *structured* inputs of the task (case, plan, retrieved chunks ...). Real back-ends ignore it
    (they only see `system` + `prompt`); the offline simulator uses it to compute a deterministic answer.
    """

    task: str  # e.g. "planner", "canvas", "roadmap_draft"
    system: str
    prompt: str
    json_mode: bool = True
    temperature: float = 0.2
    max_output_tokens: int = 4096
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    simulated: bool = False
    usage_reported: bool = True


class LLMUnavailable(RuntimeError):
    """Raised when a back-end cannot serve a request (no key, server down, quota exhausted ...)."""


class LLMClient(ABC):
    def __init__(self, spec: ModelSpec):
        self.spec = spec

    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    def generate(self, req: LLMRequest) -> LLMResponse: ...
