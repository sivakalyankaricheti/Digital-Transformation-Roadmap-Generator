"""Small shared helpers (hashing, token estimation, robust JSON extraction, timing, logging)."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from contextlib import contextmanager
from typing import Any, Iterator


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def sha(*parts: Any, n: int = 16) -> str:
    """Stable short hash of arbitrary parts (used for cache keys and corpus fingerprints)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8", errors="ignore"))
        h.update(b"\x1f")
    return h.hexdigest()[:n]


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token for English). Used when a provider reports no usage."""
    return max(1, len(text) // 4)


@contextmanager
def timer() -> Iterator[dict]:
    box = {"seconds": 0.0}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - t0


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def extract_json(text: str) -> Any:
    """Parse JSON from an LLM answer, tolerating code fences, prose around the object and trailing commas."""
    s = _FENCE.sub("", text.strip())
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start = min([i for i in (s.find("{"), s.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON object found in model output")
    end = max(s.rfind("}"), s.rfind("]"))
    candidate = re.sub(r",\s*([}\]])", r"\1", s[start : end + 1])
    return json.loads(candidate)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'’-]+", text.lower())


def truncate_words(text: str, max_words: int) -> str:
    w = text.split()
    return text if len(w) <= max_words else " ".join(w[:max_words]) + " ..."


def extract_budget_cap(text: str) -> int | None:
    """Return an explicitly stated maximum investment/budget in the case text, if present."""
    patterns = (
        r"\bmaximum(?:\s+[\w-]+){0,5}\s+(?:budget|investment(?:\s+envelope)?|envelope)\s*(?:is|of|:)?\s*[€$£]\s*([\d,]+)\s*(k)?\b",
        r"\b(?:budget|investment)\s+(?:cap|limit)\s*(?:is|of|:)?\s*[€$£]\s*([\d,]+)\s*(k)?\b",
        r"\b(?:cap|limit)\s+of\s*[€$£]\s*([\d,]+)\s*(k)?\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            amount = int(match.group(1).replace(",", ""))
            return amount * (1000 if match.group(2) else 1)
    return None
