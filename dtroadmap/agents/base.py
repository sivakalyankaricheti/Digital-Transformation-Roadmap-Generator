"""Shared agent infrastructure: run context, context packs, compact serialisers.

Each agent is defined by a role, a clear instruction (its prompt template), identified inputs and an expected output
(a Pydantic schema) - see `prompts.AGENT_CATALOG` and the class attributes below.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..config import Settings
from ..llm_clients.gateway import LLMGateway, TraceRecord
from ..retrieval.retriever import Hit, Retriever
from ..routing.router import TaskSpec
from ..schemas import CanvasAnalysis, Evaluation, PlannerOutput, Roadmap, Strategy
from ..utils.helpers import estimate_tokens


@dataclass
class ContextPack:
    """The (budget-limited) retrieved context injected into ONE agent prompt."""

    name: str
    text: str
    hits: list[Hit]
    raw_tokens: int  # tokens of the passages before compression
    injected_tokens: int
    condensed: bool = False
    notes: list[dict] = field(default_factory=list)  # [{"text":..., "cite":...}] when condensed

    def chunk_ids(self) -> list[str]:
        return [h.chunk.chunk_id for h in self.hits]


@dataclass
class RunContext:
    settings: Settings
    gateway: LLMGateway
    retriever: Retriever
    case: str
    depth: str
    complexity: float
    progress: Callable[[str, str], None] = lambda stage, msg: None
    plan: Optional[PlannerOutput] = None
    packs: dict[str, ContextPack] = field(default_factory=dict)
    canvas: Optional[CanvasAnalysis] = None
    strategy: Optional[Strategy] = None
    draft: Optional[Roadmap] = None
    roadmap: Optional[Roadmap] = None
    evaluation: Optional[Evaluation] = None
    decisions: list[str] = field(default_factory=list)  # conditional-execution log (what was skipped and why)

    def task(self, name: str, kind: str, prompt_chars: int, est_out: int, criticality: str = "medium",
             complexity: float | None = None, local_only: bool = False) -> TaskSpec:
        crit = "low" if (self.depth == "quick" and criticality == "medium") else criticality  # quick mode: cheaper models
        return TaskSpec(name=name, kind=kind, complexity=self.complexity if complexity is None else complexity,
                        criticality=crit, est_tokens_in=prompt_chars // 4, est_tokens_out=est_out, local_only=local_only)

    def call(self, **kw) -> tuple[object, TraceRecord]:
        return self.gateway.call(**kw)


class Agent:
    """Base class: subclasses set `name`, `role`, `inputs`, `output` and implement `run`."""

    name = "agent"
    role = ""
    inputs = ""
    output = ""

    def run(self, ctx: RunContext) -> None:  # pragma: no cover - interface
        raise NotImplementedError


# ---------------------------------------------------------------- compact serialisers (token-lean prompt inputs)
def plan_compact(p: PlannerOutput) -> str:
    d = {"company": p.company, "sector": p.sector, "size": p.size, "objectives": p.objectives, "stakes": p.stakes[:5],
         "constraints": p.constraints[:5], "why": [f"{x.driver} ({x.strength})" for x in p.why_drivers], "purpose": p.why_purpose,
         "what": [f"{x.category} ({x.priority})" for x in p.what_priorities], "how": p.how_approach, "currency": p.currency}
    return json.dumps(d, ensure_ascii=False)


def canvas_compact(c: CanvasAnalysis) -> str:
    return "\n".join(f"{f.field} | maturity {f.maturity}/5 | relevance {f.relevance} | gaps: {'; '.join(f.gaps[:2])}" for f in c.fields)


def strategy_compact(s: Strategy) -> str:
    d = {"purpose": s.purpose, "vision": s.vision, "pillars": s.pillars.model_dump(),
         "phases": [p.model_dump() for p in s.phases], "quick_win_themes": s.quick_win_themes,
         "pitfalls": [p.risk for p in s.pitfalls[:4]]}
    return json.dumps(d, ensure_ascii=False)


def roadmap_compact(r: Roadmap) -> str:
    rows = []
    for i in r.initiatives:
        rows.append({"id": i.id, "title": i.title, "field": i.action_field, "prio": i.priority, "qw": i.quick_win, "owner": i.owner,
                     "q": f"{i.start_quarter}-{i.end_quarter}", "budget": i.budget, "kpis": [k.name + ": " + k.target for k in i.kpis],
                     "risks": i.risks[:2], "deps": i.dependencies, "cites": i.citations})
    return json.dumps({"vision": r.vision, "horizon": r.horizon_quarters, "initiatives": rows}, ensure_ascii=False)


def estimate_case_complexity(case: str) -> float:
    """0..1 complexity of a business case: length, breadth (distinct themes), constraints/uncertainty cues.

    Used for (a) routing (complexity enters the required-quality formula) and (b) conditional execution (depth=auto).
    """
    low = case.lower()
    n_words = len(case.split())
    themes = ["customer", "technolog", "data", "cloud", "process", "automat", "culture", "employee", "skill", "marketing",
              "business model", "subscription", "platform", "partner", "supplier", "regulat", "compliance", "security", "gdpr"]
    breadth = sum(t in low for t in themes) / len(themes)
    cues = sum(c in low for c in ["budget", "limited", "constraint", "risk", "legacy", "regulat", "resistance", "shortage", "deadline"])
    return round(min(1.0, 0.35 * min(1.0, n_words / 700) + 0.4 * min(1.0, breadth * 1.6) + 0.25 * min(1.0, cues / 4)), 2)


def resolve_depth(requested: str, complexity: float) -> str:
    if requested in {"quick", "standard", "deep"}:
        return requested
    return "quick" if complexity < 0.30 else ("deep" if complexity > 0.70 else "standard")


def tokens(text: str) -> int:
    return estimate_tokens(text)
