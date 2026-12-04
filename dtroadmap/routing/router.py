"""FR8 - explicit multi-LLM routing (the "decision layer").

A task is described by explicit criteria; the router turns them into a model choice in two steps.

1. Eligibility - minimum quality
   required_quality = base(task kind) + 2 x complexity + bump(criticality)
   A model is eligible if  model.quality >= required_quality - slack(profile).
   (Hard constraints first: `local_only` tasks may only use a local model; an exhausted strong-model budget removes
   the strong tier; unavailable back-ends are removed.)

2. Selection - cheapest acceptable model
   score = w_cost x cost_norm + w_latency x latency_norm + w_energy x energy_norm  (- local bonus for low-criticality)
   The eligible model with the lowest score wins. The decision, the scores of all candidates and a human-readable
   reason are returned so the UI and the report can show *why* each model was used at each stage.

If no model is eligible (very demanding task) the best available model is used and the reason says so.
A fallback chain (ordered by score) is returned so the gateway can degrade gracefully when a call fails.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import ROUTING_PROFILES, ModelSpec

# Base quality needed per task kind (1-10 scale shared with ModelSpec.quality)
KIND_BASE = {
    "classify": 3.0,        # tagging, routing, short labelling
    "condense": 3.0,        # summarise retrieved passages into notes (repetitive, low criticality)
    "extract": 4.0,         # structured extraction from the business case
    "critique": 5.0,        # checklist-style review
    "generate_draft": 5.5,  # first draft (economical model, stage 1 of two-stage generation)
    "analyze": 7.0,         # framework-based analysis
    "reason": 8.0,          # strategic reasoning
    "generate_final": 8.5,  # final refinement (powerful model, stage 2)
}
CRITICALITY_BUMP = {"low": 0.0, "medium": 1.0, "high": 2.0}
LOCAL_BONUS = 0.4  # preference for the free, private local model on low-criticality work


@dataclass
class TaskSpec:
    name: str
    kind: str
    complexity: float = 0.5  # 0..1
    criticality: str = "medium"  # low | medium | high
    est_tokens_in: int = 1500
    est_tokens_out: int = 600
    local_only: bool = False


@dataclass
class Candidate:
    model: str
    eligible: bool
    score: float
    est_cost_usd: float
    est_latency_s: float
    est_energy_wh: float
    note: str = ""


@dataclass
class RoutingDecision:
    task: str
    model: str
    required_quality: float
    reason: str
    chain: list[str]
    candidates: list[Candidate] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"task": self.task, "model": self.model, "required_quality": round(self.required_quality, 2), "reason": self.reason,
                "chain": self.chain,
                "candidates": [{**c.__dict__, "score": round(c.score, 3), "est_cost_usd": round(c.est_cost_usd, 5),
                                "est_energy_wh": round(c.est_energy_wh, 3)} for c in self.candidates]}


class Router:
    def __init__(self, models: dict[str, ModelSpec], available: dict[str, bool], profile: str = "balanced",
                 max_strong_calls: int = 6, force_model: str | None = None):
        self.models = models
        self.available = available
        self.profile = ROUTING_PROFILES[profile]
        self.profile_name = profile
        self.max_strong_calls = max_strong_calls
        self.force_model = force_model
        self.strong_calls = 0

    # ------------------------------------------------------------------
    def required_quality(self, t: TaskSpec) -> float:
        return KIND_BASE[t.kind] + 2.0 * t.complexity + CRITICALITY_BUMP[t.criticality]

    def _estimates(self, m: ModelSpec, t: TaskSpec) -> tuple[float, float, float]:
        cost = (t.est_tokens_in * m.usd_per_m_in + t.est_tokens_out * m.usd_per_m_out) / 1e6
        latency = m.latency_s * (0.5 + (t.est_tokens_out / 1000.0))
        energy = (t.est_tokens_in + t.est_tokens_out) / 1000.0 * m.wh_per_1k_tokens
        return cost, latency, energy

    def route(self, t: TaskSpec) -> RoutingDecision:
        req = self.required_quality(t)
        if self.force_model:  # ablation / baseline mode
            return RoutingDecision(t.name, self.force_model, req, f"forced model '{self.force_model}' (baseline experiment)",
                                   [self.force_model])
        usable = {k: m for k, m in self.models.items() if self.available.get(k, False)}
        if t.local_only:
            usable = {k: m for k, m in usable.items() if m.is_local}
        budget_note = ""
        if self.strong_calls >= self.max_strong_calls:
            capped = {k: m for k, m in usable.items() if m.tier != "strong"}
            if capped:
                usable, budget_note = capped, " (strong-model budget exhausted)"
        if not usable:
            raise RuntimeError(f"no model available for task '{t.name}' (local_only={t.local_only})")

        ests = {k: self._estimates(m, t) for k, m in usable.items()}
        max_cost = max(e[0] for e in ests.values()) or 1.0
        max_lat = max(e[1] for e in ests.values()) or 1.0
        max_en = max(e[2] for e in ests.values()) or 1.0
        p = self.profile
        cands: list[Candidate] = []
        for k, m in usable.items():
            cost, lat, en = ests[k]
            eligible = m.quality >= req - p["slack"]
            score = p["w_cost"] * cost / max_cost + p["w_latency"] * lat / max_lat + p["w_energy"] * en / max_en
            if m.is_local and t.criticality == "low":
                score -= LOCAL_BONUS
            cands.append(Candidate(k, eligible, score, cost, lat, en))

        eligible = sorted([c for c in cands if c.eligible], key=lambda c: c.score)
        if eligible:
            best = eligible[0]
            others = sorted([c for c in cands if c is not best], key=lambda c: (not c.eligible, c.score))
            reason = (f"{t.kind} task, complexity {t.complexity:.2f}, criticality {t.criticality} -> needs quality >= "
                      f"{req - p['slack']:.1f}; '{best.model}' is the cheapest acceptable model{budget_note}")
        else:
            best = max(cands, key=lambda c: self.models[c.model].quality)
            others = sorted([c for c in cands if c is not best], key=lambda c: -self.models[c.model].quality)
            reason = (f"{t.kind} task needs quality {req:.1f} but no eligible model; using the best available "
                      f"('{best.model}'){budget_note}")
        if self.models[best.model].tier == "strong":
            self.strong_calls += 1
        chain = [best.model] + [c.model for c in others]
        return RoutingDecision(t.name, best.model, req, reason, chain, cands)
