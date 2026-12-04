"""Roadmap Generator Agent (FR6) - two-stage generation (optimisation #8).

Stage 1 (draft)  : economical model (Gemini Flash) produces a first structured roadmap.
Stage 2 (refine) : powerful model (Gemini Pro) improves it (measurable KPIs, risks, dependencies, feasibility).
Stage 3 (revise) : only if the Evaluator finds blocking issues - the strong model fixes ONLY the listed issues.
In `quick` mode the draft is the final result (no refinement call).
"""
from __future__ import annotations

import json

from ..schemas import CANVAS_FIELDS, Roadmap
from ..utils.helpers import extract_budget_cap
from .base import Agent, RunContext, canvas_compact, plan_compact, roadmap_compact, strategy_compact
from .prompts import (ROADMAP_DRAFT_USER, ROADMAP_REFINE_USER, ROADMAP_REVISE_USER, ROADMAP_SCHEMA, ROADMAP_SYSTEM, render)

MAX_PARALLEL = {"micro": 3, "small": 4, "medium": 5, "large": 7}


def max_parallel(size: str) -> int:
    s = (size or "").lower()
    for key, val in (("micro", 3), ("small", 4), ("sme", 4), ("medium", 5), ("large", 7)):
        if key in s:
            return val
    return 4


def normalize(r: Roadmap, ctx: RunContext, stage: str) -> Roadmap:
    """Deterministic post-processing: unique ids, quarters inside the horizon, only real citations, defaults."""
    valid_ids = set()
    for p in ctx.packs.values():
        valid_ids.update(p.chunk_ids())
    horizon = ctx.settings.horizon_quarters
    r.horizon_quarters = horizon
    r.currency = ctx.plan.currency or r.currency
    r.company = r.company or ctx.plan.company
    seen: set[str] = set()
    for n, i in enumerate(r.initiatives, start=1):
        if not i.id or i.id in seen:
            i.id = f"I{n}"
        seen.add(i.id)
        if i.action_field not in CANVAS_FIELDS:  # tolerate near-miss names from the LLM
            match = next((f for f in CANVAS_FIELDS if f.lower().split()[0] in i.action_field.lower()), None)
            i.action_field = match or i.action_field
        i.start_quarter = max(1, min(i.start_quarter, horizon))
        i.duration_quarters = max(1, min(i.duration_quarters, horizon - i.start_quarter + 1))
        i.citations = [c for c in i.citations if c in valid_ids]
        i.dependencies = [d for d in i.dependencies if d in {x.id for x in r.initiatives} and d != i.id]
        for m in i.milestones:
            m.quarter = max(1, min(m.quarter, horizon))
    cap = extract_budget_cap(ctx.case)
    total = sum(i.budget for i in r.initiatives)
    if cap is not None and total > cap and total > 0:
        assigned = 0
        for i in r.initiatives[:-1]:
            i.budget = int((i.budget / total * cap) // 100) * 100
            assigned += i.budget
        if r.initiatives:
            r.initiatives[-1].budget = max(0, cap - assigned)
        note = f"Initiative estimates proportionally scaled to fit the stated {r.currency} {cap:,} case cap; validate with supplier quotes."
        if note not in r.assumptions:
            r.assumptions.append(note)
        for i in r.initiatives:
            if "scaled to stated cap" not in i.budget_note.lower():
                i.budget_note = (i.budget_note.rstrip(".") + "; scaled to stated cap").strip("; ")
    r.stage = stage
    return r


class RoadmapGeneratorAgent(Agent):
    name = "Roadmap Generator Agent"
    role = "Transform the analysis and the strategy into a structured, feasible roadmap (initiatives, owners, budget, milestones, KPIs)."
    inputs = "plan + canvas analysis + strategy + roadmap guidance"
    output = "Roadmap"

    def _payload(self, ctx: RunContext) -> dict:
        return {"case": ctx.case, "plan": ctx.plan.model_dump(), "canvas": ctx.canvas.model_dump(), "strategy": ctx.strategy.model_dump(),
                "chunks": [{"id": h.chunk.chunk_id, "text": h.chunk.text, "citation": h.chunk.citation, "tags": h.chunk.tags}
                           for p in ctx.packs.values() for h in p.hits],
                "horizon": ctx.settings.horizon_quarters}

    def draft(self, ctx: RunContext) -> None:
        pack = ctx.packs["roadmap"]
        prompt = render(ROADMAP_DRAFT_USER, plan=plan_compact(ctx.plan), canvas=canvas_compact(ctx.canvas),
                        strategy=strategy_compact(ctx.strategy), context=pack.text, horizon=ctx.settings.horizon_quarters,
                        schema=ROADMAP_SCHEMA)
        task = ctx.task("roadmap_draft", "generate_draft", len(prompt) + len(ROADMAP_SYSTEM), 1800, criticality="medium")
        rm, _ = ctx.call(stage="7-roadmap-draft", agent=self.name, task=task, system=ROADMAP_SYSTEM, prompt=prompt,
                         payload={**self._payload(ctx), "mode": "draft"}, schema=Roadmap, max_output_tokens=5000)
        ctx.draft = normalize(rm, ctx, "draft")
        ctx.roadmap = ctx.draft

    def refine(self, ctx: RunContext) -> None:
        prompt = render(ROADMAP_REFINE_USER, plan=plan_compact(ctx.plan), strategy=strategy_compact(ctx.strategy),
                        draft=ctx.draft.model_dump_json(exclude_none=True), horizon=ctx.settings.horizon_quarters,
                        max_parallel=max_parallel(ctx.plan.size), schema=ROADMAP_SCHEMA)
        task = ctx.task("roadmap_refine", "generate_final", len(prompt) + len(ROADMAP_SYSTEM), 2600, criticality="high")
        rm, _ = ctx.call(stage="8-roadmap-refine", agent=self.name, task=task, system=ROADMAP_SYSTEM, prompt=prompt,
                         payload={**self._payload(ctx), "mode": "refine", "draft": ctx.draft.model_dump()}, schema=Roadmap,
                         max_output_tokens=6000)
        ctx.roadmap = normalize(rm, ctx, "final")

    def revise(self, ctx: RunContext, issues: list) -> None:
        issue_txt = "\n".join(f"- [{i.severity}] {i.initiative_id or 'portfolio'}: {i.message}" for i in issues)
        prompt = render(ROADMAP_REVISE_USER, plan=plan_compact(ctx.plan), roadmap=ctx.roadmap.model_dump_json(exclude_none=True),
                        issues=issue_txt, schema=ROADMAP_SCHEMA)
        task = ctx.task("roadmap_revise", "generate_final", len(prompt) + len(ROADMAP_SYSTEM), 2600, criticality="high")
        rm, _ = ctx.call(stage="10-roadmap-revise", agent=self.name, task=task, system=ROADMAP_SYSTEM, prompt=prompt,
                         payload={**self._payload(ctx), "mode": "revise", "draft": ctx.roadmap.model_dump(),
                                  "issues": [i.model_dump() for i in issues]}, schema=Roadmap, max_output_tokens=6000)
        ctx.roadmap = normalize(rm, ctx, "revised")

    def run(self, ctx: RunContext) -> None:
        self.draft(ctx)
        if ctx.depth == "quick":
            ctx.decisions.append("Roadmap refinement skipped (quick mode): the economical draft is the final roadmap")
        else:
            ctx.progress("8-roadmap-refine", "refining with the strong model")
            self.refine(ctx)
