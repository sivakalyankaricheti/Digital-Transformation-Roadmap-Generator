"""Planner, Canvas Analysis and Strategist agents (FR1, FR4, FR5).

All three follow the same pattern: render the mutualised prompt template -> ask the gateway (which routes, caches,
validates) -> post-process / sanity-check the typed output -> store it in the run context.
"""
from __future__ import annotations

import json

from ..schemas import (CANVAS_FIELDS, PIANO_CATEGORIES, CanvasAnalysis, FieldAssessment, Phase, Pillars, Pitfall, PlannerOutput,
                       Strategy)
from ..utils.helpers import truncate_words
from .base import Agent, RunContext, canvas_compact, plan_compact
from .prompts import (CANVAS_SYSTEM, CANVAS_USER, PLANNER_SYSTEM, PLANNER_USER, STRATEGIST_SYSTEM, STRATEGIST_USER, render)


def _chunk_payload(pack) -> list[dict]:
    return [{"id": h.chunk.chunk_id, "text": h.chunk.text, "citation": h.chunk.citation, "tags": h.chunk.tags} for h in pack.hits]


class PlannerAgent(Agent):
    name = "Planner Agent"
    role = "Understand the business case, extract stakes / objectives / constraints and structure it as Why - What - How (FR1)."
    inputs = "business case + Wade (2015) passages"
    output = "PlannerOutput"

    def run(self, ctx: RunContext) -> None:
        pack = ctx.packs["planner"]
        prompt = render(PLANNER_USER, case=truncate_words(ctx.case, 1500), context=pack.text, piano=json.dumps(PIANO_CATEGORIES))
        task = ctx.task("planner", "extract", len(prompt) + len(PLANNER_SYSTEM), 700, criticality="medium")
        plan, _ = ctx.call(stage="3-planner", agent=self.name, task=task, system=PLANNER_SYSTEM, prompt=prompt,
                           payload={"case": ctx.case, "chunks": _chunk_payload(pack)}, schema=PlannerOutput, max_output_tokens=1500)
        valid = set(PIANO_CATEGORIES)
        plan.what_priorities = [p for p in plan.what_priorities if p.category in valid] or plan.what_priorities
        ctx.plan = plan


class CanvasAnalysisAgent(Agent):
    name = "Canvas Analysis Agent"
    role = "Assess the company on the 7 action fields of the Digital Transformation Canvas (maturity, relevance, gaps)."
    inputs = "plan + canvas guiding questions (Peter, 2018)"
    output = "CanvasAnalysis"

    def run(self, ctx: RunContext) -> None:
        pack = ctx.packs["canvas"]
        prompt = render(CANVAS_USER, case=truncate_words(ctx.case, 700), plan=plan_compact(ctx.plan), context=pack.text)
        task = ctx.task("canvas", "analyze", len(prompt) + len(CANVAS_SYSTEM), 1400, criticality="medium")
        canvas, _ = ctx.call(stage="5-canvas", agent=self.name, task=task, system=CANVAS_SYSTEM, prompt=prompt,
                             payload={"case": ctx.case, "plan": ctx.plan.model_dump(), "chunks": _chunk_payload(pack)},
                             schema=CanvasAnalysis, max_output_tokens=3000)
        valid_ids = set(pack.chunk_ids())
        by_name = {f.field: f for f in canvas.fields if f.field in CANVAS_FIELDS}
        for f in by_name.values():
            f.citations = [c for c in f.citations if c in valid_ids]
        for name in CANVAS_FIELDS:  # guarantee full coverage of the 7 fields
            by_name.setdefault(name, FieldAssessment(field=name, maturity=1, relevance="low", evidence="not assessed by the model"))
        canvas.fields = [by_name[n] for n in CANVAS_FIELDS]
        ctx.canvas = canvas


class StrategistAgent(Agent):
    name = "Strategist Agent"
    role = "Integrate purpose, operational pillars (4P), expected value and pitfalls; propose a phased strategic trajectory."
    inputs = "plan + canvas summary + Elia et al. (2024) notes"
    output = "Strategy"

    def run(self, ctx: RunContext) -> None:
        if ctx.depth == "quick":
            ctx.strategy = self._minimal(ctx)
            ctx.decisions.append("Strategist skipped (quick mode): minimal strategy derived from plan + canvas without an LLM call")
            return
        pack = ctx.packs["strategy"]
        prompt = render(STRATEGIST_USER, plan=plan_compact(ctx.plan), canvas=canvas_compact(ctx.canvas), context=pack.text)
        task = ctx.task("strategist", "reason", len(prompt) + len(STRATEGIST_SYSTEM), 1100, criticality="medium")
        strategy, _ = ctx.call(stage="6-strategist", agent=self.name, task=task, system=STRATEGIST_SYSTEM, prompt=prompt,
                               payload={"case": ctx.case, "plan": ctx.plan.model_dump(), "canvas": ctx.canvas.model_dump(),
                                        "chunks": _chunk_payload(pack)}, schema=Strategy, max_output_tokens=2500)
        valid_ids = set(pack.chunk_ids())
        strategy.citations = [c for c in strategy.citations if c in valid_ids] or pack.chunk_ids()[:3]
        ctx.strategy = strategy

    @staticmethod
    def _minimal(ctx: RunContext) -> Strategy:
        weak = [f for f in ctx.canvas.fields if f.relevance != "low"]
        weak.sort(key=lambda f: f.maturity)
        return Strategy(
            purpose=ctx.plan.why_purpose or ctx.plan.summary,
            vision=ctx.plan.objectives[0],
            pillars=Pillars(process="Digitise the core processes first", people="Train and involve the team",
                            platform="Choose simple, integrated tools", partners="Use external partners for what is not core"),
            value=["Customer value", "Operational performance"],
            pitfalls=[Pitfall(risk="Customer-data protection and privacy", mitigation="Define data rules before collecting data", category="privacy"),
                      Pitfall(risk="Too many parallel projects for a small team", mitigation="Sequence initiatives", category="project")],
            phases=[Phase(name="Foundations", horizon="Q1-Q4", focus="quick wins and data/process basics"),
                    Phase(name="Scale", horizon="Q5-Q8", focus="new offerings and automation"),
                    Phase(name="Optimise", horizon="Q9-Q12", focus="measure and continuously improve")],
            quick_win_themes=[f.field for f in weak[:2]],
            citations=ctx.packs["strategy"].chunk_ids()[:2] if "strategy" in ctx.packs else [])
