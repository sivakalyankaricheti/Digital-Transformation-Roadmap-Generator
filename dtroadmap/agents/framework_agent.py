"""Retrieval / Framework Agent (FR3, FR5).

Role      : search the corpus for the passages that matter, classify them by framework, and prepare a small context
            pack for each downstream agent.
Inputs    : the case (pass A) or the structured plan (pass B).
Output    : `ContextPack`s (retrieved passages + optional condensed notes with citations).
Models    : retrieval itself is NOT an LLM call. Long packs (strategy, roadmap) are compressed by the LOCAL model
            (repetitive, low-criticality task) so the expensive model receives a few dense bullets instead of raw text.
"""
from __future__ import annotations

from pydantic import BaseModel

from ..retrieval.retriever import Hit, build_context
from ..schemas import CANVAS_FIELDS, PlannerOutput
from ..utils.helpers import truncate_words
from .base import Agent, ContextPack, RunContext, tokens
from .prompts import CONDENSE_SYSTEM, CONDENSE_USER, render


class _Bullet(BaseModel):
    text: str
    cite: str = ""


class _Condensed(BaseModel):
    bullets: list[_Bullet]


FIELD_TAG = {
    "Customer Centricity": "customer_centricity", "New Technologies": "new_technologies", "Cloud and Data": "cloud_data",
    "Digital Business Development": "digital_business_development", "Process Engineering": "process_engineering",
    "Digital Leadership & Culture": "leadership_culture", "Digital Marketing": "digital_marketing",
}


def _hit_words(hits: list[Hit], per_hit_words: int | None) -> list[Hit]:
    if not per_hit_words:
        return hits
    out = []
    for h in hits:  # shallow copy with truncated text so the *index* is never mutated
        c = type(h.chunk)(**{**h.chunk.to_dict(), "text": truncate_words(h.chunk.text, per_hit_words)})
        out.append(Hit(c, h.score, h.dense_rank, h.lexical_rank))
    return out


class FrameworkAgent(Agent):
    name = "Retrieval / Framework Agent"
    role = "Retrieve and classify framework passages; prepare compact, framework-specific context for the other agents."
    inputs = "case text (pass A) / structured plan (pass B)"
    output = "context packs with citations"

    # ---- pass A: before planning (Why / What / How passages of Wade 2015) ---------------------------------
    def retrieve_for_planner(self, ctx: RunContext) -> ContextPack:
        s = ctx.settings
        hint = " ".join(ctx.case.split()[:40])
        queries = [("why", f"why transform drivers customer expectations competition disruption {hint}"),
                   ("what", "what to transform digitization piano business model processes offerings engagement"),
                   ("how", "how to transform digital business agility execution")]
        hits: list[Hit] = []
        for _label, q in queries:
            hits += ctx.retriever.search(q, k=2, frameworks=["imd_wade"], tags=["why", "what", "how"])
        hits = [h for i, h in enumerate(hits) if h.chunk.chunk_id not in {x.chunk.chunk_id for x in hits[:i]}]
        capped = _hit_words(hits, 110)
        text, kept = build_context(capped, s.pack_token_budget)
        pack = ContextPack("planner", text, kept, raw_tokens=sum(tokens(h.chunk.text) for h in hits), injected_tokens=tokens(text))
        ctx.packs["planner"] = pack
        return pack

    # ---- pass B: after planning (targeted by the plan) ----------------------------------------------------
    def retrieve_for_analysis(self, ctx: RunContext) -> None:
        s, plan = ctx.settings, ctx.plan
        assert plan is not None
        keywords = " ".join([plan.sector] + plan.objectives[:2])

        # Canvas pack: one guiding-question card per action field (Peter, 2018)
        hits: list[Hit] = []
        for f in CANVAS_FIELDS:
            hits += ctx.retriever.search(f"{f} {keywords}", k=1, frameworks=["canvas_peter"], tags=[FIELD_TAG[f]])
        hits = [h for i, h in enumerate(hits) if h.chunk.chunk_id not in {x.chunk.chunk_id for x in hits[:i]}]
        text, kept = build_context(_hit_words(hits, 85), s.pack_token_budget + 300)
        ctx.packs["canvas"] = ContextPack("canvas", text, kept, sum(tokens(h.chunk.text) for h in hits), tokens(text))

        # Strategy pack: Elia et al. (2024) purpose / pillars / value / pitfalls
        shits: list[Hit] = []
        for q, tg in [("strategic purpose of the digital transformation initiative", ["purpose"]),
                      ("operational pillars process people platform partners project", ["operational_pillars"]),
                      ("value created product performance planet", ["value"]),
                      ("pitfalls protection privacy risks of digital transformation", ["pitfalls"])]:
            shits += ctx.retriever.search(q, k=2, frameworks=["elia_canvas"], tags=tg)
        shits = [h for i, h in enumerate(shits) if h.chunk.chunk_id not in {x.chunk.chunk_id for x in shits[:i]}]
        ctx.packs["strategy"] = self._pack("strategy", shits, ctx, focus="strategic purpose, 4P operational pillars, value, pitfalls",
                                           condense=ctx.depth != "quick")

        # Roadmap pack: implementation guidance (Peter steps 4-5) + initiative comparison (Elia)
        rhits: list[Hit] = []
        rhits += ctx.retriever.search("roadmap implementation quick wins project scope external partners", k=2,
                                      frameworks=["canvas_peter"], tags=["roadmap"])
        rhits += ctx.retriever.search("represent and compare initiatives budget timing risk constraints", k=2,
                                      frameworks=["elia_canvas"], tags=["roadmap", "value"])
        rhits = [h for i, h in enumerate(rhits) if h.chunk.chunk_id not in {x.chunk.chunk_id for x in rhits[:i]}]
        ctx.packs["roadmap"] = self._pack("roadmap", rhits, ctx, focus="building a feasible roadmap: scope, quick wins, budget, timing, risks",
                                          condense=ctx.depth != "quick")

    # ------------------------------------------------------------------------------------------------------
    def _pack(self, name: str, hits: list[Hit], ctx: RunContext, focus: str, condense: bool) -> ContextPack:
        s = ctx.settings
        capped = _hit_words(hits, 120)
        text, kept = build_context(capped, s.pack_token_budget + 500)
        raw = sum(tokens(h.chunk.text) for h in hits)
        if not condense or not kept:
            return ContextPack(name, text, kept, raw, tokens(text))
        # Compress with the LOCAL model: repetitive, low-criticality work (routing picks it by criteria, not by hard-coding)
        prompt = render(CONDENSE_USER, focus=focus, case_line=" ".join(ctx.case.split()[:35]), context=text)
        task = ctx.task(f"condense_{name}", "condense", len(prompt) + len(CONDENSE_SYSTEM), 350, criticality="low", complexity=0.3)
        try:
            parsed, _rec = ctx.call(stage=f"2-condense-{name}", agent=self.name, task=task, system=CONDENSE_SYSTEM, prompt=prompt,
                                    payload={"chunks": [{"id": h.chunk.chunk_id, "text": h.chunk.text, "citation": h.chunk.citation} for h in kept],
                                             "focus": focus}, schema=_Condensed, max_output_tokens=500)
        except Exception as exc:  # noqa: BLE001 - never block the pipeline on an optimisation step
            ctx.decisions.append(f"condense_{name}: failed ({str(exc)[:80]}); raw passages used")
            return ContextPack(name, text, kept, raw, tokens(text))
        bullets = [b.model_dump() for b in parsed.bullets][:6]
        valid = {h.chunk.chunk_id for h in kept}
        bullets = [b for b in bullets if not b["cite"] or b["cite"] in valid] or bullets
        cond_text = "\n".join(f"- {b['text']} [{b['cite']}]" for b in bullets)
        return ContextPack(name, cond_text, kept, raw, tokens(cond_text), condensed=True, notes=bullets)

    def run(self, ctx: RunContext) -> None:
        self.retrieve_for_planner(ctx)
