"""Pipeline orchestrator: wires retrieval, agents, routing, cache and evaluation into one run.

    case -> [retrieve Wade] -> Planner -> [retrieve canvas/strategy/roadmap packs + local condensation]
         -> Canvas analysis -> Strategist -> Roadmap draft -> (refine) -> Evaluator -> (one revision) -> result + trace

`analyze()` runs everything up to the strategy, `generate_roadmap()` continues from there, `run()` does both.
Conditional execution (optimisation #6) is decided here from the case complexity and the requested depth.
"""
from __future__ import annotations

import json
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

from .agents.analysis_agents import CanvasAnalysisAgent, PlannerAgent, StrategistAgent
from .agents.base import RunContext, estimate_case_complexity, resolve_depth
from .agents.evaluator import EvaluatorAgent
from .agents.framework_agent import FrameworkAgent
from .agents.prompts import AGENT_CATALOG, PROMPT_VERSION
from .agents.roadmap_agent import RoadmapGeneratorAgent
from .cache.store import ResultCache
from .config import CACHE_DIR, CORPUS_DIR, RUNS_DIR, STORE_DIR, Settings, get_models
from .llm_clients.gateway import LLMGateway
from .retrieval.retriever import Retriever
from .vector_store.store import ensure_index

MAX_CASE_CHARS = 60_000


class RoadmapPipeline:
    def __init__(self, settings: Settings | None = None, corpus_dir: Path = CORPUS_DIR, store_dir: Path = STORE_DIR,
                 cache_path: Path | None = None, runs_dir: Path = RUNS_DIR):
        self.settings = settings or Settings()
        self.runs_dir = Path(runs_dir)
        self.cache = ResultCache(cache_path or CACHE_DIR / "llm_cache.sqlite", enabled=True)
        self.index, self.index_info = ensure_index(corpus_dir, store_dir, self.settings)
        self.retriever = Retriever(self.index, self.cache)
        self.gateway = LLMGateway(self.settings, self.cache)
        self.framework = FrameworkAgent()
        self.planner, self.canvas_agent, self.strategist = PlannerAgent(), CanvasAnalysisAgent(), StrategistAgent()
        self.roadmap_agent, self.evaluator = RoadmapGeneratorAgent(), EvaluatorAgent()
        self._sessions: "OrderedDict[str, RunContext]" = OrderedDict()

    # ------------------------------------------------------------------ info endpoints
    def info(self) -> dict:
        return {"prompt_version": PROMPT_VERSION,
                "agents": [dict(zip(("name", "role", "inputs", "output", "default_model", "runs"), a)) for a in AGENT_CATALOG],
                "models": self.gateway.status(), "index": asdict(self.index_info), "cache": self.cache.snapshot(),
                "defaults": asdict(self.settings)}

    # ------------------------------------------------------------------ run control
    def _make_ctx(self, case: str, options: dict | None, progress: Callable | None) -> RunContext:
        case = (case or "").strip()
        if len(case.split()) < 12:
            raise ValueError("The business case is too short: please describe the company, its context and its objectives (>= 12 words).")
        if len(case) > MAX_CASE_CHARS:
            raise ValueError(f"The business case is too long ({len(case)} characters, max {MAX_CASE_CHARS}).")
        opts = {k: v for k, v in (options or {}).items() if v is not None}
        s = replace(self.settings, **{k: v for k, v in opts.items() if k in Settings.__dataclass_fields__})
        self.gateway.settings = s
        self.gateway.reset_run()
        complexity = estimate_case_complexity(case)
        depth = resolve_depth(s.depth, complexity)
        ctx = RunContext(settings=s, gateway=self.gateway, retriever=self.retriever, case=case, depth=depth, complexity=complexity,
                         progress=progress or (lambda stage, msg: None))
        ctx.decisions.append(f"Case complexity {complexity:.2f} -> depth '{depth}' (requested '{s.depth}')")
        return ctx

    def analyze(self, case: str, options: dict | None = None, progress: Callable | None = None) -> dict:
        ctx = self._make_ctx(case, options, progress)
        run_id = uuid.uuid4().hex[:10]
        t0 = time.perf_counter()
        ctx.progress("1-retrieval", "retrieving Why/What/How passages (Wade, 2015)")
        self.framework.run(ctx)
        ctx.progress("3-planner", "planner agent: structuring the case")
        self.planner.run(ctx)
        ctx.progress("4-retrieval", "retrieving canvas / strategy / roadmap guidance")
        self.framework.retrieve_for_analysis(ctx)
        ctx.progress("5-canvas", "canvas analysis agent")
        self.canvas_agent.run(ctx)
        ctx.progress("6-strategist", "strategist agent")
        self.strategist.run(ctx)
        ctx._t_analysis = time.perf_counter() - t0  # type: ignore[attr-defined]
        self._remember(run_id, ctx)
        return self._result(run_id, ctx, partial=True)

    def generate_roadmap(self, run_id: str) -> dict:
        ctx = self._sessions.get(run_id)
        if ctx is None:
            raise KeyError(f"unknown or expired run_id '{run_id}' - call /analyze again")
        self.gateway.settings = ctx.settings
        self._finish(ctx)
        self._remember(run_id, ctx)
        res = self._result(run_id, ctx, partial=False)
        self._save(res)
        return res

    def run(self, case: str, options: dict | None = None, progress: Callable | None = None) -> dict:
        partial = self.analyze(case, options, progress)
        return self.generate_roadmap(partial["run_id"])

    def _finish(self, ctx: RunContext) -> None:
        ctx.progress("7-roadmap", "roadmap generator agent")
        self.roadmap_agent.run(ctx)
        ctx.progress("9-evaluator", "evaluator agent")
        ev = self.evaluator.run(ctx)
        if ev.revision_needed and ctx.depth != "quick":
            blocking = [i for i in ev.issues if i.severity in ("high", "medium")]
            ctx.progress("10-roadmap-revise", f"revision requested (score {ev.overall}, {len(blocking)} blocking issues)")
            ctx.decisions.append(f"Revision triggered: score {ev.overall} < {ctx.settings.eval_threshold} or high-severity issue")
            before = ev.overall
            self.roadmap_agent.revise(ctx, blocking[:8])
            ev2 = self.evaluator.recheck(ctx)
            ctx.decisions.append(f"After revision: score {before} -> {ev2.overall}")
        elif ev.revision_needed:
            ctx.decisions.append("Revision skipped (quick mode): quality gaps are reported, not fixed")
        else:
            ctx.decisions.append(f"No revision needed: score {ev.overall} >= {ctx.settings.eval_threshold}")

    def _remember(self, run_id: str, ctx: RunContext) -> None:
        self._sessions[run_id] = ctx
        while len(self._sessions) > 20:
            self._sessions.popitem(last=False)

    # ------------------------------------------------------------------ result assembly
    def _summary(self, ctx: RunContext) -> dict:
        models = get_models()
        recs = ctx.gateway.trace
        paid = [r for r in recs if not r.cache_hit]
        by_model: dict[str, dict] = {}
        for r in recs:
            m = by_model.setdefault(r.model, {"calls": 0, "cache_hits": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "energy_wh": 0.0})
            m["calls"] += 0 if r.cache_hit else 1
            m["cache_hits"] += int(r.cache_hit)
            m["tokens_in"] += r.tokens_in
            m["tokens_out"] += r.tokens_out
            m["cost_usd"] += r.cost_usd
            m["energy_wh"] += r.energy_wh
        strong = models["gemini-pro"]
        base_cost = sum((r.tokens_in * strong.usd_per_m_in + r.tokens_out * strong.usd_per_m_out) / 1e6 for r in paid)
        base_energy = sum((r.tokens_in + r.tokens_out) / 1000 * strong.wh_per_1k_tokens for r in paid)
        cost = sum(r.cost_usd for r in recs)
        energy = sum(r.energy_wh for r in recs)
        return {"llm_calls": len(paid), "cache_hits": sum(r.cache_hit for r in recs), "stages_logged": len(recs),
                "tokens_in": sum(r.tokens_in for r in recs), "tokens_out": sum(r.tokens_out for r in recs),
                "cost_usd": round(cost, 5), "energy_wh": round(energy, 3), "latency_s": round(sum(r.latency_s for r in recs), 2),
                "all_strong_cost_usd": round(base_cost, 5), "all_strong_energy_wh": round(base_energy, 3),
                "cost_saving_pct": round(100 * (1 - cost / base_cost), 1) if base_cost > 0 else 0.0,
                "energy_saving_pct": round(100 * (1 - energy / base_energy), 1) if base_energy > 0 else 0.0,
                "by_model": by_model, "simulated": any(r.simulated for r in recs),
                "context_tokens_raw": sum(p.raw_tokens for p in ctx.packs.values()),
                "context_tokens_injected": sum(p.injected_tokens for p in ctx.packs.values())}

    def _result(self, run_id: str, ctx: RunContext, partial: bool) -> dict:
        dump = lambda m: m.model_dump() if m is not None else None  # noqa: E731
        s = ctx.settings
        return {
            "run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "partial": partial,
            "case_excerpt": " ".join(ctx.case.split()[:60]), "complexity": ctx.complexity, "depth": ctx.depth,
            "settings": {"routing_profile": s.routing_profile, "depth": s.depth, "use_cache": s.use_cache, "force_model": s.force_model,
                         "embedder": s.embedder, "llm_mode": s.llm_mode, "horizon_quarters": s.horizon_quarters},
            "models": self.gateway.status(),
            "plan": dump(ctx.plan), "canvas": dump(ctx.canvas), "strategy": dump(ctx.strategy), "draft": dump(ctx.draft),
            "roadmap": dump(ctx.roadmap), "evaluation": dump(ctx.evaluation),
            "retrieval": {name: {"chunk_ids": p.chunk_ids(), "raw_tokens": p.raw_tokens, "injected_tokens": p.injected_tokens,
                                 "condensed": p.condensed, "notes": p.notes, "hits": [h.to_dict() for h in p.hits]}
                          for name, p in ctx.packs.items()},
            "trace": [r.to_dict() for r in ctx.gateway.trace], "decisions": ctx.decisions, "summary": self._summary(ctx),
            "index": asdict(self.index_info), "cache": self.cache.snapshot(),
        }

    def _save(self, result: dict) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        (self.runs_dir / f"{result['run_id']}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    def list_runs(self) -> list[dict]:
        out = []
        for p in sorted(self.runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append({"run_id": d["run_id"], "created": d["created"], "case_excerpt": d["case_excerpt"][:80], "depth": d["depth"],
                            "score": (d.get("evaluation") or {}).get("overall"), "cost_usd": d["summary"]["cost_usd"],
                            "profile": d["settings"]["routing_profile"]})
            except Exception:  # noqa: BLE001
                continue
        return out

    def load_run(self, run_id: str) -> dict:
        p = self.runs_dir / f"{run_id}.json"
        if not p.exists() or not run_id.isalnum():
            raise KeyError(run_id)
        return json.loads(p.read_text(encoding="utf-8"))
