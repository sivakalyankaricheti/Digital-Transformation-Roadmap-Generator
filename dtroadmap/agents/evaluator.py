"""Evaluator Agent (FR7) = deterministic checks (free, always run) + optional LLM critique (cheap model).

Deterministic checks give a reproducible score on six dimensions and - importantly for trustworthiness - verify that
cited passages really exist AND share vocabulary with the initiative they are supposed to support (a lightweight
groundedness test). The LLM critique then looks for what rules cannot see (inconsistencies, omissions, weak points,
under-treated risks). If the final score is below the threshold (or a high-severity issue remains), the pipeline asks
the Roadmap Generator for ONE revision.
"""
from __future__ import annotations

import re

from ..retrieval.retriever import Retriever
from ..schemas import CANVAS_FIELDS, CanvasAnalysis, Evaluation, Issue, LLMCritique, PlannerOutput, Roadmap
from ..utils.helpers import extract_budget_cap
from ..utils.helpers import words
from .base import Agent, RunContext, roadmap_compact
from .prompts import EVALUATOR_SYSTEM, EVALUATOR_USER, render
from .roadmap_agent import max_parallel

WEIGHTS = {"completeness": 0.25, "framework_coverage": 0.20, "feasibility": 0.20, "measurability": 0.15, "prioritisation": 0.10,
           "grounding": 0.10}
_STOP = set("the and for with that this from into their our will are can has have been which more than also each such".split())
PRIVACY_CUES = ("gdpr", "privacy", "data protection", "consent", "security")


def _content_words(text: str) -> set[str]:
    return {w for w in words(text) if len(w) > 3 and w not in _STOP}


def deterministic_checks(rm: Roadmap, canvas: CanvasAnalysis, plan: PlannerOutput, retriever: Retriever, case: str
                         ) -> tuple[dict[str, float], list[Issue], list[str], float]:
    issues: list[Issue] = []
    strengths: list[str] = []
    inits = rm.initiatives

    # --- completeness: required content per initiative
    required = {"owner": lambda i: bool(i.owner.strip()), "KPI": lambda i: len(i.kpis) >= 1, "milestone": lambda i: len(i.milestones) >= 1,
                "budget": lambda i: i.budget > 0 or bool(i.budget_note), "risk": lambda i: len(i.risks) >= 1,
                "framework link": lambda i: len(i.framework_links) >= 1, "rationale": lambda i: len(i.rationale) > 15}
    filled = 0
    for i in inits:
        for label, fn in required.items():
            if fn(i):
                filled += 1
            else:
                issues.append(Issue(severity="medium" if label in {"KPI", "owner"} else "low", category="omission",
                                    message=f"missing {label}", initiative_id=i.id))
    completeness = 100 * filled / (len(required) * len(inits))

    # --- framework coverage: high-relevance canvas fields must be addressed; Why/What/How must be traceable
    high = [f.field for f in canvas.fields if f.relevance == "high"]
    covered_fields = {i.action_field for i in inits}
    missed = [f for f in high if f not in covered_fields]
    cov_fields = 100 * (1 - len(missed) / len(high)) if high else 100.0
    for f in missed:
        issues.append(Issue(severity="high", category="omission", message=f"high-relevance action field '{f}' has no initiative"))
    linked = sum(any(l.lower().startswith(("wade", "imd")) for l in i.framework_links) for i in inits) / len(inits)
    framework_coverage = 0.7 * cov_fields + 0.3 * 100 * linked
    if linked < 0.5:
        issues.append(Issue(severity="low", category="weak_point", message="fewer than half of the initiatives are linked to a Why/What/How category"))

    # --- feasibility: horizon, parallel load, dependencies, budget sanity
    problems = 0
    for i in inits:
        if i.end_quarter > rm.horizon_quarters:
            problems += 1
            issues.append(Issue(severity="medium", category="inconsistency", message="ends after the roadmap horizon", initiative_id=i.id))
        for d in i.dependencies:
            dep = next((x for x in inits if x.id == d), None)
            if dep and dep.start_quarter > i.start_quarter:
                problems += 1
                issues.append(Issue(severity="medium", category="inconsistency",
                                    message=f"starts (Q{i.start_quarter}) before its dependency {d} (Q{dep.start_quarter})", initiative_id=i.id))
    limit = max_parallel(plan.size)
    peak = max(sum(1 for i in inits if i.start_quarter <= q <= i.end_quarter) for q in range(1, rm.horizon_quarters + 1))
    if peak > limit:
        problems += 2
        issues.append(Issue(severity="high", category="weak_point",
                            message=f"{peak} initiatives run in parallel; a '{plan.size or 'small'}' organisation can sustain about {limit}"))
    if all(i.budget == 0 for i in inits):
        problems += 2
        issues.append(Issue(severity="medium", category="omission", message="no budget estimate on any initiative"))
    budget_cap = extract_budget_cap(case)
    total_budget = sum(i.budget for i in inits)
    if budget_cap is not None and total_budget > budget_cap:
        problems += 2
        issues.append(Issue(severity="high", category="inconsistency",
                            message=f"Total estimated budget {total_budget:,} exceeds the explicit case cap of {rm.currency} {budget_cap:,}"))
    feasibility = max(0.0, 100 - 20 * problems)

    # --- measurability: numeric targets
    kpis = [k for i in inits for k in i.kpis]
    measurability = 100 * sum(bool(re.search(r"\d", k.target)) for k in kpis) / len(kpis) if kpis else 0.0
    for i in inits:
        if i.kpis and not any(re.search(r"\d", k.target) for k in i.kpis):
            issues.append(Issue(severity="medium", category="weak_point", message="KPI targets are not numeric", initiative_id=i.id))

    # --- prioritisation: quick wins, spread of priorities
    quick = [i for i in inits if i.quick_win]
    prioritisation = 100.0
    if not quick:
        prioritisation -= 50
        issues.append(Issue(severity="medium", category="omission", message="no quick win identified (Peter, step 5)"))
    elif all(i.start_quarter > 2 for i in quick):
        prioritisation -= 25
        issues.append(Issue(severity="low", category="weak_point", message="quick wins do not start in the first two quarters"))
    if all(i.priority == "high" for i in inits):
        prioritisation -= 25
        issues.append(Issue(severity="low", category="weak_point", message="every initiative is 'high' priority: no real prioritisation"))

    # --- grounding: cited passages exist and share vocabulary with the initiative text
    supported = 0
    for i in inits:
        text_words = _content_words(" ".join([i.title, i.objective, i.rationale, " ".join(i.framework_links)]))
        ok = False
        for cid in i.citations:
            ch = retriever.get_chunk(cid)
            if ch and len(text_words & _content_words(ch.text)) >= 3:
                ok = True
        supported += ok
        if not i.citations:
            issues.append(Issue(severity="medium", category="grounding", message="no passage cited: claim not grounded in the corpus", initiative_id=i.id))
        elif not ok:
            issues.append(Issue(severity="medium", category="grounding", message="cited passages share almost no vocabulary with the initiative", initiative_id=i.id))
    grounding = 100 * supported / len(inits)

    # --- privacy/protection pitfall (Elia et al.: Protection, Privacy) when customer data is involved
    data_case = any(c in case.lower() for c in ("customer data", "crm", "personal data", "loyalty", "online shop", "e-commerce", "customer database"))
    blob = " ".join(" ".join(i.risks) + " " + i.objective for i in inits).lower()
    if data_case and not any(c in blob for c in PRIVACY_CUES):
        issues.append(Issue(severity="high", category="risk", message="customer data is processed but no initiative addresses privacy / data protection (Elia et al.: Protection, Privacy)"))

    scores = {"completeness": completeness, "framework_coverage": framework_coverage, "feasibility": feasibility,
              "measurability": measurability, "prioritisation": prioritisation, "grounding": grounding}
    if completeness > 85:
        strengths.append("initiatives are complete (owner, KPI, milestone, budget, risk)")
    if not missed and high:
        strengths.append("all high-relevance canvas fields are covered")
    if grounding > 80:
        strengths.append("initiatives are grounded in cited corpus passages")
    return scores, issues, strengths, grounding


class EvaluatorAgent(Agent):
    name = "Evaluator Agent"
    role = "Check quality, consistency and completeness; flag inconsistencies, omissions, weak points and under-treated risks."
    inputs = "roadmap + canvas + plan"
    output = "Evaluation"

    def run(self, ctx: RunContext) -> Evaluation:
        scores, issues, strengths, grounding = deterministic_checks(ctx.roadmap, ctx.canvas, ctx.plan, ctx.retriever, ctx.case)
        overall = round(sum(WEIGHTS[k] * v for k, v in scores.items()), 1)
        verdict = ""
        if ctx.depth != "quick":
            auto = "; ".join(f"{k} {v:.0f}" for k, v in scores.items()) + f"; {len(issues)} automatic issues"
            prompt = render(EVALUATOR_USER, case_line=" ".join(ctx.case.split()[:60]), roadmap=roadmap_compact(ctx.roadmap), auto=auto)
            task = ctx.task("evaluator", "critique", len(prompt) + len(EVALUATOR_SYSTEM), 500, criticality="medium")
            try:
                crit, _ = ctx.call(stage="9-evaluator", agent=self.name, task=task, system=EVALUATOR_SYSTEM, prompt=prompt,
                                   payload={"roadmap": ctx.roadmap.model_dump(), "plan": ctx.plan.model_dump(), "canvas": ctx.canvas.model_dump(),
                                            "auto_issues": [i.model_dump() for i in issues]}, schema=LLMCritique, max_output_tokens=900)
                known = {(i.initiative_id, i.message) for i in issues}
                issues += [i for i in crit.issues[:6] if (i.initiative_id, i.message) not in known]
                strengths += crit.strengths[:3]
                verdict = crit.verdict
            except Exception as exc:  # noqa: BLE001
                ctx.decisions.append(f"LLM critique unavailable ({str(exc)[:80]}); automatic checks only")
        else:
            ctx.decisions.append("Evaluator LLM critique skipped (quick mode): automatic checks only")
        high = [i for i in issues if i.severity == "high"]
        ev = Evaluation(scores={k: round(v, 1) for k, v in scores.items()}, overall=overall, grounding_score=round(grounding, 1),
                        issues=issues, strengths=strengths, verdict=verdict or self._verdict(overall, high),
                        revision_needed=overall < ctx.settings.eval_threshold or bool(high))
        ctx.evaluation = ev
        return ev

    @staticmethod
    def _verdict(overall: float, high: list[Issue]) -> str:
        if overall >= 85 and not high:
            return "Credible, complete and well grounded roadmap."
        if overall >= 70:
            return "Usable roadmap with some weak points to address."
        return "Roadmap needs substantial rework before use."

    def recheck(self, ctx: RunContext) -> Evaluation:
        """Cheap deterministic re-evaluation after a revision (no LLM call)."""
        scores, issues, strengths, grounding = deterministic_checks(ctx.roadmap, ctx.canvas, ctx.plan, ctx.retriever, ctx.case)
        overall = round(sum(WEIGHTS[k] * v for k, v in scores.items()), 1)
        high = [i for i in issues if i.severity == "high"]
        ev = Evaluation(scores={k: round(v, 1) for k, v in scores.items()}, overall=overall, grounding_score=round(grounding, 1),
                        issues=issues, strengths=strengths, verdict=self._verdict(overall, high),
                        revision_needed=overall < ctx.settings.eval_threshold or bool(high))
        ctx.evaluation = ev
        return ev
