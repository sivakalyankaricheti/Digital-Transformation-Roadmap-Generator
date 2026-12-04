"""Optimisation #5 - mutualised prompt templates.

One reusable template per agent (system + user). Templates are plain `string.Template` objects with `$placeholders`,
so they can be versioned, reviewed and unit-tested, and the *static* part (role, rules, JSON skeleton) stays identical
between calls. The only variable parts are the case-specific inputs and the (budget-limited) retrieved context.

Grounding contract used by every template: "use ONLY the CONTEXT for framework knowledge and cite chunk ids".
"""
from __future__ import annotations

from string import Template

PROMPT_VERSION = "1.0"

GROUNDING_RULES = (
    "Rules: (1) Framework knowledge must come ONLY from the CONTEXT passages; cite the passage ids you used "
    "(e.g. \"peter2018:005\") in the `citations` fields. (2) Facts about the company must come ONLY from the CASE; "
    "if something is not stated, write it as an assumption, never as a fact. (3) Return a single valid JSON object, "
    "no prose, no markdown."
)


def render(template: Template, **kwargs) -> str:
    return template.safe_substitute(**{k: ("" if v is None else v) for k, v in kwargs.items()})


# ------------------------------------------------------------------------------------------ Planner
PLANNER_SYSTEM = (
    "You are the PLANNER agent of a digital-transformation consulting system. You read a business case, extract its "
    "essential elements and structure the problem with the IMD/Cisco Why / What / How framework (Wade, 2015). "
    + GROUNDING_RULES
)
PLANNER_USER = Template("""CASE:
$case

CONTEXT (framework passages):
$context

TASK: Produce the analysis plan as JSON with exactly these keys:
{"company": str, "sector": str, "size": str, "summary": str (2 sentences), "currency": "EUR|GBP|USD",
 "objectives": [str], "stakes": [str], "constraints": [str], "opportunities": [str],
 "why_drivers": [{"driver": "customer pressure|competition|new technologies|market evolution|performance/agility", "strength": "high|medium|low", "evidence": str}],
 "why_purpose": str,
 "what_priorities": [{"category": one of $piano, "priority": "high|medium|low", "rationale": str}],
 "how_approach": str, "how_conditions": [str]}
Keep every string short (<= 25 words).""")

# ------------------------------------------------------------------------------------------ Condenser (local model)
CONDENSE_SYSTEM = (
    "You are a precise note-taker. You compress framework passages into short guidance bullets for a consultant. "
    "Never add information that is not in the passages. Return one JSON object."
)
CONDENSE_USER = Template("""FOCUS: $focus
CASE (one line): $case_line

PASSAGES:
$context

TASK: Return {"bullets": [{"text": str (<= 30 words, imperative guidance relevant to the focus), "cite": passage id}]} with 4 to 6 bullets.""")

# ------------------------------------------------------------------------------------------ Canvas analysis
CANVAS_SYSTEM = (
    "You are the CANVAS ANALYSIS agent. You assess a company against the 7 action fields of the Digital Transformation "
    "Canvas (Peter, 2018): Customer Centricity, New Technologies, Cloud and Data, Digital Business Development, Process "
    "Engineering, Digital Leadership & Culture, Digital Marketing. " + GROUNDING_RULES
)
CANVAS_USER = Template("""CASE (excerpt):
$case

PLAN:
$plan

CONTEXT (canvas guiding questions):
$context

TASK: For EACH of the 7 fields return {"fields": [{"field": str, "maturity": 1-5 (1 = absent, 5 = leading), "relevance": "high|medium|low" (for the company's objectives),
 "evidence": str (what in the case supports your score; say "not stated" if nothing), "gaps": [str], "opportunities": [str], "citations": [passage ids]}], "summary": str (2 sentences)}""")

# ------------------------------------------------------------------------------------------ Strategist
STRATEGIST_SYSTEM = (
    "You are the STRATEGIST agent. You integrate the strategic purpose, mobilise the operational pillars (Process, People, "
    "Platform, Partners), articulate expected value (Product, Performance, Planet) and anticipate pitfalls (Protection, "
    "Privacy, project risks) following the Elia et al. (2024) digital transformation canvas, then propose a strategic "
    "trajectory in phases. " + GROUNDING_RULES
)
STRATEGIST_USER = Template("""PLAN:
$plan

CANVAS ANALYSIS (field | maturity | relevance | main gaps):
$canvas

CONTEXT (strategy framework notes):
$context

TASK: Return {"purpose": str, "vision": str, "pillars": {"process": str, "people": str, "platform": str, "partners": str},
 "value": [str], "pitfalls": [{"risk": str, "mitigation": str, "category": "protection|privacy|project|people"}],
 "phases": [{"name": str, "horizon": "e.g. Q1-Q4", "focus": str}], "quick_win_themes": [str], "citations": [passage ids]}""")

# ------------------------------------------------------------------------------------------ Roadmap generator (two stages)
ROADMAP_SCHEMA = (
    '{"company": str, "vision": str, "horizon_quarters": int, "currency": str, "objectives": [str], "assumptions": [str], '
    '"initiatives": [{"id": "I1", "title": str, "action_field": one of the 7 canvas fields, "objective": str (measurable), '
    '"rationale": str, "framework_links": ["Canvas: <field>", "Wade: <piano category>", "Elia: <pillar or value>"], '
    '"priority": "high|medium|low", "quick_win": bool, "owner": str (a role), "start_quarter": int, "duration_quarters": int, '
    '"effort": "low|medium|high", "budget": int (order of magnitude, roadmap currency), "budget_note": str, '
    '"milestones": [{"name": str, "quarter": int}], "kpis": [{"name": str, "target": str (numeric)}], '
    '"risks": [str], "dependencies": [initiative ids], "citations": [passage ids]}]}'
)
ROADMAP_SYSTEM = (
    "You are the ROADMAP GENERATOR agent. You transform an analysis and a strategy into a realistic, structured digital "
    "roadmap in the format of Peter's digital roadmap (initiative, action field, objectives, owner, budget, milestones, "
    "duration, progress indicators). You do NOT copy any example roadmap: every initiative must follow from the analysis. "
    + GROUNDING_RULES
)
ROADMAP_DRAFT_USER = Template("""PLAN:
$plan

CANVAS ANALYSIS:
$canvas

STRATEGY:
$strategy

CONTEXT (roadmap & implementation guidance):
$context

TASK (DRAFT, economical pass): propose 5 to 8 initiatives covering the highest-relevance, lowest-maturity fields, with at least
one quick win in the first two quarters. Horizon: $horizon quarters. Return JSON: $schema""")

ROADMAP_REFINE_USER = Template("""PLAN (objectives and constraints):
$plan

STRATEGY (phases and pitfalls):
$strategy

DRAFT ROADMAP:
$draft

TASK (FINAL REFINEMENT, powerful pass): improve the draft. Make objectives measurable, give each initiative at least one numeric
KPI, an owner role, one milestone per phase, concrete risks (include data-protection/privacy where customer data is used),
valid dependencies, a realistic budget order of magnitude, and keep the portfolio feasible (no more than $max_parallel initiatives
in parallel, everything inside $horizon quarters). Keep what is good; fix what is weak. Return JSON: $schema""")

ROADMAP_REVISE_USER = Template("""PLAN:
$plan

ROADMAP TO REVISE:
$roadmap

EVALUATOR ISSUES TO FIX:
$issues

TASK: Fix ONLY the listed issues and return the complete corrected roadmap as JSON: $schema""")

# ------------------------------------------------------------------------------------------ Evaluator
EVALUATOR_SYSTEM = (
    "You are the EVALUATOR agent. You critically review a digital-transformation roadmap for inconsistencies, omissions, "
    "weak points and under-treated risks, against the case and the frameworks. Be specific and brief. "
    "Return a single valid JSON object."
)
EVALUATOR_USER = Template("""CASE (one paragraph): $case_line

ROADMAP (compact):
$roadmap

AUTOMATIC CHECK RESULTS (already verified, do not repeat): $auto

TASK: Return {"issues": [{"severity": "high|medium|low", "category": "inconsistency|omission|weak_point|risk", "message": str, "initiative_id": str|null}],
 "strengths": [str], "verdict": str (1 sentence)}. Maximum 6 issues.""")

AGENT_CATALOG = [
    # (name, role, inputs, output, default model tier, when it runs)
    ("Planner", "Understands the case and structures it as Why / What / How (IMD/Cisco).", "business case + Wade passages", "PlannerOutput", "fast", "always"),
    ("Retrieval / Framework", "Retrieves and classifies framework passages per agent; compresses long packs with the local model.", "plan + queries", "context packs", "local (+ non-LLM)", "always"),
    ("Canvas Analysis", "Scores the 7 action fields (maturity, relevance, gaps).", "plan + canvas cards", "CanvasAnalysis", "strong", "always"),
    ("Strategist", "Purpose, 4P pillars, value, pitfalls, phases (Elia et al.).", "plan + canvas + strategy notes", "Strategy", "strong", "standard / deep"),
    ("Roadmap Generator", "Draft with the fast model, refinement with the strong model.", "plan + canvas + strategy", "Roadmap", "fast then strong", "always (refine: standard / deep)"),
    ("Evaluator", "Automatic checks + LLM critique; triggers one revision if quality is below threshold.", "roadmap", "Evaluation", "fast", "always (LLM critique: standard / deep)"),
]
