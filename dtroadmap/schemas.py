"""Typed contracts exchanged between agents (and exposed by the REST API).

Every agent output is validated against one of these Pydantic models. This is what turns the final answer into a
"result that can be exploited in a business context" (structured, checkable) instead of free text.
LLM answers are parsed leniently (extra keys ignored, sensible defaults) and rejected / repaired when mandatory
content is missing.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Level = Literal["high", "medium", "low"]

CANVAS_FIELDS = [
    "Customer Centricity", "New Technologies", "Cloud and Data", "Digital Business Development",
    "Process Engineering", "Digital Leadership & Culture", "Digital Marketing",
]
# The 7 categories of the "digitization piano" (Wade, 2015) used to answer "What to transform?"
PIANO_CATEGORIES = ["Business model", "Structure", "People", "Processes", "IT capability", "Offerings", "Engagement model"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


# ----------------------------------------------------------------------- Planner
class Driver(_Model):
    driver: str
    strength: Level = "medium"
    evidence: str = ""


class PianoPriority(_Model):
    category: str
    priority: Level = "medium"
    rationale: str = ""


class PlannerOutput(_Model):
    company: str = "The company"
    sector: str = ""
    size: str = ""
    summary: str = ""
    objectives: list[str] = Field(default_factory=list)
    stakes: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)
    # WHY transform? (drivers + strategic purpose)
    why_drivers: list[Driver] = Field(default_factory=list)
    why_purpose: str = ""
    # WHAT to transform? (digitization piano categories, prioritised)
    what_priorities: list[PianoPriority] = Field(default_factory=list)
    # HOW to transform? (approach, agility capabilities, success conditions)
    how_approach: str = ""
    how_conditions: list[str] = Field(default_factory=list)
    currency: str = "EUR"

    @field_validator("objectives")
    @classmethod
    def _need_objective(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("planner must extract at least one objective")
        return v


# ----------------------------------------------------------------------- Canvas analysis
class FieldAssessment(_Model):
    field: str
    maturity: int = Field(default=2, ge=1, le=5)
    relevance: Level = "medium"
    evidence: str = ""
    gaps: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


class CanvasAnalysis(_Model):
    fields: list[FieldAssessment]
    summary: str = ""

    @field_validator("fields")
    @classmethod
    def _need_fields(cls, v: list[FieldAssessment]) -> list[FieldAssessment]:
        if len(v) < 5:
            raise ValueError("canvas analysis must cover (nearly) all 7 action fields")
        return v


# ----------------------------------------------------------------------- Strategy
class Pillars(_Model):
    process: str = ""
    people: str = ""
    platform: str = ""
    partners: str = ""


class Pitfall(_Model):
    risk: str
    mitigation: str = ""
    category: str = "project"  # protection | privacy | project | people ...


class Phase(_Model):
    name: str
    horizon: str = ""
    focus: str = ""


class Strategy(_Model):
    purpose: str
    vision: str = ""
    pillars: Pillars = Field(default_factory=Pillars)
    value: list[str] = Field(default_factory=list)
    pitfalls: list[Pitfall] = Field(default_factory=list)
    phases: list[Phase] = Field(default_factory=list)
    quick_win_themes: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------- Roadmap
class Milestone(_Model):
    name: str
    quarter: int = Field(default=1, ge=1, le=16)


class KPI(_Model):
    name: str
    target: str = ""


class Initiative(_Model):
    id: str
    title: str
    action_field: str
    objective: str
    rationale: str = ""
    framework_links: list[str] = Field(default_factory=list)  # e.g. "Canvas: Process Engineering", "Wade: Processes", "Elia: Process"
    priority: Level = "medium"
    quick_win: bool = False
    owner: str = ""
    start_quarter: int = Field(default=1, ge=1, le=16)
    duration_quarters: int = Field(default=2, ge=1, le=16)
    effort: Level = "medium"
    budget: int = Field(default=0, ge=0)  # order-of-magnitude estimate, in the roadmap currency
    budget_note: str = ""
    milestones: list[Milestone] = Field(default_factory=list)
    kpis: list[KPI] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)

    @property
    def end_quarter(self) -> int:
        return self.start_quarter + self.duration_quarters - 1


class Roadmap(_Model):
    company: str = ""
    vision: str = ""
    horizon_quarters: int = 12
    currency: str = "EUR"
    objectives: list[str] = Field(default_factory=list)
    initiatives: list[Initiative]
    assumptions: list[str] = Field(default_factory=list)
    stage: str = "final"  # draft | final | revised

    @field_validator("initiatives")
    @classmethod
    def _need_initiatives(cls, v: list[Initiative]) -> list[Initiative]:
        if not v:
            raise ValueError("roadmap must contain at least one initiative")
        return v

    @property
    def total_budget(self) -> int:
        return sum(i.budget for i in self.initiatives)


# ----------------------------------------------------------------------- Evaluation
class Issue(_Model):
    severity: Level = "medium"
    category: str = "consistency"  # inconsistency | omission | weak_point | risk | grounding
    message: str
    initiative_id: Optional[str] = None


class Evaluation(_Model):
    scores: dict[str, float] = Field(default_factory=dict)
    overall: float = 0.0
    grounding_score: float = 0.0
    issues: list[Issue] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    verdict: str = ""
    revision_needed: bool = False


class LLMCritique(_Model):
    """What the LLM part of the Evaluator returns (merged with the deterministic checks afterwards)."""
    issues: list[Issue] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    verdict: str = ""
