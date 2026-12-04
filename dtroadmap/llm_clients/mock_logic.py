"""Rule-based logic behind the OFFLINE SIMULATOR (MockClient).

Purpose: let the whole system (RAG, agents, routing, caching, evaluation, API, dashboard, tests) run end-to-end with no
API key, no network and no GPU - for development, CI, and a demo that never fails. Every response produced here is
flagged `simulated=True` and the UI shows a "SIMULATED" badge.

This is NOT a language model. It reads the case with keyword lexicons and fills a library of initiative templates, so it
demonstrates the *plumbing and the optimisation logic* (what is retrieved, which model is routed where, what is cached),
not the reasoning quality of Gemini / Llama. Final results for the report must be produced with live models
(set GEMINI_API_KEY and/or run Ollama; see README).

Quality gradient on purpose: the "draft" handler (economical-model stand-in) returns a leaner roadmap than the "refine"
handler (strong-model stand-in), so that the two-stage architecture and the Evaluator have something real to measure.
"""
from __future__ import annotations

import re
from typing import Any

from ..schemas import CANVAS_FIELDS, PIANO_CATEGORIES

# ------------------------------------------------------------------------------------------------ text helpers
_STOP = set("the and for with that this from into their our will are can has have been which more than also each such "
            "should would about over under between during while where when what how why".split())


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.replace("\n", " "))
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]


def _short(s: str, n: int = 25) -> str:
    w = s.split()
    return s if len(w) <= n else " ".join(w[:n]).rstrip(",;:") + "..."


def _cw(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z'-]{3,}", text.lower()) if w not in _STOP}


def _count(low: str, cues: list[str]) -> int:
    return sum(low.count(c) for c in cues)


def _first_sentence_with(sents: list[str], cues: list[str]) -> str:
    best, best_n = "", 0
    for s in sents:
        n = sum(c in s.lower() for c in cues)
        if n > best_n:
            best, best_n = s, n
    return best


# ------------------------------------------------------------------------------------------------ lexicons
DRIVERS = {
    "customer pressure": ["customer", "expect", "experience", "convenien", "loyal", "demand", "satisf"],
    "competition": ["competitor", "competition", "rival", "market share", "low-cost", "discount", "online retailer", "marketplace"],
    "new technologies": ["technolog", "digital", "software", "automat", "ai ", "artificial", "app", "cloud", "platform", "e-commerce"],
    "market evolution": ["market", "trend", "growth", "expan", "regulat", "sustainab", "demand", "region"],
    "performance/agility": ["cost", "efficien", "margin", "revenue", "profit", "productiv", "agil", "speed", "manual", "delay"],
}
PIANO_CUES = {
    "Business model": ["subscription", "business model", "revenue", "pricing", "recurring", "platform", "monetis"],
    "Structure": ["organis", "organiz", "structure", "roles", "sites", "locations", "shops", "branch", "department"],
    "People": ["employee", "staff", "skills", "culture", "training", "team", "hire", "resist"],
    "Processes": ["process", "workflow", "order", "repair", "manual", "paper", "automat", "logistic", "inventory", "delay"],
    "IT capability": ["software", "system", "erp", "crm", "data", "cloud", "legacy", "spreadsheet", "integration"],
    "Offerings": ["product", "service", "offer", "range", "subscription", "launch", "quality"],
    "Engagement model": ["customer", "community", "channel", "social", "online", "marketing", "loyal", "website"],
}
FIELD_CUES = {
    "Customer Centricity": ["customer", "client", "segment", "satisfaction", "experience", "service", "loyal", "repeat", "happy"],
    "New Technologies": ["technolog", "app", "iot", "ai ", "automation", "digital tool", "software", "innovation", "smart"],
    "Cloud and Data": ["data", "cloud", "crm", "database", "analytics", "erp", "spreadsheet", "integration", "system"],
    "Digital Business Development": ["business model", "subscription", "new offer", "revenue", "platform", "new service", "partner", "expand", "market"],
    "Process Engineering": ["process", "workflow", "order", "repair", "manual", "paper", "inventory", "logistic", "automat", "efficien"],
    "Digital Leadership & Culture": ["employee", "team", "culture", "skills", "training", "leadership", "change", "staff", "resist", "hire"],
    "Digital Marketing": ["marketing", "social media", "website", "online", "campaign", "e-mail", "email", "newsletter", "community", "video", "brand"],
}
NEG = ["manual", "paper", "no ", "lack", "legacy", "not yet", "limited", "basic", "spreadsheet", "fragment", "outdated", "slow", "struggl", "only"]
POS = ["already", "successful", "modern", "strong", "established", "implemented", "well", "leading", "efficient", "automated"]
FIELD_TAG = {"Customer Centricity": "customer_centricity", "New Technologies": "new_technologies", "Cloud and Data": "cloud_data",
             "Digital Business Development": "digital_business_development", "Process Engineering": "process_engineering",
             "Digital Leadership & Culture": "leadership_culture", "Digital Marketing": "digital_marketing"}
SIZE_FACTOR = {"micro": 0.6, "small": 1.0, "medium": 3.0, "large": 8.0}
PAR_LIMIT = {"micro": 3, "small": 4, "medium": 5, "large": 7}

FIELD_GAPS = {
    "Customer Centricity": ["No systematic view of customer segments, journeys and satisfaction", "Personalised offers not yet available"],
    "New Technologies": ["No documented technology roadmap", "New tools chosen ad hoc rather than against the value proposition"],
    "Cloud and Data": ["Customer and operational data scattered over several tools", "No explicit data-protection and IT-security routine"],
    "Digital Business Development": ["Business model depends on a single, traditional revenue stream", "Few recurring or digital services"],
    "Process Engineering": ["Core processes largely manual and not measured", "Handover between order, service and invoicing is slow"],
    "Digital Leadership & Culture": ["Digital skills unevenly distributed in the team", "No structured change-management routine"],
    "Digital Marketing": ["Digital channels used occasionally without a marketing plan", "Campaign results are not measured"],
}
FIELD_OPPS = {
    "Customer Centricity": ["Personalised services and loyalty mechanics", "Quick wins from listening to customers"],
    "New Technologies": ["Targeted automation of repetitive work", "Smart services around the core offer"],
    "Cloud and Data": ["One customer view to drive all campaigns", "Smart data for decisions"],
    "Digital Business Development": ["Recurring-revenue service offer", "Partnerships to reach new customers"],
    "Process Engineering": ["Remove manual hand-overs", "Process KPIs for faster response"],
    "Digital Leadership & Culture": ["Engaged team as transformation ambassadors", "Short, practical training formats"],
    "Digital Marketing": ["Content and community building", "CRM-driven campaigns with measurable conversion"],
}


# ------------------------------------------------------------------------------------------------ case reading
def read_case(case: str) -> dict[str, Any]:
    low = case.lower()
    sents = _sentences(case)
    m = re.search(r"^(?:#+\s*)?([A-Z][\w’'&-]*(?:\s+[A-Z][\w’'&-]*){0,4})\s+(?:is|are|operates|runs|has|was|wants|plans|sells|produces)\b", case.strip())
    company = m.group(1).strip() if m else "The company"
    if "bike" in low or "bicycle" in low:
        sector = "Retail (bicycles and cycling services)"
    elif any(k in low for k in ("manufactur", "factory", "plant", "production line")):
        sector = "Manufacturing"
    elif any(k in low for k in ("bank", "insurance")):
        sector = "Financial services"
    elif any(k in low for k in ("hospital", "clinic", "patients")):
        sector = "Healthcare"
    elif any(k in low for k in ("restaurant", "hotel", "tourism")):
        sector = "Hospitality"
    elif any(k in low for k in ("software", "saas")):
        sector = "Software"
    else:
        sector = "Services"
    emp = re.search(r"(\d[\d,]*)\s+(?:employees|staff|people|workers)", low)
    n_emp = int(emp.group(1).replace(",", "")) if emp else None
    if n_emp is not None:
        size = "micro" if n_emp < 10 else "small" if n_emp < 50 else "medium" if n_emp < 250 else "large"
    else:
        size = "small" if any(k in low for k in ("sme", "small", "family", "shops", "shop", "bikeshop")) else "medium" if "regional" in low else "small"
    cur = "GBP" if ("£" in case or any(k in low for k in ("london", "uk ", "united kingdom", "british"))) else \
          "USD" if ("$" in case or "usd" in low) else "EUR"
    cues_obj = ["want", "aim", "goal", "objective", "priorit", "vision", "grow", "expand", "increase", "improve", "reduce", "launch", "strive", "focus"]
    cues_con = ["budget", "limited", "small team", "only", "regulat", "gdpr", "legacy", "deadline", "must", "capacity", "lack", "shortage", "no "]
    cues_stk = ["risk", "depend", "pressure", "competitor", "shortage", "legacy", "loss", "decline", "threat", "struggl", "manual", "disrupt"]
    cues_opp = ["opportunit", "growth", "expand", "new ", "subscription", "launch", "demand", "potential"]

    def pick(cues: list[str], n: int) -> list[str]:
        scored = sorted(((sum(c in s.lower() for c in cues), -i, s) for i, s in enumerate(sents)), reverse=True)
        return [_short(s) for n_, _i, s in scored if n_ > 0][:n]

    objectives = pick(cues_obj, 4) or [_short(sents[0])] if sents else ["Improve competitiveness through digital transformation"]
    return {"low": low, "sents": sents, "company": company, "sector": sector, "size": size, "n_emp": n_emp, "currency": cur,
            "objectives": objectives or ["Improve competitiveness through digital transformation"],
            "stakes": pick(cues_stk, 4), "constraints": pick(cues_con, 4), "opportunities": pick(cues_opp, 3)}


# ------------------------------------------------------------------------------------------------ handlers
def planner(p: dict) -> dict:
    c = read_case(p["case"])
    low, sents = c["low"], c["sents"]
    drivers = []
    for name, cues in DRIVERS.items():
        n = _count(low, cues)
        if n:
            drivers.append({"driver": name, "strength": "high" if n >= 6 else "medium" if n >= 3 else "low",
                            "evidence": _short(_first_sentence_with(sents, cues), 22)})
    drivers = sorted(drivers, key=lambda d: {"high": 0, "medium": 1, "low": 2}[d["strength"]])[:4] or \
        [{"driver": "performance/agility", "strength": "medium", "evidence": "implicit in the stated objectives"}]
    piano = []
    for cat in PIANO_CATEGORIES:
        n = _count(low, PIANO_CUES[cat])
        if n:
            piano.append({"category": cat, "priority": "high" if n >= 5 else "medium" if n >= 2 else "low",
                          "rationale": _short(_first_sentence_with(sents, PIANO_CUES[cat]), 20)})
    piano = sorted(piano, key=lambda d: {"high": 0, "medium": 1, "low": 2}[d["priority"]])[:5] or \
        [{"category": "Processes", "priority": "medium", "rationale": "default focus when the case gives no signal"}]
    agility = any("agility" in ch["text"].lower() for ch in p.get("chunks", []))
    approach = ("Start with quick wins and data foundations, then scale new offers; build digital business agility "
                "(hyperawareness, informed decision-making, fast execution)." if agility else
                "Start with quick wins and data foundations, then scale new offers, with regular reviews.")
    top = drivers[0]["driver"]
    return {"company": c["company"], "sector": c["sector"], "size": c["size"], "currency": c["currency"],
            "summary": _short(" ".join(c["sents"][:2]), 45),
            "objectives": c["objectives"], "stakes": c["stakes"] or ["Falling behind competitors that digitise faster"],
            "constraints": c["constraints"] or ["Limited budget and team capacity (assumed)"],
            "opportunities": c["opportunities"] or ["Use digital channels to grow existing offers"],
            "why_drivers": drivers, "why_purpose": f"Respond to {top} and the stated objectives by transforming where it creates the most customer and business value.",
            "what_priorities": piano, "how_approach": approach,
            "how_conditions": ["Executive sponsorship and named owners", "Small number of parallel projects", "Measure every initiative with a KPI"]}


def condense(p: dict) -> dict:
    focus = _cw(p.get("focus", ""))
    bullets = []
    for ch in p.get("chunks", []):
        sents = _sentences(ch["text"])
        if not sents:
            continue
        best = max(sents, key=lambda s: (len(_cw(s) & focus), -len(s)))
        bullets.append({"text": _short(best, 30), "cite": ch["id"]})
    return {"bullets": bullets[:6]}


def _field_chunk(chunks: list[dict], field: str) -> str:
    tag = FIELD_TAG[field]
    for ch in chunks:
        if tag in ch.get("tags", []) and field.lower().split()[0] in ch["text"].lower():
            return ch["id"]
    cand = [ch for ch in chunks if field.lower() in ch["text"].lower()]
    return cand[0]["id"] if cand else ""


def canvas(p: dict) -> dict:
    c = read_case(p["case"])
    low, sents = c["low"], c["sents"]
    plan = p["plan"]
    obj_low = " ".join(plan.get("objectives", [])).lower()
    out = []
    for f in CANVAS_FIELDS:
        cues = FIELD_CUES[f]
        rel_sents = [s for s in sents if any(k in s.lower() for k in cues)]
        n_obj = _count(obj_low, cues)
        relevance = "high" if (n_obj >= 2 or len(rel_sents) >= 4) else "medium" if (n_obj >= 1 or len(rel_sents) >= 2) else "low"
        if not rel_sents:
            maturity, evidence = 1, "not stated in the case"
        else:
            ev = max(rel_sents, key=lambda s: sum(k in s.lower() for k in cues))
            neg, pos = _count(" ".join(rel_sents).lower(), NEG), _count(" ".join(rel_sents).lower(), POS)
            maturity = max(1, min(5, 2 + (1 if pos > neg + 1 else 0) - (1 if neg >= 2 else 0) + (1 if pos >= 3 and neg == 0 else 0)))
            evidence = _short(ev, 28)
        cid = _field_chunk(p.get("chunks", []), f)
        out.append({"field": f, "maturity": maturity, "relevance": relevance, "evidence": evidence,
                    "gaps": FIELD_GAPS[f] if maturity <= 3 else FIELD_GAPS[f][:1], "opportunities": FIELD_OPPS[f],
                    "citations": [cid] if cid else []})
    hi = [o["field"] for o in out if o["relevance"] == "high"]
    low_m = sorted(out, key=lambda o: o["maturity"])[:2]
    return {"fields": out, "summary": f"Highest-relevance fields: {', '.join(hi) or 'none clearly dominant'}. Lowest maturity: "
                                      f"{', '.join(o['field'] for o in low_m)}."}


def strategist(p: dict) -> dict:
    plan, cv, chunks = p["plan"], p["canvas"], p.get("chunks", [])
    low = p["case"].lower()
    fields = {f["field"]: f for f in cv["fields"]}
    ranked = sorted(cv["fields"], key=lambda f: ({"high": 0, "medium": 1, "low": 2}[f["relevance"]], f["maturity"]))
    quick = [f["field"] for f in ranked if f["field"] in ("Digital Marketing", "Customer Centricity", "Digital Leadership & Culture", "New Technologies")][:2]
    pit = []
    if any(k in low for k in ("customer", "crm", "online", "data", "loyal")):
        pit.append({"risk": "Processing customer data without clear rules (privacy, GDPR) once data is centralised", "mitigation": "Define legal basis, consent, retention and access rules before collecting data", "category": "privacy"})
        pit.append({"risk": "Weak protection of centralised customer data (security)", "mitigation": "Access control, backups and a basic security checklist for every new tool", "category": "protection"})
    pit.append({"risk": "More parallel projects than a small team can carry", "mitigation": "Cap parallel initiatives and sequence by dependency", "category": "project"})
    if fields["Digital Leadership & Culture"]["maturity"] <= 2:
        pit.append({"risk": "Team resistance or change fatigue", "mitigation": "Involve staff early; short practical training", "category": "people"})
    planet = any(k in low for k in ("sustainab", "green", "eco", "carbon"))
    cites = [ch["id"] for ch in chunks][:3]
    return {"purpose": plan["why_purpose"], "vision": plan["objectives"][0],
            "pillars": {"process": f"Digitise first the process with the lowest maturity ({fields['Process Engineering']['maturity']}/5) and measure it.",
                        "people": "Name owners, train the team, keep the transformation visible to staff.",
                        "platform": "One integrated, simple platform for customer data and campaigns instead of many tools.",
                        "partners": "Use external specialists for non-core build work; keep customer knowledge in-house."},
            "value": ["Product: new or extended digital service offer", "Performance: faster processes and measurable customer KPIs"]
                     + (["Planet: sustainability positioning supported by digital channels"] if planet else []),
            "pitfalls": pit, "quick_win_themes": quick or [ranked[0]["field"]],
            "phases": [{"name": "Foundations", "horizon": "Q1-Q4", "focus": "quick wins, customer data, process basics"},
                       {"name": "Scale", "horizon": "Q5-Q8", "focus": "new offer, automation, campaigns on clean data"},
                       {"name": "Optimise", "horizon": "Q9-Q12", "focus": "measure, adjust, extend what works"}],
            "citations": cites}


# ------------------------------------------------------------------------------------------------ initiative library
T = lambda **k: k  # noqa: E731
TEMPLATES: dict[str, list[dict]] = {
    "Customer Centricity": [
        T(title="Customer journey mapping and feedback loop", quick=True, effort="low", dur=2, budget=6000, owner="Customer experience lead",
          obj="Map the main customer segments and journeys and collect satisfaction feedback so that the Net Promoter Score reaches 40 within 4 quarters",
          why="Customer Centricity asks for target segments, satisfaction per segment and central customer needs through personas and customer journey mapping",
          kpis=[("Net Promoter Score", "40 or more after 4 quarters"), ("Feedback response rate", "25% of customers or more")],
          risks=["Low response rates bias the feedback"], ms=[("Personas and journeys documented", 1), ("First feedback cycle completed", 2)],
          links=["Canvas: Customer Centricity", "Wade: Engagement model"]),
        T(title="Personalised offers and loyalty programme", quick=False, effort="medium", dur=3, budget=15000, owner="Customer experience lead", dep="Cloud and Data",
          obj="Offer personalised services and a loyalty scheme that lift the repeat-purchase rate by 10% within 4 quarters of launch",
          why="Customer Centricity covers personalised offers, customer needs per segment and digital communication and sales channels",
          kpis=[("Repeat-purchase rate", "up 10% year on year"), ("Loyalty enrolment", "30% of active customers")],
          risks=["Personalisation needs a legal basis, consent and transparency under GDPR (privacy)"], ms=[("Offer design approved", 1), ("Programme launched", 3)],
          links=["Canvas: Customer Centricity", "Wade: Offerings", "Elia: Protection and Privacy"]),
    ],
    "New Technologies": [
        T(title="Technology watch and tool selection", quick=True, effort="low", dur=2, budget=5000, owner="IT / operations lead",
          obj="Select two digital tools that support the value proposition, based on a documented technology roadmap, within 2 quarters",
          why="New Technologies asks which software solutions and apps support value propositions and processes, and what the technology roadmap and IT security activities are",
          kpis=[("Tools shortlisted and scored", "2 within 2 quarters"), ("Pilot adoption by staff", "70% or more")],
          risks=["Tool sprawl and vendor lock-in"], ms=[("Technology roadmap agreed", 1), ("Tools selected", 2)],
          links=["Canvas: New Technologies", "Wade: IT capability"]),
        T(title="Pilot of an automation or smart-service technology", quick=False, effort="medium", dur=3, budget=20000, owner="IT / operations lead", dep="Cloud and Data",
          obj="Pilot one automation use case that saves 15% of manual hours in the pilot area within 3 quarters",
          why="New Technologies and IT security activities determine which new apps and software solutions can support processes",
          kpis=[("Manual hours saved in pilot area", "15% or more"), ("Security incidents", "0 in pilot")],
          risks=["New apps expand the IT-security exposure (protection)"], ms=[("Use case selected", 1), ("Pilot evaluated", 3)],
          links=["Canvas: New Technologies", "Wade: IT capability", "Elia: Platform"]),
    ],
    "Cloud and Data": [
        T(title="Central customer database (CRM) and data-protection rules", quick=False, effort="medium", dur=3, budget=12000, owner="Operations / IT lead",
          obj="Consolidate all customer data in one CRM with documented GDPR rules so that 100% of customer records are in one system by quarter 3",
          why="Cloud and Data requires linking existing platforms and data, smart data from existing data, and IT-security requirements that are measured regularly",
          kpis=[("Customer records in the central system", "100% by quarter 3"), ("Complete records (data quality)", "90% or more")],
          risks=["Personal-data protection (GDPR): consent, retention and access rules must exist before migration", "Poor data quality when migrating"],
          ms=[("Data inventory and GDPR rules approved", 1), ("Migration completed", 3)],
          links=["Canvas: Cloud and Data", "Wade: IT capability", "Elia: Protection and Privacy"]),
        T(title="Cloud migration of core systems", quick=False, effort="high", dur=4, budget=30000, owner="IT / operations lead", dep="Cloud and Data",
          obj="Move the two most critical systems to scalable cloud services within 4 quarters with no more than 4 hours of downtime",
          why="Cloud and Data asks whether IT systems, including web-based solutions, are accessible and scalable and what the future potential of cloud is",
          kpis=[("Systems migrated", "2 within 4 quarters"), ("Planned downtime", "4 hours or less")],
          risks=["Migration downtime disrupts operations"], ms=[("Migration plan approved", 1), ("First system live", 3)],
          links=["Canvas: Cloud and Data", "Wade: IT capability", "Elia: Platform"]),
    ],
    "Digital Business Development": [
        T(title="New digital service offer (subscription or bundle)", quick=False, effort="high", dur=4, budget=25000, owner="Business development lead", dep="Customer Centricity",
          obj="Design and launch one recurring-revenue service offer so that 10% of customers subscribe within 4 quarters after launch",
          why="Digital Business Development challenges existing products and services to provide new or extended services and business models through innovation",
          kpis=[("Subscribers among customers", "10% within 4 quarters"), ("Recurring revenue share", "5% of revenue after 4 quarters")],
          risks=["The offer is not attractive enough: validate with a pilot group first"], ms=[("Offer validated with pilot customers", 2), ("Offer launched", 4)],
          links=["Canvas: Digital Business Development", "Wade: Business model", "Wade: Offerings", "Elia: Product"]),
        T(title="Partnerships and channel expansion", quick=False, effort="medium", dur=3, budget=10000, owner="Business development lead",
          obj="Sign two partnerships that open new customer channels within 3 quarters",
          why="Digital Business Development looks at platforms, cooperation models and channels with the potential to multiply market potential",
          kpis=[("Partnerships signed", "2 within 3 quarters"), ("Leads from partners", "50 per quarter")],
          risks=["Dependence on a single partner"], ms=[("Partner shortlist", 1), ("First partnership live", 3)],
          links=["Canvas: Digital Business Development", "Wade: Business model", "Elia: Partners"]),
    ],
    "Process Engineering": [
        T(title="Process mapping and automation of core workflows", quick=True, effort="medium", dur=3, budget=18000, owner="Operations lead",
          obj="Map and digitise the three most time-consuming workflows and cut handling time by 25% within 4 quarters",
          why="Process Engineering asks which processes can be digitised and automated, which process map applies and how process performance output is measured",
          kpis=[("Handling time per order or case", "down 25% in 4 quarters"), ("Error rate", "down 30%")],
          risks=["Automating a broken process: simplify before digitising"], ms=[("Process map completed", 1), ("First workflow automated", 3)],
          links=["Canvas: Process Engineering", "Wade: Processes", "Elia: Process"]),
        T(title="Inventory and planning integration", quick=False, effort="medium", dur=3, budget=22000, owner="Operations lead", dep="Cloud and Data",
          obj="Integrate stock and planning data so that stock-outs fall by 30% within 4 quarters",
          why="Process Engineering and Cloud and Data require IT needs driven by new processes and linked platforms and data",
          kpis=[("Stock-outs", "down 30% in 4 quarters"), ("Stock accuracy", "95% or more")],
          risks=["Integration effort underestimated"], ms=[("Data model agreed", 1), ("Integration live", 3)],
          links=["Canvas: Process Engineering", "Wade: IT capability", "Elia: Platform"]),
    ],
    "Digital Leadership & Culture": [
        T(title="Digital skills and change-management programme", quick=True, effort="low", dur=4, budget=8000, owner="Managing director / HR",
          obj="Raise digital skills so that 100% of employees complete training and 80% use the new tools within 3 quarters",
          why="Digital Leadership & Culture asks where employees stand, what skills are needed and how employees are specifically supported in the change process",
          kpis=[("Employees trained", "100% within 3 quarters"), ("Active use of new tools", "80% or more")],
          risks=["Change fatigue and resistance if the team is not involved early (people)"], ms=[("Skills survey done", 1), ("Training waves completed", 3)],
          links=["Canvas: Digital Leadership & Culture", "Wade: People", "Elia: People"]),
        T(title="Transformation governance and ambassadors", quick=False, effort="low", dur=4, budget=4000, owner="Managing director / HR",
          obj="Install a monthly transformation review with named owners and 3 staff ambassadors by quarter 2",
          why="Digital Leadership & Culture covers new management principles, organisational forms and digital leadership developed together with employees",
          kpis=[("Monthly reviews held", "12 of 12 in the first year"), ("Ambassadors named", "3 by quarter 2")],
          risks=["Reviews become a reporting ritual without decisions"], ms=[("Governance charter approved", 1)],
          links=["Canvas: Digital Leadership & Culture", "Wade: Structure", "Elia: Project"]),
    ],
    "Digital Marketing": [
        T(title="Content and social-media programme", quick=True, effort="low", dur=4, budget=9000, owner="Marketing lead",
          obj="Publish regular content on the main social channels and grow the engaged audience by 30% within 4 quarters",
          why="Digital Marketing needs a holistic digital marketing strategy and platforms such as social media and content marketing, continuously optimised",
          kpis=[("Engaged followers", "up 30% in 4 quarters"), ("Website conversion rate", "2% or more")],
          risks=["Content effort exceeds team capacity: set a realistic cadence"], ms=[("Content plan approved", 1), ("First campaign published", 1)],
          links=["Canvas: Digital Marketing", "Wade: Engagement model", "Elia: Platform"]),
        T(title="E-mail and CRM-driven campaigns", quick=False, effort="medium", dur=3, budget=11000, owner="Marketing lead", dep="Cloud and Data",
          obj="Run segmented e-mail campaigns on CRM data with an open rate of 30% and a purchase conversion of 3% per campaign",
          why="Digital Marketing covers CRM, marketing automation and e-commerce solutions and continuously optimised marketing and sales initiatives",
          kpis=[("E-mail open rate", "30% or more"), ("Purchase conversion per campaign", "3% or more")],
          risks=["Campaign consent and opt-out rules (GDPR) not respected (privacy)"], ms=[("Segments defined", 1), ("First CRM campaign sent", 2)],
          links=["Canvas: Digital Marketing", "Wade: Engagement model", "Elia: Protection and Privacy"]),
    ],
}


def _pick_fields(cv: dict, limit: int) -> list[str]:
    w = {"high": 3.0, "medium": 1.5, "low": 0.3}
    scored = sorted(cv["fields"], key=lambda f: -(w[f["relevance"]] * (5 - f["maturity"])))
    chosen = [f["field"] for f in scored][:limit]
    if "Cloud and Data" not in chosen and any(f in chosen for f in ("Digital Marketing", "Customer Centricity")):
        chosen[-1] = "Cloud and Data"  # data foundation is a prerequisite for CRM-driven marketing / personalisation
    return chosen


def _best_chunks(text: str, chunks: list[dict], n: int = 2) -> list[str]:
    tw = _cw(text)
    scored = sorted(((len(tw & _cw(ch["text"])), ch["id"]) for ch in chunks), reverse=True)
    return [cid for s, cid in scored if s >= 3][:n]


def _schedule(inits: list[dict], limit: int, horizon: int) -> None:
    """Place initiatives: dependencies first, quick wins early, parallel load <= limit."""
    rank = {"high": 0, "medium": 1, "low": 2}
    by_id = {i["id"]: i for i in inits}
    needed = {d for i in inits for d in i.get("dependencies", [])}  # foundations other initiatives rely on
    order = sorted(inits, key=lambda i: (i["id"] not in needed, not i["quick_win"], rank[i["priority"]]))
    load = [0] * (horizon + 2)
    placed: set[str] = set()

    def place(i: dict) -> None:
        if i["id"] in placed:
            return
        for d in i.get("dependencies", []):
            if d in by_id:
                place(by_id[d])
        start = 1 if (i["quick_win"] or i["id"] in needed) else 2
        for d in i.get("dependencies", []):
            if d in by_id:
                start = max(start, by_id[d]["start_quarter"] + 1)
        dur = i["duration_quarters"]
        while start + dur - 1 <= horizon and any(load[q] >= limit for q in range(start, start + dur)):
            start += 1
        if start + dur - 1 > horizon:
            start = max(1, horizon - dur + 1)
        i["start_quarter"] = start
        for q in range(start, start + dur):
            load[q] += 1
        for m in i["milestones"]:
            m["quarter"] = min(start + m.pop("offset") - 1, start + dur - 1)
        placed.add(i["id"])

    for i in order:
        place(i)


def _build_initiatives(p: dict, fields_variants: list[tuple[str, int]], draft: bool) -> list[dict]:
    cv, plan, chunks = p["canvas"], p["plan"], p.get("chunks", [])
    size = plan.get("size", "small")
    factor = SIZE_FACTOR.get(size, 1.0)
    fmap = {f["field"]: f for f in cv["fields"]}
    inits = []
    for n, (field, variant) in enumerate(fields_variants, start=1):
        t = TEMPLATES[field][min(variant, len(TEMPLATES[field]) - 1)]
        f = fmap[field]
        prio = "high" if (f["relevance"] == "high" and f["maturity"] <= 3) else "low" if f["relevance"] == "low" else "medium"
        base = {"id": f"I{n}", "title": t["title"], "action_field": field,
                "objective": t["obj"] if not draft else _short(t["obj"], 16).split(" within")[0],
                "priority": prio, "quick_win": bool(t["quick"]), "owner": t["owner"], "effort": t["effort"],
                "duration_quarters": t["dur"], "start_quarter": 1, "budget": int(round(t["budget"] * factor / 500.0) * 500),
                "budget_note": "order-of-magnitude assumption (investment + first-year running cost)"}
        if draft:  # economical-model stand-in: leaner content (one KPI, one milestone, canvas link only, no risks / citations)
            k = t["kpis"][0]
            base.update(rationale=_short(t["why"], 12), framework_links=[t["links"][0]], kpis=[{"name": k[0], "target": k[1]}],
                        milestones=[{"name": t["ms"][-1][0], "offset": t["ms"][-1][1]}], risks=[], dependencies=[], citations=[])
        else:
            text = " ".join([t["title"], t["obj"], t["why"], " ".join(t["links"]), field])
            base.update(rationale=f"{t['why']}. Maturity {f['maturity']}/5, relevance {f['relevance']}.",
                        framework_links=t["links"], kpis=[{"name": a, "target": b} for a, b in t["kpis"]], risks=list(t["risks"]),
                        milestones=[{"name": a, "offset": b} for a, b in t["ms"]], dependencies=[],
                        citations=_best_chunks(text, chunks) or ([f["citations"][0]] if f.get("citations") else []))
        base["_dep_field"] = t.get("dep")
        inits.append(base)
    for i in inits:  # dependencies by field
        dep_field = i.pop("_dep_field")
        if dep_field and not draft:
            dep = next((x for x in inits if x["action_field"] == dep_field and x["id"] != i["id"]), None)
            if dep:
                i["dependencies"] = [dep["id"]]
    return inits


def _roadmap_dict(p: dict, inits: list[dict], stage: str) -> dict:
    plan, st = p["plan"], p["strategy"]
    horizon = p.get("horizon", 12)
    _schedule(inits, PAR_LIMIT.get(plan.get("size", "small"), 4), horizon)
    return {"company": plan["company"], "vision": st.get("vision") or plan["objectives"][0], "horizon_quarters": horizon,
            "currency": plan.get("currency", "EUR"), "objectives": plan["objectives"][:4],
            "assumptions": ["Budgets are order-of-magnitude assumptions, to be replaced by supplier quotes",
                            "Owners are roles; named persons must be assigned by management",
                            "No baseline KPI values were given in the case: baselines are to be measured in quarter 1"],
            "initiatives": inits, "stage": stage}


def roadmap_draft(p: dict) -> dict:
    fields = _pick_fields(p["canvas"], 5)
    return _roadmap_dict(p, _build_initiatives(p, [(f, 0) for f in fields], draft=True), "draft")


def roadmap_refine(p: dict) -> dict:
    drafted = [i["action_field"] for i in p["draft"]["initiatives"]]
    fv = [(f, 0) for f in drafted]
    ranked = _pick_fields(p["canvas"], 7)
    for f in ranked[:2]:  # the strong model enriches the two most important fields with a second initiative
        if len(fv) < 7 and len(TEMPLATES[f]) > 1:
            fv.append((f, 1))
    return _roadmap_dict(p, _build_initiatives(p, fv, draft=False), "final")


def roadmap_revise(p: dict) -> dict:
    rm = p["draft"]  # the roadmap to revise
    limit = PAR_LIMIT.get(p["plan"].get("size", "small"), 4)
    horizon = rm.get("horizon_quarters", 12)
    inits = rm["initiatives"]
    for iss in p.get("issues", []):
        msg = iss["message"].lower()
        if "privacy" in msg or "data protection" in msg:
            tgt = next((i for i in inits if i["action_field"] == "Cloud and Data"), inits[0])
            tgt["risks"].append("Personal-data protection (GDPR): define legal basis, consent and retention before collecting data (privacy)")
        elif "parallel" in msg:
            for _ in range(horizon):
                peak = max(sum(1 for i in inits if i["start_quarter"] <= q < i["start_quarter"] + i["duration_quarters"]) for q in range(1, horizon + 1))
                if peak <= limit:
                    break
                late = sorted([i for i in inits if not i["quick_win"]], key=lambda i: -i["start_quarter"])
                if not late:
                    break
                late[0]["start_quarter"] = min(horizon, late[0]["start_quarter"] + 1)
                late[0]["duration_quarters"] = max(1, min(late[0]["duration_quarters"], horizon - late[0]["start_quarter"] + 1))
        elif "quick win" in msg and not any(i["quick_win"] for i in inits):
            cheapest = min(inits, key=lambda i: i["budget"])
            cheapest["quick_win"], cheapest["start_quarter"] = True, 1
        elif "missing owner" in msg:
            for i in inits:
                i["owner"] = i["owner"] or "Project owner (to be named)"
    for i in inits:
        for m in i["milestones"]:
            m["quarter"] = min(max(m["quarter"], i["start_quarter"]), i["start_quarter"] + i["duration_quarters"] - 1)
    rm["stage"] = "revised"
    return rm


def evaluator(p: dict) -> dict:
    rm, cv, plan = p["roadmap"], p["canvas"], p["plan"]
    inits = rm["initiatives"]
    issues, strengths = [], []
    fmap = {f["field"]: f for f in cv["fields"]}
    covered = {i["action_field"] for i in inits}
    if fmap["Digital Leadership & Culture"]["maturity"] <= 2 and "Digital Leadership & Culture" not in covered:
        issues.append({"severity": "medium", "category": "omission", "initiative_id": None,
                       "message": "Digital skills/culture maturity is low but no change-management initiative accompanies the technology work"})
    budgets = [int(m.replace(",", "")) * (1000 if k else 1)
               for m, k in re.findall(r"[£€$]\s?(\d[\d,]*)\s?(k)?\b", p.get("plan_text", ""))] if p.get("plan_text") else []
    total = sum(i["budget"] for i in inits)
    if budgets and total > max(budgets):
        issues.append({"severity": "high", "category": "inconsistency", "initiative_id": None,
                       "message": f"Total estimated budget {total:,} exceeds the largest budget figure mentioned in the case ({max(budgets):,})"})
    early = [i for i in inits if i["start_quarter"] == 1]
    if len(early) > 3:
        issues.append({"severity": "low", "category": "risk", "initiative_id": None, "message": f"{len(early)} initiatives start in quarter 1; capacity of a small team may be exceeded"})
    for i in inits:
        if i["kpis"] and "baseline" not in " ".join(k["name"].lower() for k in i["kpis"]):
            issues.append({"severity": "low", "category": "weak_point", "initiative_id": i["id"], "message": "KPI baselines are not stated; measure them in the first quarter"})
            break
    strengths.append("Initiatives are traceable to canvas action fields and Why/What/How categories")
    if any(i["quick_win"] for i in inits):
        strengths.append("Quick wins are present and scheduled early")
    return {"issues": issues[:6], "strengths": strengths,
            "verdict": "Credible roadmap; address the listed weak points before approval." if issues else "Credible and consistent roadmap."}


HANDLERS = {"planner": planner, "canvas": canvas, "strategist": strategist, "roadmap_draft": roadmap_draft,
            "roadmap_refine": roadmap_refine, "roadmap_revise": roadmap_revise, "evaluator": evaluator}
