"""Exports of a run result: Markdown report, CSV roadmap table (Peter's roadmap columns)."""
from __future__ import annotations

import csv
import io


def roadmap_rows(result: dict) -> list[dict]:
    rm = result["roadmap"]
    cur = rm.get("currency", "EUR")
    rows = []
    for i in rm["initiatives"]:
        end = i["start_quarter"] + i["duration_quarters"] - 1
        rows.append({
            "Initiative": f'{i["id"]} {i["title"]}', "Action field": i["action_field"], "Objectives": i["objective"],
            "Owner": i["owner"], f"Budget ({cur})": i["budget"], "Priority": i["priority"], "Quick win": "yes" if i["quick_win"] else "no",
            "Start": f'Q{i["start_quarter"]}', "End": f"Q{end}", "Duration (quarters)": i["duration_quarters"],
            "Milestones": "; ".join(f'Q{m["quarter"]}: {m["name"]}' for m in i["milestones"]),
            "Progress indicators (KPIs)": "; ".join(f'{k["name"]}: {k["target"]}' for k in i["kpis"]),
            "Risks": "; ".join(i["risks"]), "Depends on": ", ".join(i["dependencies"]),
            "Framework links": "; ".join(i["framework_links"]), "Sources": ", ".join(i["citations"]),
        })
    return rows


def roadmap_csv(result: dict) -> str:
    rows = roadmap_rows(result)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def to_markdown(result: dict) -> str:
    p, c, s, rm, ev, sm = result["plan"], result["canvas"], result["strategy"], result["roadmap"], result["evaluation"], result["summary"]
    cur = rm.get("currency", "EUR")
    L = [f"# Digital transformation roadmap - {rm.get('company') or p['company']}", "",
         f"*Run {result['run_id']} - {result['created']} - depth: {result['depth']} - "
         f"{'SIMULATED (offline) models' if sm['simulated'] else 'live models'}*", "",
         "## 1. Case understanding (Why / What / How)", p["summary"], "", "**Objectives**", *[f"- {x}" for x in p["objectives"]], "",
         "**Why transform?**", *[f"- {d['driver']} ({d['strength']}): {d['evidence']}" for d in p["why_drivers"]], f"- Purpose: {p['why_purpose']}", "",
         "**What to transform?** (digitization piano)", *[f"- {d['category']} ({d['priority']}): {d['rationale']}" for d in p["what_priorities"]], "",
         f"**How?** {p['how_approach']}", "", "## 2. Digital Transformation Canvas assessment", "",
         "| Action field | Maturity | Relevance | Main gap |", "|---|---|---|---|"]
    L += [f"| {f['field']} | {f['maturity']}/5 | {f['relevance']} | {(f['gaps'] or [''])[0]} |" for f in c["fields"]]
    L += ["", "## 3. Strategy", f"**Purpose:** {s['purpose']}", "", f"**Vision:** {s['vision']}", "",
          "**Operational pillars**", *[f"- {k.capitalize()}: {v}" for k, v in s["pillars"].items()], "",
          "**Value**", *[f"- {v}" for v in s["value"]], "", "**Pitfalls**", *[f"- ({x['category']}) {x['risk']} -> {x['mitigation']}" for x in s["pitfalls"]], "",
          "**Phases**", *[f"- {x['name']} ({x['horizon']}): {x['focus']}" for x in s["phases"]], "",
          f"## 4. Roadmap ({rm['horizon_quarters']} quarters, total budget {sum(i['budget'] for i in rm['initiatives']):,} {cur})", ""]
    for i in rm["initiatives"]:
        end = i["start_quarter"] + i["duration_quarters"] - 1
        L += [f"### {i['id']} - {i['title']}", f"- **Action field:** {i['action_field']} - **Priority:** {i['priority']}{' - quick win' if i['quick_win'] else ''}",
              f"- **Objective:** {i['objective']}", f"- **Owner:** {i['owner']} - **Timing:** Q{i['start_quarter']}-Q{end} - **Budget:** {i['budget']:,} {cur} ({i['budget_note']})",
              f"- **Milestones:** " + "; ".join(f"Q{m['quarter']} {m['name']}" for m in i["milestones"]),
              f"- **KPIs:** " + "; ".join(f"{k['name']} = {k['target']}" for k in i["kpis"]),
              f"- **Risks:** " + "; ".join(i["risks"]) if i["risks"] else "- **Risks:** none listed",
              f"- **Depends on:** {', '.join(i['dependencies']) or '-'} - **Framework links:** {', '.join(i['framework_links'])}",
              f"- **Sources:** {', '.join(i['citations']) or '-'}", ""]
    L += ["**Assumptions**", *[f"- {a}" for a in rm["assumptions"]], "", f"## 5. Evaluation - overall {ev['overall']}/100 (grounding {ev['grounding_score']}%)",
          *[f"- {k}: {v}" for k, v in ev["scores"].items()], "", f"Verdict: {ev['verdict']}", "", "**Issues**",
          *[f"- [{i['severity']}] {i['message']}" for i in ev["issues"]], "",
          "## 6. Models, cost and energy", f"- LLM calls: {sm['llm_calls']} (cache hits: {sm['cache_hits']})",
          f"- Tokens in/out: {sm['tokens_in']:,} / {sm['tokens_out']:,}", f"- Estimated cost: ${sm['cost_usd']:.4f} vs ${sm['all_strong_cost_usd']:.4f} if every call used the strong model ({sm['cost_saving_pct']}% saved)",
          f"- Estimated energy (planning assumption): {sm['energy_wh']} Wh vs {sm['all_strong_energy_wh']} Wh ({sm['energy_saving_pct']}% saved)"]
    return "\n".join(L)
