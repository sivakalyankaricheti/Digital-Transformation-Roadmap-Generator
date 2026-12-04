"""FR10 - Streamlit dashboard: submit a case, follow the agents, inspect sources / routing / cost, export the roadmap.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.backend import make_backend  # noqa: E402
from dtroadmap.config import EXAMPLES_DIR  # noqa: E402
from dtroadmap.data_ingestion.loader import load_business_document  # noqa: E402
from dtroadmap.export import roadmap_csv, roadmap_rows, to_markdown  # noqa: E402

st.set_page_config(page_title="DT Roadmap Studio", page_icon="🧭", layout="wide")
TEAL, NAVY, AMBER, GREY = "#0F8B8D", "#143642", "#EC9A29", "#A8B3B8"
MODEL_COLORS = {"gemini-flash": "#0F8B8D", "gemini-pro": "#143642", "llama-local": "#EC9A29"}
st.markdown("""<style>
.block-container{padding-top:1.2rem;max-width:1250px}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.78rem;font-weight:600;margin-right:6px}
.live{background:#d6f0e6;color:#0b5d3b}.sim{background:#fde9c8;color:#7a4b00}.off{background:#f6d4d4;color:#8a1c1c}
.card{border:1px solid #e3e8ea;border-radius:10px;padding:12px 14px;background:#fff;height:100%}
.card h4{margin:0 0 6px 0;color:#143642;font-size:1rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading index and models...")
def backend():
    return make_backend()


be = backend()
info = be.info()


def badge(mode: str) -> str:
    cls = {"live": "live", "simulated": "sim"}.get(mode, "off")
    return f'<span class="badge {cls}">{mode.upper()}</span>'


# ------------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🧭 DT Roadmap Studio")
    st.caption(f"Backend: **{be.mode}** · index: {info['index']['n_chunks']} chunks / {info['index']['n_documents']} documents "
               f"({'reloaded from disk' if info['index']['loaded_from_disk'] else 'built now'})")
    st.markdown("**Models**")
    for k, m in info["models"].items():
        st.markdown(f"{m['label']} <small>({m['model_id']})</small> {badge(m['mode'])}", unsafe_allow_html=True)
    st.divider()
    depth = st.selectbox("Pipeline depth", ["auto", "quick", "standard", "deep"], help="auto = chosen from the case complexity; quick skips the Strategist LLM call, refinement and LLM critique")
    profile = st.selectbox("Routing profile", ["balanced", "economy", "quality"], help="economy prefers cheap/local models, quality prefers the strongest model")
    use_cache = st.toggle("Use result cache", value=True)
    force = st.selectbox("Force a single model (baseline experiment)", ["(router decides)", "gemini-flash", "gemini-pro", "llama-local"])
    horizon = st.slider("Roadmap horizon (quarters)", 4, 16, 12)
    if st.button("Clear cache"):
        st.toast(f"Cache cleared ({be.clear_cache()['cleared_entries']} entries)")

st.title("Digital transformation roadmap generator")
st.caption("Multi-agent · multi-LLM · RAG over three transformation frameworks (IMD/Cisco, Digital Transformation Canvas, Business Horizons canvas)")

# ------------------------------------------------------------------------------------------ input
example_files = sorted(EXAMPLES_DIR.glob("case_*.txt"))
official_case = EXAMPLES_DIR / "Alexandras_Bikeshop_Digital_Roadmap.pdf"
normalized_case = EXAMPLES_DIR / "Alexandras_Bikeshop_case.md"
if normalized_case.exists():
    example_files.insert(0, normalized_case)
if official_case.exists():
    example_files.append(official_case)
examples = {
    ("Alexandra's Bikeshop (normalized source case)" if p == normalized_case else
     "Alexandra's Bikeshop (source PDF)" if p.suffix.lower() == ".pdf"
     else p.stem.replace("case_", "").replace("_", " ").title()): p
    for p in example_files
}
c1, c2 = st.columns([3, 2])
with c2:
    choice = st.selectbox("Example case", ["(write my own)"] + list(examples), index=1 if normalized_case.exists() else 0)
    up = st.file_uploader("...or upload a business document (txt, md, pdf)", type=["txt", "md", "pdf"])
with c1:
    if choice in examples:
        example = examples[choice]
        default = load_business_document(example) if example.suffix.lower() == ".pdf" else example.read_text(encoding="utf-8")
    else:
        default = st.session_state.get("case_text", "")
    if up is not None:
        default = load_business_document(up.getvalue(), up.name)
    case = st.text_area("Business case", value=default, height=230, placeholder="Describe the company, its context, objectives and constraints...")
    st.session_state["case_text"] = case

run = st.button("Generate roadmap", type="primary", disabled=len(case.split()) < 12)
if len(case.split()) < 12:
    st.info("Enter at least 12 words (company, context, objectives).")

if run:
    opts = {"depth": depth, "routing_profile": profile, "use_cache": use_cache, "horizon_quarters": horizon,
            "force_model": None if force.startswith("(") else force}
    try:
        with st.status("Running the agent pipeline...", expanded=True) as status:
            st.write("① Retrieval · Planner · Canvas analysis · Strategist")
            partial = be.analyze(case, opts)
            st.write(f"✔ Analysis done (depth **{partial['depth']}**, complexity {partial['complexity']}).")
            st.write("② Roadmap generator · Evaluator (· revision)")
            st.session_state["result"] = be.generate(partial["run_id"])
            status.update(label="Roadmap ready", state="complete")
    except Exception as exc:  # noqa: BLE001
        st.error(f"The pipeline failed: {exc}")

res = st.session_state.get("result")
if not res:
    st.stop()

sm, ev, rm, plan = res["summary"], res["evaluation"], res["roadmap"], res["plan"]
if sm["simulated"]:
    st.warning("Some or all models ran in **offline simulation** (no API key / local model detected). Structure, routing, cache and costs are "
               "real; the text content comes from a rule-based simulator. Set `GEMINI_API_KEY` and/or start Ollama for live results.")

m = st.columns(6)
m[0].metric("Quality score", f"{ev['overall']:.0f}/100")
m[1].metric("Initiatives", len(rm["initiatives"]))
m[2].metric("Budget (est.)", f"{sum(i['budget'] for i in rm['initiatives'])/1000:.0f}k {rm['currency']}")
m[3].metric("LLM calls / cache hits", f"{sm['llm_calls']} / {sm['cache_hits']}")
m[4].metric("Est. cost", f"${sm['cost_usd']:.3f}", f"-{sm['cost_saving_pct']}% vs all-strong", delta_color="inverse")
m[5].metric("Est. energy", f"{sm['energy_wh']} Wh", f"-{sm['energy_saving_pct']}%", delta_color="inverse")

tabs = st.tabs(["Roadmap", "Case (Why/What/How)", "Canvas", "Strategy", "Evaluation", "Routing & cost", "Sources (RAG)", "History"])

# ------------------------------------------------------------------------------------------ roadmap
with tabs[0]:
    st.subheader(f"{rm['company']} · {rm['horizon_quarters']}-quarter roadmap")
    st.write(f"**Vision:** {rm['vision']}")
    df = pd.DataFrame([{"id": i["id"], "title": f"{i['id']} {i['title']}", "field": i["action_field"], "start": i["start_quarter"] - 1,
                        "end": i["start_quarter"] + i["duration_quarters"] - 1, "priority": i["priority"], "budget": i["budget"],
                        "quick_win": i["quick_win"]} for i in rm["initiatives"]])
    gantt = (alt.Chart(df).mark_bar(cornerRadius=4, height=22).encode(
        x=alt.X("start:Q", title="Quarter", scale=alt.Scale(domain=[0, rm["horizon_quarters"]]), axis=alt.Axis(values=list(range(0, rm["horizon_quarters"] + 1)), labelExpr="'Q' + (datum.value + 1)")),
        x2="end:Q", y=alt.Y("title:N", sort=alt.EncodingSortField("start", order="ascending"), title=None, axis=alt.Axis(labelLimit=330)),
        color=alt.Color("field:N", legend=alt.Legend(title="Action field", orient="bottom", columns=3)),
        tooltip=["title", "field", "priority", "budget", "quick_win"]).properties(height=34 * len(df) + 70))
    st.altair_chart(gantt, use_container_width=True)
    st.dataframe(pd.DataFrame(roadmap_rows(res)).drop(columns=["Framework links"]), use_container_width=True, hide_index=True)
    for i in rm["initiatives"]:
        with st.expander(f"{i['id']} · {i['title']}  —  {i['action_field']} · {i['priority']}{' · quick win' if i['quick_win'] else ''}"):
            a, b = st.columns(2)
            a.markdown(f"**Objective:** {i['objective']}\n\n**Rationale:** {i['rationale']}\n\n**Owner:** {i['owner']}  \n**Timing:** Q{i['start_quarter']}–Q{i['start_quarter'] + i['duration_quarters'] - 1} · "
                       f"**Budget:** {i['budget']:,} {rm['currency']} <small>({i['budget_note']})</small>", unsafe_allow_html=True)
            b.markdown("**KPIs**\n" + "\n".join(f"- {k['name']}: {k['target']}" for k in i["kpis"]) + "\n\n**Milestones**\n" + "\n".join(f"- Q{x['quarter']}: {x['name']}" for x in i["milestones"])
                       + "\n\n**Risks**\n" + ("\n".join(f"- {r}" for r in i["risks"]) or "- none listed"))
            st.caption(f"Depends on: {', '.join(i['dependencies']) or '–'} · Framework links: {', '.join(i['framework_links'])} · Sources: {', '.join(i['citations']) or '–'}")
    st.markdown("**Assumptions**\n" + "\n".join(f"- {a}" for a in rm["assumptions"]))
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Markdown report", to_markdown(res), f"roadmap_{res['run_id']}.md", "text/markdown")
    d2.download_button("⬇ CSV (roadmap table)", roadmap_csv(res), f"roadmap_{res['run_id']}.csv", "text/csv")
    d3.download_button("⬇ Full JSON (with trace)", json.dumps(res, indent=2, ensure_ascii=False), f"run_{res['run_id']}.json", "application/json")

# ------------------------------------------------------------------------------------------ case
with tabs[1]:
    st.write(plan["summary"])
    a, b, c = st.columns(3)
    a.markdown("**Objectives**\n" + "\n".join(f"- {x}" for x in plan["objectives"]))
    b.markdown("**Stakes**\n" + "\n".join(f"- {x}" for x in plan["stakes"]) + "\n\n**Opportunities**\n" + "\n".join(f"- {x}" for x in plan["opportunities"]))
    c.markdown("**Constraints**\n" + "\n".join(f"- {x}" for x in plan["constraints"]))
    w1, w2, w3 = st.columns(3)
    w1.markdown('<div class="card"><h4>WHY transform?</h4>' + "".join(f"<p><b>{d['driver']}</b> ({d['strength']})<br><small>{d['evidence']}</small></p>" for d in plan["why_drivers"])
                + f"<p><i>{plan['why_purpose']}</i></p></div>", unsafe_allow_html=True)
    w2.markdown('<div class="card"><h4>WHAT to transform?</h4>' + "".join(f"<p><b>{d['category']}</b> ({d['priority']})<br><small>{d['rationale']}</small></p>" for d in plan["what_priorities"]) + "</div>", unsafe_allow_html=True)
    w3.markdown('<div class="card"><h4>HOW to transform?</h4>' + f"<p>{plan['how_approach']}</p>" + "".join(f"<p>• {x}</p>" for x in plan["how_conditions"]) + "</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------------------ canvas
with tabs[2]:
    cdf = pd.DataFrame([{"field": f["field"], "maturity": f["maturity"], "relevance": f["relevance"]} for f in res["canvas"]["fields"]])
    ch = alt.Chart(cdf).mark_bar(cornerRadius=3).encode(
        y=alt.Y("field:N", sort=None, title=None), x=alt.X("maturity:Q", scale=alt.Scale(domain=[0, 5]), title="Maturity (1 = absent, 5 = leading)"),
        color=alt.Color("relevance:N", scale=alt.Scale(domain=["high", "medium", "low"], range=[NAVY, TEAL, GREY]), legend=alt.Legend(title="Relevance", orient="bottom")),
        tooltip=["field", "maturity", "relevance"]).properties(height=300)
    st.altair_chart(ch, use_container_width=True)
    st.caption(res["canvas"]["summary"])
    for f in res["canvas"]["fields"]:
        with st.expander(f"{f['field']} · maturity {f['maturity']}/5 · relevance {f['relevance']}"):
            st.markdown(f"**Evidence:** {f['evidence']}\n\n**Gaps**\n" + "\n".join(f"- {g}" for g in f["gaps"]) + "\n\n**Opportunities**\n" + "\n".join(f"- {o}" for o in f["opportunities"]))
            st.caption("Sources: " + (", ".join(f["citations"]) or "–"))

# ------------------------------------------------------------------------------------------ strategy
with tabs[3]:
    s = res["strategy"]
    st.markdown(f"**Purpose:** {s['purpose']}\n\n**Vision:** {s['vision']}")
    cols = st.columns(4)
    for col, (k, v) in zip(cols, s["pillars"].items()):
        col.markdown(f'<div class="card"><h4>{k.capitalize()}</h4><small>{v}</small></div>', unsafe_allow_html=True)
    st.markdown("**Expected value**\n" + "\n".join(f"- {v}" for v in s["value"]))
    st.markdown("**Pitfalls (Protection · Privacy · Project)**")
    st.dataframe(pd.DataFrame(s["pitfalls"]), use_container_width=True, hide_index=True)
    st.markdown("**Strategic trajectory**")
    st.dataframe(pd.DataFrame(s["phases"]), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------------------ evaluation
with tabs[4]:
    st.markdown(f"### {ev['overall']}/100 — {ev['verdict']}")
    edf = pd.DataFrame({"dimension": list(ev["scores"]), "score": list(ev["scores"].values())})
    st.altair_chart(alt.Chart(edf).mark_bar(cornerRadius=3, color=TEAL).encode(x=alt.X("score:Q", scale=alt.Scale(domain=[0, 100])), y=alt.Y("dimension:N", sort=None, title=None),
                                                                              tooltip=["dimension", "score"]).properties(height=240), use_container_width=True)
    st.markdown("**Strengths**\n" + "\n".join(f"- {x}" for x in ev["strengths"]))
    st.markdown("**Issues found**")
    st.dataframe(pd.DataFrame(ev["issues"]) if ev["issues"] else pd.DataFrame({"message": ["none"]}), use_container_width=True, hide_index=True)
    st.markdown("**Pipeline decisions**\n" + "\n".join(f"- {d}" for d in res["decisions"]))

# ------------------------------------------------------------------------------------------ routing & cost
with tabs[5]:
    tdf = pd.DataFrame(res["trace"])
    show = tdf[["stage", "agent", "model", "tokens_in", "tokens_out", "cost_usd", "energy_wh", "latency_s", "cache_hit", "simulated", "note"]]
    st.dataframe(show, use_container_width=True, hide_index=True)
    a, b = st.columns(2)
    bm = pd.DataFrame([{"model": k, "cost_usd": v["cost_usd"], "calls": v["calls"], "tokens": v["tokens_in"] + v["tokens_out"]} for k, v in sm["by_model"].items()])
    a.altair_chart(alt.Chart(bm).mark_bar(cornerRadius=3).encode(x=alt.X("model:N", title=None), y=alt.Y("calls:Q", title="LLM calls"),
                                                                 color=alt.Color("model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())), legend=None),
                                                                 tooltip=["model", "calls", "tokens", "cost_usd"]).properties(title="Calls per model", height=240), use_container_width=True)
    cmp = pd.DataFrame({"strategy": ["Multi-LLM routing (this run)", "Every call on the strong model"], "cost_usd": [sm["cost_usd"], sm["all_strong_cost_usd"]]})
    b.altair_chart(alt.Chart(cmp).mark_bar(cornerRadius=3).encode(x=alt.X("strategy:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)), y=alt.Y("cost_usd:Q", title="Estimated cost (USD)"),
                                                                  color=alt.Color("strategy:N", scale=alt.Scale(domain=["Multi-LLM routing (this run)", "Every call on the strong model"], range=[TEAL, GREY]), legend=None)).properties(title="Cost vs single-model baseline", height=240), use_container_width=True)
    st.caption(f"Context compression: {sm['context_tokens_raw']:,} raw passage tokens → {sm['context_tokens_injected']:,} injected "
               f"({100 - 100 * sm['context_tokens_injected'] / max(1, sm['context_tokens_raw']):.0f}% fewer). Cache this run: {sm['cache_hits']} of {sm['cache_hits'] + sm['llm_calls']} calls served from cache ({res['cache']['entries']} entries stored). "
               "Prices are indicative list prices; energy figures are planning assumptions used to compare strategies, not measurements.")
    st.markdown("**Why each model was chosen**")
    for r in res["trace"]:
        with st.expander(f"{r['stage']} → {r['model']}{' (cache)' if r['cache_hit'] else ''}"):
            st.write(r["reason"])
            st.dataframe(pd.DataFrame(r["routing"]["candidates"]), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------------------ sources
with tabs[6]:
    for name, pack in res["retrieval"].items():
        st.markdown(f"**{name} pack** — {len(pack['hits'])} passages, {pack['raw_tokens']} → {pack['injected_tokens']} tokens{' (condensed by the local model)' if pack['condensed'] else ''}")
        for h in pack["hits"]:
            with st.expander(f"{h['chunk_id']} · {h['citation']} p.{h['page']} · {h['section'][:60]}"):
                st.write(h["text"])
                st.caption(f"framework: {h['framework']} · tags: {', '.join(h['tags']) or '–'} · RRF score {h['score']}")
    st.divider()
    q = st.text_input("Ask the corpus (hybrid retrieval)", placeholder="e.g. how should quick wins be selected?")
    if q:
        for h in be.retrieve(q, 4):
            st.markdown(f"**{h['chunk_id']}** · {h['citation']} p.{h['page']} · score {h['score']}  \n{h['text'][:420]}…")

# ------------------------------------------------------------------------------------------ history
with tabs[7]:
    hist = be.runs()
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)
        pick = st.selectbox("Load a previous run", [h["run_id"] for h in hist])
        if st.button("Load"):
            st.session_state["result"] = be.load_run(pick)
            st.rerun()
    else:
        st.info("No saved run yet.")
