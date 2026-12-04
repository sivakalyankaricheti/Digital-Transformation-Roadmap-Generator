from dtroadmap.cache.store import ResultCache
from dtroadmap.chunking_embeddings.chunker import chunk_corpus
from dtroadmap.config import CORPUS_DIR, Settings, get_models
from dtroadmap.data_ingestion.loader import load_corpus
from dtroadmap.routing.router import Router, TaskSpec
from dtroadmap.schemas import Roadmap
from dtroadmap.vector_store.store import ensure_index


def _router(profile="balanced", **kw):
    m = get_models()
    return Router(m, {k: True for k in m}, profile, **kw)


def test_chunks_are_bounded_and_tagged():
    ch = chunk_corpus(load_corpus(CORPUS_DIR))
    assert len(ch) > 50 and {c.framework for c in ch} == {"imd_wade", "canvas_peter", "elia_canvas"}
    assert max(c.n_words for c in ch) < 400 and all(c.chunk_id for c in ch)


def test_index_persistence(tmp_path):
    s = Settings(llm_mode="mock")
    _, i1 = ensure_index(CORPUS_DIR, tmp_path, s)
    _, i2 = ensure_index(CORPUS_DIR, tmp_path, s)
    assert not i1.loaded_from_disk and i2.loaded_from_disk and i1.n_chunks == i2.n_chunks


def test_router_cheap_tasks_go_cheap_critical_go_strong():
    r = _router()
    assert r.route(TaskSpec("t", "condense", 0.3, "low")).model == "llama-local"
    assert r.route(TaskSpec("t", "generate_draft", 0.5, "medium")).model == "gemini-flash"
    assert r.route(TaskSpec("t", "generate_final", 0.8, "high")).model == "gemini-pro"


def test_router_constraints():
    r = _router()
    assert r.route(TaskSpec("t", "reason", 0.9, "high", local_only=True)).model == "llama-local"
    assert _router(force_model="gemini-pro").route(TaskSpec("t", "classify")).model == "gemini-pro"
    m = get_models()
    d = Router(m, {"gemini-flash": True, "gemini-pro": False, "llama-local": False}).route(TaskSpec("t", "reason", 0.9, "high"))
    assert d.model == "gemini-flash" and "no eligible" in d.reason


def test_router_budget_guard():
    r = _router(max_strong_calls=1)
    t = TaskSpec("t", "generate_final", 0.8, "high")
    assert r.route(t).model == "gemini-pro"
    r.strong_calls = 1
    assert r.route(t).model != "gemini-pro"


def test_cache_roundtrip(tmp_path):
    c = ResultCache(tmp_path / "c.sqlite")
    assert c.get("k") is None
    c.put("k", {"a": 1})
    assert c.get("k") == {"a": 1} and c.size() == 1 and c.snapshot()["hit_rate"] > 0
    assert c.clear() == 1 and c.get("k") is None
    off = ResultCache(tmp_path / "d.sqlite", enabled=False); off.put("k", 1); assert off.get("k") is None


def test_retrieval_filters(tmp_pipeline):
    hits = tmp_pipeline.retriever.search("quick wins and roadmap steps", 5, frameworks=["canvas_peter"])
    assert hits and all(h.chunk.framework == "canvas_peter" for h in hits)


def test_pipeline_end_to_end(tmp_pipeline, case_text):
    res = tmp_pipeline.run(case_text, {"depth": "standard", "use_cache": False})
    rm = Roadmap.model_validate(res["roadmap"])
    ids = {i.id for i in rm.initiatives}
    pos = {i.id: i.start_quarter for i in rm.initiatives}
    assert 5 <= len(ids) <= 12
    for i in rm.initiatives:
        assert i.kpis and i.milestones and i.start_quarter + i.duration_quarters - 1 <= rm.horizon_quarters
        assert all(d in ids and pos[d] <= i.start_quarter for d in i.dependencies)
    s = res["summary"]
    assert s["simulated"] and s["cost_usd"] < s["all_strong_cost_usd"] and s["context_tokens_injected"] < s["context_tokens_raw"]
    assert res["evaluation"]["overall"] >= 70 and tmp_pipeline.load_run(res["run_id"])["run_id"] == res["run_id"]


def test_cache_rerun_saves_calls(tmp_pipeline, case_text):
    tmp_pipeline.run(case_text, {"depth": "standard"})
    again = tmp_pipeline.run(case_text, {"depth": "standard"})
    assert again["summary"]["llm_calls"] == 0 and again["summary"]["cache_hits"] > 0


def test_quick_depth_uses_fewer_calls(tmp_pipeline, case_text):
    q = tmp_pipeline.run(case_text, {"depth": "quick", "use_cache": False})["summary"]["llm_calls"]
    d = tmp_pipeline.run(case_text, {"depth": "deep", "use_cache": False})["summary"]["llm_calls"]
    assert q < d


def test_input_validation(tmp_pipeline):
    import pytest
    with pytest.raises(ValueError):
        tmp_pipeline.run("too short", {})


def test_evaluator_flags_broken_roadmap(tmp_pipeline, case_text):
    from dtroadmap.agents.evaluator import deterministic_checks
    from dtroadmap.schemas import CanvasAnalysis, PlannerOutput
    res = tmp_pipeline.run(case_text, {"depth": "standard", "use_cache": False})
    rm = Roadmap.model_validate(res["roadmap"])
    good = deterministic_checks(rm, CanvasAnalysis.model_validate(res["canvas"]), PlannerOutput.model_validate(res["plan"]), tmp_pipeline.retriever, case_text)
    for i in rm.initiatives:
        i.kpis, i.milestones, i.citations = [], [], []
    rm.initiatives[0].dependencies = ["I99"]
    bad = deterministic_checks(rm, CanvasAnalysis.model_validate(res["canvas"]), PlannerOutput.model_validate(res["plan"]), tmp_pipeline.retriever, case_text)
    assert sum(bad[0].values()) < sum(good[0].values()) and len(bad[1]) > len(good[1]) and bad[0]["measurability"] == 0
