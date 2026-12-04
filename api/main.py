"""FR9/FR10 - REST API (FastAPI).

Run:  uvicorn api.main:app --reload --port 8000        Docs: http://localhost:8000/docs

Endpoints
  GET  /health            liveness + index / model status
  GET  /pipeline-info     agents, models, settings
  GET  /model-info        model registry with prices, quality priors and live/simulated mode
  POST /analyze           retrieval + planner + canvas + strategy      -> partial result with run_id
  POST /generate-roadmap  continue a run: roadmap + evaluation         -> full result
  POST /run               analyze + generate in one call
  POST /retrieve          debug: hybrid retrieval for a query
  GET  /runs, /runs/{id}  history of saved runs
  GET  /cache-stats, DELETE /cache
"""
from __future__ import annotations

import threading
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from dtroadmap import __version__
from dtroadmap.config import get_models
from dtroadmap.export import roadmap_csv, to_markdown
from dtroadmap.pipeline import RoadmapPipeline
from dtroadmap.utils.helpers import get_logger

log = get_logger("api")
app = FastAPI(title="DT Roadmap RAG API", version=__version__,
              description="Multi-agent, multi-LLM RAG system that generates digital-transformation roadmaps.")

_pipeline: Optional[RoadmapPipeline] = None
_lock = threading.Lock()  # one pipeline run at a time (the gateway keeps per-run routing/trace state)


def pipeline() -> RoadmapPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RoadmapPipeline()
    return _pipeline


class Options(BaseModel):
    depth: Literal["auto", "quick", "standard", "deep"] = "auto"
    routing_profile: Literal["economy", "balanced", "quality"] = "balanced"
    use_cache: bool = True
    force_model: Optional[Literal["gemini-flash", "gemini-pro", "llama-local"]] = None
    horizon_quarters: int = Field(12, ge=4, le=16)


class CaseRequest(BaseModel):
    case: str = Field(..., min_length=1, description="Business case: free text (company, context, objectives, constraints)")
    options: Options = Field(default_factory=Options)


class GenerateRequest(BaseModel):
    run_id: str


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2)
    k: int = Field(5, ge=1, le=15)
    frameworks: Optional[list[Literal["imd_wade", "canvas_peter", "elia_canvas"]]] = None


@app.exception_handler(ValueError)
async def _value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"error": "invalid_input", "detail": str(exc)})


@app.exception_handler(KeyError)
async def _key_error(_: Request, exc: KeyError):
    return JSONResponse(status_code=404, content={"error": "not_found", "detail": str(exc).strip("'\"")})


@app.exception_handler(RuntimeError)
async def _runtime_error(_: Request, exc: RuntimeError):
    log.error("pipeline failure: %s", exc)
    return JSONResponse(status_code=502, content={"error": "llm_unavailable", "detail": str(exc)})


@app.get("/health")
def health():
    p = pipeline()
    return {"status": "ok", "version": __version__, "index_loaded": True, "chunks": p.index_info.n_chunks,
            "documents": p.index_info.n_documents, "models": {k: v["mode"] for k, v in p.gateway.status().items()}}


@app.get("/pipeline-info")
def pipeline_info():
    return pipeline().info()


@app.get("/model-info")
def model_info():
    status = pipeline().gateway.status()
    return {k: {**m.__dict__, "mode": status[k]["mode"]} for k, m in get_models().items()}


@app.post("/analyze")
def analyze(req: CaseRequest):
    with _lock:
        return pipeline().analyze(req.case, req.options.model_dump())


@app.post("/generate-roadmap")
def generate(req: GenerateRequest):
    with _lock:
        return pipeline().generate_roadmap(req.run_id)


@app.post("/run")
def run(req: CaseRequest):
    with _lock:
        return pipeline().run(req.case, req.options.model_dump())


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    hits = pipeline().retriever.search(req.query, k=req.k, frameworks=req.frameworks)
    return {"query": req.query, "hits": [h.to_dict() for h in hits]}


@app.get("/runs")
def runs():
    return pipeline().list_runs()


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    return pipeline().load_run(run_id)


@app.get("/runs/{run_id}/export")
def export_run(run_id: str, fmt: Literal["markdown", "csv", "json"] = "markdown"):
    res = pipeline().load_run(run_id)
    if fmt == "json":
        return res
    return {"format": fmt, "content": to_markdown(res) if fmt == "markdown" else roadmap_csv(res)}


@app.get("/cache-stats")
def cache_stats():
    return pipeline().cache.snapshot()


@app.delete("/cache")
def clear_cache():
    return {"cleared_entries": pipeline().cache.clear()}
