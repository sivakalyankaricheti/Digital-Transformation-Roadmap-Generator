"""Backend abstraction for the dashboard: talks to the REST API when it is reachable, otherwise runs the pipeline in-process.

The dashboard therefore works in both deployments:  `streamlit run app/streamlit_app.py`  (embedded)  and with
`uvicorn api.main:app` running in another terminal (set DT_API_URL, default http://localhost:8000).
"""
from __future__ import annotations

import os

import requests


class HttpBackend:
    mode = "api"

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def _req(self, method: str, path: str, **kw):
        r = requests.request(method, self.url + path, timeout=900, **kw)
        if not r.ok:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:  # noqa: BLE001
                detail = r.text
            raise RuntimeError(f"API {r.status_code}: {detail}")
        return r.json()

    def info(self): return self._req("GET", "/pipeline-info")
    def analyze(self, case, options): return self._req("POST", "/analyze", json={"case": case, "options": options})
    def generate(self, run_id): return self._req("POST", "/generate-roadmap", json={"run_id": run_id})
    def runs(self): return self._req("GET", "/runs")
    def load_run(self, run_id): return self._req("GET", f"/runs/{run_id}")
    def retrieve(self, query, k=5, frameworks=None): return self._req("POST", "/retrieve", json={"query": query, "k": k, "frameworks": frameworks})["hits"]
    def clear_cache(self): return self._req("DELETE", "/cache")


class EmbeddedBackend:
    mode = "embedded"

    def __init__(self):
        from dtroadmap.pipeline import RoadmapPipeline

        self.p = RoadmapPipeline()

    def info(self): return self.p.info()
    def analyze(self, case, options): return self.p.analyze(case, options)
    def generate(self, run_id): return self.p.generate_roadmap(run_id)
    def runs(self): return self.p.list_runs()
    def load_run(self, run_id): return self.p.load_run(run_id)
    def retrieve(self, query, k=5, frameworks=None): return [h.to_dict() for h in self.p.retriever.search(query, k, frameworks)]
    def clear_cache(self): return {"cleared_entries": self.p.cache.clear()}


def make_backend():
    url = os.getenv("DT_API_URL", "http://localhost:8000")
    try:
        if requests.get(url + "/health", timeout=1.0).ok:
            return HttpBackend(url)
    except Exception:  # noqa: BLE001
        pass
    return EmbeddedBackend()
