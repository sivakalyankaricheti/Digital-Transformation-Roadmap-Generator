"""Quantitative retrieval evaluation: hit@k and MRR for dense (FAISS), lexical (TF-IDF) and hybrid (RRF) retrieval.

A passage is relevant to a query if it comes from the expected framework AND contains at least one gold phrase.
The labelled set is small and hand-written (30 queries): it demonstrates the method, it is not a benchmark.
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dtroadmap.config import CORPUS_DIR, STORE_DIR, Settings
from dtroadmap.retrieval.retriever import Retriever
from dtroadmap.vector_store.store import ensure_index

Q = [  # (query, framework, gold phrases)
 ("why do companies need to digitally transform", "imd_wade", ["why", "driver", "disrupt"]),
 ("which categories make up the digitization piano", "imd_wade", ["piano", "business model", "engagement model"]),
 ("what should be transformed first in the organisation", "imd_wade", ["what", "priorit"]),
 ("how to organise the transformation journey", "imd_wade", ["how", "journey", "approach"]),
 ("digital business model change and new offerings", "imd_wade", ["business model", "offering"]),
 ("role of people and skills in digital transformation", "imd_wade", ["people", "skills", "talent"]),
 ("digital leadership and culture action field", "canvas_peter", ["leadership", "culture"]),
 ("customer centricity customer journey", "canvas_peter", ["customer"]),
 ("cloud and data platform action field", "canvas_peter", ["cloud", "data"]),
 ("process engineering and automation", "canvas_peter", ["process"]),
 ("digital marketing channels", "canvas_peter", ["marketing"]),
 ("new technologies such as AI and IoT", "canvas_peter", ["technolog", "artificial", "iot"]),
 ("digital business development new revenue", "canvas_peter", ["business development", "revenue"]),
 ("how to select quick wins", "canvas_peter", ["quick win"]),
 ("steps to apply the canvas and build the roadmap", "canvas_peter", ["step", "roadmap"]),
 ("define milestones and progress indicators", "canvas_peter", ["milestone", "indicator"]),
 ("who is responsible and what budget", "canvas_peter", ["responsib", "budget", "owner"]),
 ("purpose of the digital transformation canvas", "elia_canvas", ["purpose"]),
 ("five operational pillars process people platform partners project", "elia_canvas", ["pillar", "platform", "partners"]),
 ("value dimensions product performance planet", "elia_canvas", ["planet", "performance", "sustainab"]),
 ("privacy and protection pitfalls", "elia_canvas", ["privacy", "protection"]),
 ("sustainability and environmental impact", "elia_canvas", ["planet", "sustainab", "environment"]),
 ("partners and ecosystem collaboration", "elia_canvas", ["partner", "ecosystem"]),
 ("project management and governance of transformation", "elia_canvas", ["project", "governance"]),
 ("data protection customer data regulation", "elia_canvas", ["privacy", "data protection", "gdpr"]),
 ("measuring performance of digital initiatives", "elia_canvas", ["performance", "measure", "kpi"]),
 ("legacy systems and IT capability", "imd_wade", ["it ", "legacy", "capabilit"]),
 ("organisational structure for digital", "imd_wade", ["structure", "organi"]),
 ("engagement model with customers", "imd_wade", ["engagement", "customer"]),
 ("market transformation vision statement", "canvas_peter", ["vision", "strategy"]),
]
K = 5
s = Settings(); index, info = ensure_index(CORPUS_DIR, STORE_DIR, s)
ret = Retriever(index, None)
def relevant(chunk, fw, gold): t = chunk.text.lower(); return chunk.framework == fw and any(g in t for g in gold)
def rank_lists(q):
    d = [i for i, _ in index.dense_search(q, 30)]; l = [i for i, _ in index.lexical_search(q, 30)]
    byid = {c.chunk_id: n for n, c in enumerate(index.chunks)}
    h = [byid[x.chunk.chunk_id] for x in ret.search(q, 30, tag_boost=0.0)]
    return {"dense": d, "lexical": l, "hybrid": h}
res = {m: {"hit@1": 0, "hit@3": 0, "hit@5": 0, "mrr": 0.0} for m in ("dense", "lexical", "hybrid")}
for q, fw, gold in Q:
    for m, ids in rank_lists(q).items():
        rr = next((n + 1 for n, i in enumerate(ids[:K]) if relevant(index.chunks[i], fw, gold)), None)
        for k in (1, 3, 5): res[m][f"hit@{k}"] += bool(rr and rr <= k)
        res[m]["mrr"] += 1 / rr if rr else 0
n = len(Q)
for m in res: res[m] = {k: round(v / n, 3) for k, v in res[m].items()}
out = {"n_queries": n, "k": K, "embedder": info.embedder if hasattr(info, "embedder") else s.embedder, "results": res}
print(json.dumps(out, indent=1)); Path("docs/results").mkdir(parents=True, exist_ok=True)
Path("docs/results/retrieval_eval.json").write_text(json.dumps(out, indent=1))
