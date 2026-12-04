# DT Roadmap RAG — Multi-Agent, Multi-LLM RAG for Digital-Transformation Roadmaps

Given a business case, the system retrieves from three transformation frameworks (IMD/Cisco *Why–What–How*, Peter's *Digital
Transformation Canvas*, Elia et al.'s *Business Horizons* canvas), runs a pipeline of specialised agents, routes every LLM call to the
cheapest *adequate* model (Gemini Flash / Gemini Pro / local Llama via Ollama), and returns an evaluated, grounded roadmap.

The supplied Alexandra's Bikeshop roadmap PDF is an **input case**, not part of the indexed knowledge base. The three framework
documents are the reference corpus. This separation lets the system analyze the example without retrieving or copying its existing
initiatives as if they were general guidance.

## Quick start
```bash
pip install -r requirements.txt
cp .env.example .env            # add GEMINI_API_KEY for live runs; optional: `ollama pull llama3.2`
python scripts/build_index.py   # optional - the index is built/reloaded automatically
python scripts/run_demo.py --depth standard --out roadmap.md
# The default example is the supplied PDF business case. Text/Markdown/PDF inputs are also accepted:
python scripts/run_demo.py examples/case_manufacturer.txt --depth standard --out manufacturer_roadmap.md
uvicorn api.main:app --port 8000        # REST API, docs at /docs
streamlit run app/streamlit_app.py      # dashboard (uses the API if running, otherwise in-process)
pytest -q                               # 13 tests, offline
```
The default Bikeshop demo uses `examples/Alexandras_Bikeshop_case.md`, a readable transcription of the supplied PDF's case pages (3–7). The PDF itself has multi-column initiative tables; the normalized text keeps owners, milestones, costs and dependencies readable to the pipeline. Upload the original PDF to exercise PDF ingestion, and review its extracted text before relying on generated results.

**Offline simulation.** With no key / no Ollama each model is replaced by a rule-based simulator (badge `SIMULATED` everywhere). Structure,
routing, caching, retrieval and cost accounting are real; the *text quality* is not. Set `GEMINI_API_KEY` (and start Ollama) for live
results, then re-run `scripts/benchmark_optimization.py` and `scripts/evaluate_retrieval.py` to refresh `docs/results/`.

## Architecture
```
case -> Retrieval(Why/What/How) -> Planner -> Retrieval packs (+ local-LLM condensation) -> Canvas analysis -> Strategist
     -> Roadmap draft (Flash) -> refine (Pro) -> Evaluator (rules + LLM critique) -> one revision if needed -> result + trace
```
| Folder | Role |
|---|---|
| `data_ingestion`, `chunking_embeddings`, `vector_store`, `retrieval` | corpus loading, structure-aware chunking, FAISS + TF-IDF hybrid index (persistent, fingerprinted), RRF retrieval, token-budgeted context packs |
| `agents` | Planner, Framework/Retrieval, Canvas Analysis, Strategist, Roadmap Generator, Evaluator |
| `routing` | explicit router: required quality = base(kind) + 2·complexity + criticality bump; cheapest eligible model; local-only, budget guard, fallback chain |
| `llm_clients` | Gemini, Ollama, simulator, gateway (routing, cache, JSON validation + repair, fallback, trace) |
| `cache` | SQLite result cache | `api` | FastAPI | `app` | Streamlit dashboard |

## Optimisations implemented (measured in `docs/results/benchmark.json`)
persistent vector index · SQLite LLM/retrieval cache · context budget + local condensation · shared prompt templates · conditional execution
(quick / standard / deep) · two-stage generation (cheap draft, strong refinement) · token / cost / energy accounting vs an all-strong baseline.

## Known limitations
* Simulator results are not evidence of LLM quality; token counts in simulation are estimates (len/4). Prices are indicative list prices.
* Energy per 1k tokens (0.10 / 0.40 / 0.30 Wh) are *planning assumptions* for comparing strategies, not measurements.
* Retrieval is evaluated on a small hand-labelled set (30 queries) with lenient gold phrases; dense (LSA) and lexical signals are correlated.
* PDF extraction of the Elia paper leaves minor artefacts (dash glyphs).
