"""Optimisation benchmark: baseline (everything on the strong model, no cache) vs. the optimised system, cache re-run, and depth modes.
All costs/energy are estimates (see config.py); in mock mode token counts are estimated, so run with a Gemini key for the final numbers."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dtroadmap.config import EXAMPLES_DIR, STORE_DIR, Settings
from dtroadmap.pipeline import RoadmapPipeline

tmp = Path(tempfile.mkdtemp())
p = RoadmapPipeline(Settings(), store_dir=STORE_DIR, cache_path=tmp / "c.sqlite", runs_dir=tmp / "runs")
rows = []
def row(name, case, **o):
    r = p.run(case, o); s = r["summary"]
    rows.append({"config": name, "case": case_name, "calls": s["llm_calls"], "cache_hits": s["cache_hits"], "tokens": s["tokens_in"] + s["tokens_out"],
                 "cost_usd": round(s["cost_usd"], 4), "energy_wh": round(s["energy_wh"], 3), "context_raw": s["context_tokens_raw"],
                 "context_injected": s["context_tokens_injected"], "score": r["evaluation"]["overall"], "initiatives": len(r["roadmap"]["initiatives"]),
                 "strong_calls": s["by_model"].get("gemini-pro", {}).get("calls", 0)})
    print(rows[-1])
for f in sorted(EXAMPLES_DIR.glob("case_*.txt")):
    case_name, case = f.stem, f.read_text(encoding="utf-8")
    row("A baseline: all calls on strong model, no cache", case, depth="standard", force_model="gemini-pro", use_cache=False)
    row("B routed (balanced), no cache", case, depth="standard", use_cache=False)
    row("C routed, economy profile", case, depth="standard", use_cache=False, routing_profile="economy")
    row("D routed, quality profile", case, depth="standard", use_cache=False, routing_profile="quality")
    row("E routed + cache (cold)", case, depth="standard", use_cache=True)
    row("F routed + cache (warm re-run)", case, depth="standard", use_cache=True)
    for d in ("quick", "standard", "deep"): row(f"G depth={d}", case, depth=d, use_cache=False)
Path("docs/results").mkdir(parents=True, exist_ok=True)
Path("docs/results/benchmark.json").write_text(json.dumps(rows, indent=1))
