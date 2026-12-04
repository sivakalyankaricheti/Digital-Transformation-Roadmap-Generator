"""CLI demo: python scripts/run_demo.py [case.txt|case.pdf] [--depth quick|standard|deep] [--profile ...]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dtroadmap.config import EXAMPLES_DIR
from dtroadmap.data_ingestion.loader import load_business_document
from dtroadmap.export import to_markdown
from dtroadmap.pipeline import RoadmapPipeline

ap = argparse.ArgumentParser()
ap.add_argument("case", nargs="?", default=str(EXAMPLES_DIR / "Alexandras_Bikeshop_case.md"),
                help="business case as plain text, Markdown, or PDF; PDFs are treated as input, not indexed corpus")
ap.add_argument("--depth", default="auto"); ap.add_argument("--profile", default="balanced")
ap.add_argument("--force-model", default=None); ap.add_argument("--no-cache", action="store_true")
ap.add_argument("--out", default=None, help="write the Markdown report here")
a = ap.parse_args()
case_path = Path(a.case)
case = load_business_document(case_path, case_path.name)
res = RoadmapPipeline().run(case, {"depth": a.depth, "routing_profile": a.profile, "force_model": a.force_model,
                                   "use_cache": not a.no_cache},
                            progress=lambda stage, message: print(f"· {stage}: {message}"))
md = to_markdown(res)
if a.out: Path(a.out).write_text(md, encoding="utf-8")
s = res["summary"]
print(f"\nrun {res['run_id']} depth={res['depth']} score={res['evaluation']['overall']} initiatives={len(res['roadmap']['initiatives'])}")
print(f"calls={s['llm_calls']} cache_hits={s['cache_hits']} cost=${s['cost_usd']:.4f} (all-strong ${s['all_strong_cost_usd']:.4f}, saved {s['cost_saving_pct']}%) simulated={s['simulated']}")
for t in res["trace"]: print(f"  {t['stage']:<18} -> {t['model']:<13} {'cache' if t['cache_hit'] else ''}")
