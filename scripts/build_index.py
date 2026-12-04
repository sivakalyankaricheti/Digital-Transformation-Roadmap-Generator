"""Build (or rebuild with --force) the persistent hybrid index from data/corpus."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dtroadmap.config import CORPUS_DIR, STORE_DIR, Settings
from dtroadmap.vector_store.store import ensure_index

ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
_, info = ensure_index(CORPUS_DIR, STORE_DIR, Settings(), force=a.force)
print(info)
