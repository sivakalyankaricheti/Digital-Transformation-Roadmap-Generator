import os, sys
from pathlib import Path
os.environ["DT_LLM_MODE"] = "mock"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from dtroadmap.config import EXAMPLES_DIR, Settings
from dtroadmap.pipeline import RoadmapPipeline

@pytest.fixture(scope="session")
def tmp_pipeline(tmp_path_factory):
    d = tmp_path_factory.mktemp("dt")
    s = Settings(llm_mode="mock")
    return RoadmapPipeline(s, store_dir=d / "store", cache_path=d / "cache.sqlite", runs_dir=d / "runs")

@pytest.fixture(scope="session")
def case_text():
    return (EXAMPLES_DIR / "case_bikeshop.txt").read_text(encoding="utf-8")
