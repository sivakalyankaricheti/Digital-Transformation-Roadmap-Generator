"""FR2 / optimisation #3-#4 - persistent hybrid index (FAISS dense + TF-IDF lexical).

The corpus is loaded, cleaned, chunked, vectorised and indexed ONCE. The result is saved to `data/vector_store/`
together with a manifest holding a corpus fingerprint. Every later start simply reloads the files; a rebuild only
happens when the corpus, the chunking parameters or the embedder changed.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..chunking_embeddings.chunker import Chunk, chunk_corpus
from ..chunking_embeddings.embedders import Embedder, build_embedder, load_embedder
from ..config import Settings
from ..data_ingestion.loader import corpus_fingerprint, load_corpus
from ..utils.helpers import get_logger

log = get_logger("vector_store")


class HybridIndex:
    """Dense (FAISS inner-product) + lexical (TF-IDF cosine) search over the same chunks."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, faiss_index, lex_vec: TfidfVectorizer, lex_mat):
        self.chunks = chunks
        self.embedder = embedder
        self.faiss = faiss_index
        self.lex_vec = lex_vec
        self.lex_mat = lex_mat

    # ---- build / persist -------------------------------------------------------------
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "HybridIndex":
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        vecs = embedder.encode(texts)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        lex_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
        lex_mat = lex_vec.fit_transform(texts)
        return cls(chunks, embedder, index, lex_vec, lex_mat)

    def save(self, directory: Path, manifest: dict) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "chunks.jsonl").write_text("\n".join(json.dumps(c.to_dict()) for c in self.chunks), encoding="utf-8")
        faiss.write_index(self.faiss, str(directory / "faiss.index"))
        joblib.dump({"vec": self.lex_vec, "mat": self.lex_mat}, directory / "lexical.joblib")
        self.embedder.save(directory)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "HybridIndex":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(json.loads(l)) for l in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l]
        lex = joblib.load(directory / "lexical.joblib")
        return cls(chunks, load_embedder(manifest["embedder"], directory), faiss.read_index(str(directory / "faiss.index")),
                   lex["vec"], lex["mat"])

    # ---- search ----------------------------------------------------------------------
    def dense_search(self, query: str, n: int) -> list[tuple[int, float]]:
        q = self.embedder.encode([query])
        scores, ids = self.faiss.search(q, min(n, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def lexical_search(self, query: str, n: int) -> list[tuple[int, float]]:
        q = self.lex_vec.transform([query])
        scores = (self.lex_mat @ q.T).toarray().ravel()
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


@dataclass
class IndexInfo:
    loaded_from_disk: bool
    n_chunks: int
    n_documents: int
    seconds: float
    embedder: str
    fingerprint: str


def ensure_index(corpus_dir: Path, store_dir: Path, settings: Settings, force: bool = False) -> tuple[HybridIndex, IndexInfo]:
    """Load the persisted index if it matches the corpus + parameters, otherwise build and save it."""
    t0 = time.perf_counter()
    fp = corpus_fingerprint(corpus_dir)
    params = {"fingerprint": fp, "chunk_words": settings.chunk_words, "overlap_words": settings.overlap_words,
              "embedder": settings.embedder}
    manifest_path = Path(store_dir) / "manifest.json"
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(manifest.get(k) == v for k, v in params.items()):
            index = HybridIndex.load(store_dir)
            info = IndexInfo(True, len(index.chunks), manifest["n_documents"], time.perf_counter() - t0, settings.embedder, fp)
            log.info("Index reloaded from disk: %d chunks in %.3fs", info.n_chunks, info.seconds)
            return index, info

    docs = load_corpus(corpus_dir)
    chunks = chunk_corpus(docs, settings.chunk_words, settings.overlap_words)
    index = HybridIndex.build(chunks, build_embedder(settings.embedder))
    index.save(store_dir, {**params, "n_chunks": len(chunks), "n_documents": len(docs), "built_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    info = IndexInfo(False, len(chunks), len(docs), time.perf_counter() - t0, settings.embedder, fp)
    log.info("Index built: %d chunks from %d documents in %.2fs", info.n_chunks, info.n_documents, info.seconds)
    return index, info
