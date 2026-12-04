"""FR2 - embedding back-ends (pluggable).

* `lsa`   (default): TF-IDF + truncated SVD (Latent Semantic Analysis). 100 % local, no download, no API credit,
                      deterministic. Good enough for a ~100-chunk technical corpus and the right choice when
                      the free-tier LLM quota must be preserved for generation.
* `gemini`          : Gemini embedding API (better semantic recall, costs API calls once at index build time).
* `st`              : sentence-transformers (local neural embeddings, needs a model download).

All embedders expose the same interface so the vector store and the retriever do not care which one is used.
Vectors are L2-normalised, so inner product == cosine similarity.
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class Embedder:
    name = "base"
    dim = 0

    def fit(self, texts: list[str]) -> "Embedder":
        return self

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        pass

    @classmethod
    def load(cls, directory: Path) -> "Embedder":
        return cls()


class LsaEmbedder(Embedder):
    name = "lsa"

    def __init__(self, n_components: int = 128):
        self.n_components = n_components
        self.vectorizer = None
        self.svd = None

    def fit(self, texts: list[str]) -> "LsaEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english", min_df=1, max_features=40000)
        matrix = self.vectorizer.fit_transform(texts)
        k = max(2, min(self.n_components, matrix.shape[0] - 1, matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=42).fit(matrix)
        self.dim = k
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _l2(self.svd.transform(self.vectorizer.transform(texts)))

    def save(self, directory: Path) -> None:
        joblib.dump({"vectorizer": self.vectorizer, "svd": self.svd, "dim": self.dim}, Path(directory) / "embedder_lsa.joblib")

    @classmethod
    def load(cls, directory: Path) -> "LsaEmbedder":
        blob = joblib.load(Path(directory) / "embedder_lsa.joblib")
        e = cls()
        e.vectorizer, e.svd, e.dim = blob["vectorizer"], blob["svd"], blob["dim"]
        return e


class GeminiEmbedder(Embedder):
    """Gemini embeddings. Index-time cost only: chunks are embedded once, queries one call each (cached)."""

    name = "gemini"

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self._client = None

    def _c(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return self._client

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), 50):
            res = self._c().models.embed_content(model=self.model, contents=texts[i : i + 50])
            vecs.extend(e.values for e in res.embeddings)
        arr = _l2(np.array(vecs))
        self.dim = arr.shape[1]
        return arr


class SentenceTransformerEmbedder(Embedder):
    name = "st"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return _l2(self.model.encode(texts, show_progress_bar=False))


def build_embedder(kind: str) -> Embedder:
    kind = (kind or "lsa").lower()
    if kind == "lsa":
        return LsaEmbedder()
    if kind == "gemini":
        return GeminiEmbedder()
    if kind in {"st", "sentence-transformers"}:
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unknown embedder '{kind}' (use lsa | gemini | st)")


def load_embedder(kind: str, directory: Path) -> Embedder:
    if kind == "lsa":
        return LsaEmbedder.load(directory)
    return build_embedder(kind)
