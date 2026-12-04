"""FR3 - hybrid retrieval and context-pack construction.

Pipeline for one query:
  dense top-N (FAISS)  +  lexical top-N (TF-IDF)  ->  Reciprocal Rank Fusion  ->  framework / tag filter & boost
  ->  near-duplicate removal  ->  top-k hits  ->  `build_context` (hard token budget).

Why hybrid? Dense vectors capture paraphrases ("customer orientation" ~ "customer centricity"); the lexical channel
keeps exact framework vocabulary ("Process Engineering", "digitization piano") that must not be diluted.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..cache.store import ResultCache
from ..chunking_embeddings.chunker import Chunk
from ..utils.helpers import estimate_tokens, sha, words
from ..vector_store.store import HybridIndex


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None

    def to_dict(self) -> dict:
        c = self.chunk
        return {"chunk_id": c.chunk_id, "citation": c.citation, "framework": c.framework, "page": c.page,
                "section": c.section, "tags": c.tags, "score": round(self.score, 4), "text": c.text}


class Retriever:
    def __init__(self, index: HybridIndex, cache: ResultCache | None = None, rrf_k: int = 60, pool: int = 30):
        self.index = index
        self.cache = cache
        self.rrf_k = rrf_k
        self.pool = pool
        self._by_id = {c.chunk_id: c for c in index.chunks}

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def search(self, query: str, k: int = 5, frameworks: list[str] | None = None, tags: list[str] | None = None,
               tag_boost: float = 0.25) -> list[Hit]:
        key = "ret:" + sha(query, k, sorted(frameworks or []), sorted(tags or []), self.index.embedder.name, len(self.index.chunks))
        if self.cache:
            cached = self.cache.get(key)
            if cached is not None:
                return [Hit(self._by_id[h["id"]], h["score"], h.get("d"), h.get("l")) for h in cached if h["id"] in self._by_id]

        dense = self.index.dense_search(query, self.pool)
        lexical = self.index.lexical_search(query, self.pool)
        fused: dict[int, Hit] = {}
        for rank, (i, _s) in enumerate(dense):
            h = fused.setdefault(i, Hit(self.index.chunks[i], 0.0))
            h.dense_rank = rank + 1
            h.score += 1.0 / (self.rrf_k + rank + 1)
        for rank, (i, _s) in enumerate(lexical):
            h = fused.setdefault(i, Hit(self.index.chunks[i], 0.0))
            h.lexical_rank = rank + 1
            h.score += 1.0 / (self.rrf_k + rank + 1)

        hits = list(fused.values())
        if frameworks:
            hits = [h for h in hits if h.chunk.framework in frameworks]
        if tags:
            for h in hits:
                if set(tags) & set(h.chunk.tags):
                    h.score *= 1.0 + tag_boost
        hits.sort(key=lambda h: -h.score)

        selected: list[Hit] = []
        for h in hits:  # drop near-duplicates created by chunk overlap
            wset = set(words(h.chunk.text))
            if any(len(wset & set(words(s.chunk.text))) / max(1, len(wset | set(words(s.chunk.text)))) > 0.6 for s in selected):
                continue
            selected.append(h)
            if len(selected) == k:
                break

        if self.cache:
            self.cache.put(key, [{"id": h.chunk.chunk_id, "score": h.score, "d": h.dense_rank, "l": h.lexical_rank} for h in selected],
                           kind="retrieval")
        return selected


def build_context(hits: list[Hit], token_budget: int) -> tuple[str, list[Hit]]:
    """Format hits as `[C:id | citation, p.N] text` and stop when the token budget is exhausted.

    Returns the context string and the hits that actually fit (so citations stay truthful).
    """
    parts, used, kept = [], 0, []
    for h in hits:
        c = h.chunk
        block = f"[{c.chunk_id} | {c.citation}, p.{c.page}] {c.text}"
        cost = estimate_tokens(block)
        if used + cost > token_budget and kept:
            break
        if used + cost > token_budget:  # first hit alone too long: truncate rather than inject nothing
            block = block[: token_budget * 4]
            cost = token_budget
        parts.append(block)
        kept.append(h)
        used += cost
    return "\n\n".join(parts), kept
