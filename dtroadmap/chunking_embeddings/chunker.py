"""FR2 - structure-aware chunking.

Design choices (justified in the report):
* ~200 words per chunk with ~40 words of overlap: small enough to keep a single idea per passage (so only
  genuinely useful context is injected into prompts), large enough to keep a canvas question list intact.
* Chunking is sentence-based (never cuts a sentence) and page-aware (page number kept for citations).
* Every chunk carries metadata: document, framework, citation, page, nearest heading and *topic tags*
  (Why/What/How, the 7 canvas action fields, Elia's 4 categories). Tags enable framework-aware retrieval.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from ..data_ingestion.loader import Document

# Topic lexicons used for tagging. A tag is attached when at least `MIN_HITS` distinct cues appear.
TAG_CUES: dict[str, list[str]] = {
    "why": ["why transform", "motivat", "disruption", "customer expectation", "competit", "pressure"],
    "what": ["what to transform", "digitization piano", "business model", "engagement model", "prioriti"],
    "how": ["how to transform", "agility", "execution", "hyperawareness", "fast execution", "roadmap"],
    "customer_centricity": ["customer centricity", "customer satisfaction", "customer needs", "personas", "customer journey", "segments"],
    "new_technologies": ["new technologies", "internet of things", "industry 4.0", "apps", "technology roadmap", "it security"],
    "cloud_data": ["cloud and data", "smart data", "cloud", "data-driven", "it infrastructure", "existing data"],
    "digital_business_development": ["digital business development", "business model", "value chain", "new platforms", "cooperation"],
    "process_engineering": ["process engineering", "processes", "automate", "digitise", "process map", "streamlined"],
    "leadership_culture": ["digital leadership", "culture", "employees", "management principles", "skills", "change process"],
    "digital_marketing": ["digital marketing", "social media", "crm", "e-commerce", "content marketing", "marketing automation"],
    "purpose": ["purpose", "strategic purpose", "mission", "vision"],
    "operational_pillars": ["people", "platform", "partners", "project", "operational pillars"],
    "value": ["product", "performance", "planet", "value creation", "created value"],
    "pitfalls": ["protection", "privacy", "pitfall", "risk", "security", "gdpr"],
    "roadmap": ["roadmap", "implementation", "milestone", "quick win", "project scope", "subprojects"],
}
MIN_HITS = 2

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(●-])")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    citation: str
    framework: str
    page: int
    section: str
    text: str
    tags: list[str] = field(default_factory=list)

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def tag_text(text: str) -> list[str]:
    low = text.lower()
    return [tag for tag, cues in TAG_CUES.items() if sum(c in low for c in cues) >= MIN_HITS]


def _looks_like_heading(par: str) -> bool:
    w = par.split()
    return 1 <= len(w) <= 12 and not par.rstrip().endswith((".", ",", ";")) and par[:1].isupper()


def _sentences(par: str) -> list[str]:
    # Bullet lists (canvas questions) are kept as separate "sentences" so a question is never split.
    parts = []
    for line in par.split("\n"):
        parts.extend(s.strip() for s in _SENT.split(line) if s.strip())
    return parts


def chunk_document(doc: Document, target_words: int = 200, overlap_words: int = 40, min_words: int = 25) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = doc.title
    counter = 0

    def emit(sents: list[str], page: int) -> None:
        nonlocal counter
        text = " ".join(sents).strip()
        if len(text.split()) < min_words:
            return
        counter += 1
        chunks.append(Chunk(chunk_id=f"{doc.doc_id}:{counter:03d}", doc_id=doc.doc_id, citation=doc.citation,
                            framework=doc.framework, page=page, section=section, text=text, tags=tag_text(text)))

    for page_no, page in enumerate(doc.pages, start=1):
        buf: list[str] = []
        size = 0
        for par in [p for p in page.split("\n\n") if p.strip()]:
            if _looks_like_heading(par):
                section = par.strip()
            # A self-contained card (one canvas action field / one how-to step) is its own chunk.
            if re.match(r"(Action field \d|Steps? \d)", par):
                if buf:
                    emit(buf, page_no)
                buf, size = [], 0
                section = par.split("\n")[0].strip()
            for sent in _sentences(par):
                n = len(sent.split())
                if size + n > target_words and buf:
                    emit(buf, page_no)
                    # carry the tail of the previous chunk as overlap (keeps context across the boundary)
                    tail, tail_n = [], 0
                    for s in reversed(buf):
                        if tail_n >= overlap_words:
                            break
                        tail.insert(0, s)
                        tail_n += len(s.split())
                    buf, size = tail, tail_n
                buf.append(sent)
                size += n
        if buf:
            emit(buf, page_no)
    return chunks


def chunk_corpus(docs: list[Document], target_words: int = 200, overlap_words: int = 40) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, target_words, overlap_words))
    return out
