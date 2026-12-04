"""FR2 - loading and cleaning the documentary corpus (and the business input document).

The corpus is the *knowledge base* (three framework documents). The business document is the *input case*
and is deliberately NOT indexed: the brief states that the generated roadmap must be a reasoned production,
not an imitation of the input document.
"""
from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..utils.helpers import sha

# Registry: filename fragment -> metadata. Unknown files are still ingested (framework "other").
DOC_REGISTRY = [
    ("Digital-Business-Transformation", dict(doc_id="wade2015", framework="imd_wade", citation="Wade (2015)",
                                             title="Digital Business Transformation: A Conceptual Framework (IMD/Cisco)")),
    ("Marc-Peter", dict(doc_id="peter2018", framework="canvas_peter", citation="Peter (2018)",
                        title="Digital Transformation Canvas: The 7 Action Fields")),
    ("The-Digital-Transformation-Canvas", dict(doc_id="elia2024", framework="elia_canvas", citation="Elia et al. (2024)",
                                               title="The digital transformation canvas: a conceptual framework (Business Horizons)")),
]

FRAMEWORK_LABELS = {
    "imd_wade": "IMD/Cisco Why-What-How (Wade, 2015)",
    "canvas_peter": "Digital Transformation Canvas, 7 action fields (Peter, 2018)",
    "elia_canvas": "Strategic & operational canvas (Elia et al., 2024)",
    "other": "Other",
}


@dataclass
class Document:
    doc_id: str
    title: str
    citation: str
    framework: str
    path: str
    pages: list[str]  # cleaned text, one entry per page

    @property
    def n_words(self) -> int:
        return sum(len(p.split()) for p in self.pages)


def _clean_pages(raw_pages: list[str]) -> list[str]:
    """Remove running headers/footers (lines repeated on many pages), page numbers and hyphenation."""
    line_pages: Counter[str] = Counter()
    for page in raw_pages:
        for ln in {l.strip() for l in page.splitlines() if 3 < len(l.strip()) < 110}:
            line_pages[ln] += 1
    threshold = max(4, len(raw_pages) // 3)
    repeated = {ln for ln, c in line_pages.items() if c >= threshold}

    cleaned = []
    for page in raw_pages:
        lines = [re.sub(r"[ \t]+", " ", l).strip() for l in page.splitlines()]
        lines = [l for l in lines if l not in repeated and not re.fullmatch(r"(page )?\d{1,3}", l, flags=re.I)]
        text = "\n".join(lines)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate across line breaks
        paragraphs = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
        cleaned.append("\n\n".join(p for p in paragraphs if p))
    return cleaned


def _read_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def _meta_for(path: Path) -> dict:
    for fragment, meta in DOC_REGISTRY:
        if fragment in path.name:
            return dict(meta)
    return dict(doc_id=sha(path.stem, n=8), framework="other", citation=path.stem, title=path.stem)


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load every .txt / .pdf of the corpus folder (a .txt next to a .pdf of the same name wins)."""
    corpus_dir = Path(corpus_dir)
    files: dict[str, Path] = {}
    for p in sorted(corpus_dir.glob("*")):
        if p.suffix.lower() in {".txt", ".pdf", ".md"}:
            if p.stem not in files or p.suffix.lower() != ".pdf":
                files[p.stem] = p
    if not files:
        raise FileNotFoundError(f"No corpus documents found in {corpus_dir}")
    docs = []
    for path in files.values():
        raw = path.read_text(encoding="utf-8", errors="ignore").split("\f") if path.suffix != ".pdf" else _read_pdf_pages(path)
        pages = _clean_pages(raw)  # keep blank pages so chunk page numbers match the PDF
        meta = _meta_for(path)
        docs.append(Document(path=str(path), pages=pages, **meta))
    return docs


def corpus_fingerprint(corpus_dir: Path) -> str:
    """Hash of the corpus files: lets the vector store know when a rebuild is really necessary."""
    parts = []
    for p in sorted(Path(corpus_dir).glob("*")):
        if p.suffix.lower() in {".txt", ".md"}:
            parts.append((p.name, p.stat().st_size, sha(p.read_bytes(), n=12)))
    return sha(*parts, n=20)


def load_business_document(data: bytes | str | Path, filename: str = "case.txt") -> str:
    """Read a business case from free text, a .txt/.md file or a PDF (bytes, path or str)."""
    if isinstance(data, str) and not Path(data).exists():
        return data.strip()
    if isinstance(data, (str, Path)):
        path = Path(data)
        filename, data = path.name, path.read_bytes()
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        # Layout mode keeps table columns in their visual positions instead of
        # interleaving them in PDF object order. The supplied Alexandra PDF
        # also contains a blank template page and a generic instruction page;
        # only pages 3–7 contain the actual SME case and its initiatives.
        pages = reader.pages
        if "alexandra" in filename.lower() and "bikeshop" in filename.lower() and len(pages) >= 7:
            pages = pages[2:7]
        return "\n\n".join((p.extract_text(extraction_mode="layout") or "") for p in pages).strip()
    return data.decode("utf-8", errors="ignore").strip()
