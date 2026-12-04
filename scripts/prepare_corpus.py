"""Offline corpus preparation (run once, output is committed under data/corpus).

Why this script exists
----------------------
Plain PDF-to-text extraction destroys the structure of two of the reference documents:

* Peter (2018) "Digital Transformation Canvas" is a 7-column A3 poster. Reading it line by line
  interleaves the seven action fields, so a retriever would return passages that mix
  "Customer Centricity" questions with "Process Engineering" questions.
* Its page 4 ("How-To Guide", 7 steps) is a two-column layout with the same problem.

We therefore extract words with coordinates (`pdftotext -bbox`) and rebuild reading order from the
geometry. The other two documents are normal single-column papers and are extracted in reading order.

Usage:  python scripts/prepare_corpus.py [--corpus data/corpus]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

BULLET = "●"


def _words(pdf: Path, page: int) -> list[tuple[float, float, float, str]]:
    """Return (xMin, yMin, xMax, text) for every word of a page."""
    with tempfile.NamedTemporaryFile(suffix=".html") as tmp:
        subprocess.run(["pdftotext", "-bbox", "-f", str(page), "-l", str(page), str(pdf), tmp.name], check=True)
        raw = Path(tmp.name).read_text(encoding="utf-8")
    raw = re.sub(r"<!DOCTYPE[^>]*>", "", raw).replace('xmlns="http://www.w3.org/1999/xhtml"', "")
    root = ET.fromstring(raw)
    return [(float(w.get("xMin")), float(w.get("yMin")), float(w.get("xMax")), w.text or "") for w in root.iter("word")]


def _lines(words: list[tuple[float, float, float, str]], tol: float = 3.0) -> list[tuple[float, str]]:
    """Group words into visual lines (same baseline within `tol` points)."""
    rows: dict[int, list[tuple[float, float, str]]] = defaultdict(list)
    for x, y, _x2, t in sorted(words, key=lambda w: (w[1], w[0])):
        key = round(y / tol)
        rows[key].append((x, y, t))
    out = []
    for key in sorted(rows):
        ws = sorted(rows[key])
        out.append((ws[0][1], " ".join(t for _, _, t in ws)))
    return out


def _snap_bullets(words):
    """Bullet glyphs sit a few points higher than their text; snap them to the text baseline."""
    text_words = [w for w in words if w[3] != BULLET]
    out = []
    for x, y, x2, t in words:
        if t == BULLET:
            near = [w for w in text_words if x < w[0] < x + 30 and abs(w[1] - y) < 12]
            if near:
                y = min(near, key=lambda w: (w[0] - x, abs(w[1] - y)))[1]
        out.append((x, y, x2, t))
    return out


def _join_wrapped(lines: list[str]) -> str:
    """Join wrapped lines and repair end-of-line hyphenation ("orien- tation")."""
    text = " ".join(lines)
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def canvas_page2(pdf: Path) -> str:
    """Page 2 of the Canvas: seven cells laid out as a grid (col A | col B | col C | col D)."""

    def cell(x: float, y: float) -> int:
        if x < 335:
            return 1
        top = y < 480
        if x < 600:
            return 2 if top else 3
        if x < 862:
            return 4 if top else 5
        return 6 if top else 7

    cells: dict[int, list[tuple[float, float, float, str]]] = defaultdict(list)
    for x, y, x2, t in _words(pdf, 2):
        if y < 200 or y > 770 or x < 60:
            continue
        if t.isdigit() and len(t) == 1 and (y <= 222 or 484 <= y <= 500):
            continue  # big field numbers
        cells[cell(x, y)].append((x, y, x2, t))

    blocks = []
    for n in range(1, 8):
        lines = [t for _, t in _lines(_snap_bullets(cells[n]))]
        if not lines:
            continue
        name, rest = lines[0], lines[1:]
        definition, questions, cur = [], [], None
        for ln in rest:
            if ln.startswith(BULLET):
                if cur:
                    questions.append(_join_wrapped(cur))
                cur = [ln.replace(BULLET, "").strip()]
            elif BULLET in ln:  # stray bullet glyph inside a line: start a new item after it
                head, _, tail = ln.partition(BULLET)
                if cur is not None:
                    cur.append(head)
                    questions.append(_join_wrapped(cur))
                cur = [tail.replace(BULLET, "").strip()]
            elif cur is not None:
                cur.append(ln)
            else:
                definition.append(ln)
        if cur:
            questions.append(_join_wrapped(cur))
        q = "\n".join(f"- {x}" for x in questions)
        blocks.append(f"Action field {n}: {name}\n{_join_wrapped(definition)}\nGuiding workshop questions for {name}:\n{q}")
    head = ("Digital Transformation Canvas - The 7 Action Fields of Transformation (Peter, 2018). "
            "Each action field has a short definition and a set of questions for workshops with strategy, HR, IT, finance, "
            "marketing, product and project teams. The seven action fields are: Customer Centricity, New Technologies, "
            "Cloud and Data, Digital Business Development, Process Engineering, Digital Leadership & Culture, Digital Marketing.")
    body = "\n\n".join(blocks)
    body = re.sub(r"\n- (?=[a-z(])", " ", body)  # a wrapped continuation line, not a new question
    body = re.sub(r"\? (?=(What|Which|How|Where|Do|Are|Have|Is|Can)\b)", "?\n- ", body)  # two questions on one line
    body = re.sub(r"\n- \n", "\n", body)
    return head + "\n\n" + body


def canvas_page4(pdf: Path) -> str:
    """Page 4 of the Canvas: intro paragraphs then a two-column 7-step process."""
    words = [w for w in _words(pdf, 4) if 120 < w[1] < 700 and w[0] < 600]
    intro = _lines([w for w in words if w[1] < 420])
    left = _lines([w for w in words if w[1] >= 420 and w[0] < 333])
    right = _lines([w for w in words if w[1] >= 420 and w[0] >= 333])

    def steps(lines: list[tuple[float, str]]) -> str:
        text = "\n".join(t for _, t in lines)
        text = re.sub(r"\n(?=Steps? \d)", "\n\n", text)       # new step => new paragraph
        text = re.sub(r"(Steps? [\d and]+:)\n", r"\1 ", text)  # "Step 1:\nMaturity Analysis" -> one heading line
        return re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    return _join_wrapped([t for _, t in intro]) + "\n\n" + steps(left) + "\n\n" + steps(right)


def plain(pdf: Path) -> str:
    """Reading-order extraction (no -layout) for ordinary single-column documents."""
    return subprocess.run(["pdftotext", str(pdf), "-"], check=True, capture_output=True, text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus")
    args = ap.parse_args()
    corpus = Path(args.corpus)
    for pdf in sorted(corpus.glob("*.pdf")):
        out = pdf.with_suffix(".txt")
        if "Marc-Peter" in pdf.name:
            text = "\f" + canvas_page2(pdf) + "\f\f" + canvas_page4(pdf)  # keep real PDF page numbers (2 and 4)
        else:
            text = plain(pdf)
            # font-encoding artefact in the Business Horizons PDF: em dash extracted as the letter "d" (e.g. "withdand")
            text = re.sub(r"(?<=[a-z])d(?=(and|or|but|which|that|as|the|for|in|to)\b)", " - ", text) if "Elia" in pdf.name or "Business" in pdf.name or "The-Digital" in pdf.name else text
        out.write_text(text, encoding="utf-8")
        print(f"{pdf.name} -> {out.name} ({len(text.split())} words)")


if __name__ == "__main__":
    main()
