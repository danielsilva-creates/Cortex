"""PDF parse + sanitize. Strips recurring headers/footers, page numbers, and
copyright boilerplate BEFORE chunking to prevent vector poisoning.

Strategy:
  1. Extract per-page text blocks with PyMuPDF (preserves reading order).
  2. Detect headers/footers by frequency: lines appearing in the top/bottom band
     on > HEADER_FREQ of pages are boilerplate -> drop.
  3. Regex-strip page numbers, copyright lines, and known junk.
  4. Return one LlamaIndex Document per PDF with page-mapped metadata.
"""
from __future__ import annotations
import re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF
from llama_index.core import Document

HEADER_FREQ = 0.50          # line on >=50% of pages in a band == boilerplate
BAND_LINES = 3              # how many lines from top/bottom to inspect

# Lines matching these are always dropped, regardless of frequency.
JUNK_PATTERNS = [
    re.compile(r"^\s*page\s+\d+\s*(of\s+\d+)?\s*$", re.I),
    re.compile(r"^\s*\d+\s*$"),                                  # bare page number
    re.compile(r"©|\(c\)\s*\d{4}|copyright", re.I),
    re.compile(r"all\s+rights\s+reserved", re.I),
    re.compile(r"^\s*confidential\s*$", re.I),
    re.compile(r"www\.\S+\.\S+", re.I),                          # footer URLs
]


def _normalize(line: str) -> str:
    """Collapse whitespace + digits so '... Rev 3' and '... Rev 7' match as one."""
    s = re.sub(r"\s+", " ", line).strip().lower()
    return re.sub(r"\d+", "#", s)


def _band_lines(page_lines: list[list[str]]) -> Counter:
    """Count normalized lines appearing in the top/bottom band of each page."""
    c = Counter()
    for lines in page_lines:
        band = lines[:BAND_LINES] + lines[-BAND_LINES:]
        for ln in {_normalize(x) for x in band if x.strip()}:
            c[ln] += 1
    return c


def _is_junk(line: str) -> bool:
    return any(p.search(line) for p in JUNK_PATTERNS)


def parse_pdf(path: Path) -> Document | None:
    """Return a sanitized LlamaIndex Document, or None if the PDF yields no text."""
    doc = fitz.open(path)
    page_lines: list[list[str]] = []
    for page in doc:
        text = page.get_text("text")
        page_lines.append([ln for ln in text.splitlines()])

    n_pages = len(page_lines)
    band_counts = _band_lines(page_lines)
    boiler = {ln for ln, ct in band_counts.items()
              if n_pages > 2 and ct / n_pages >= HEADER_FREQ}

    clean_pages: list[str] = []
    for lines in page_lines:
        kept = []
        for ln in lines:
            if not ln.strip():
                continue
            if _is_junk(ln):
                continue
            if _normalize(ln) in boiler:
                continue
            kept.append(ln.strip())
        clean_pages.append("\n".join(kept))

    full = "\n\n".join(p for p in clean_pages if p.strip())
    doc.close()
    if not full.strip():
        return None

    return Document(
        text=full,
        metadata={"source": path.name, "n_pages": n_pages},
    )


def parse_dir(raw_dir: Path) -> list[Document]:
    docs = []
    for pdf in sorted(raw_dir.glob("*.pdf")):
        d = parse_pdf(pdf)
        if d:
            docs.append(d)
            print(f"  parsed {pdf.name}: {len(d.text):,} chars, {d.metadata['n_pages']} pages")
        else:
            print(f"  SKIP {pdf.name}: no extractable text (scanned? needs OCR)")
    return docs


if __name__ == "__main__":
    from config import RAW_DIR
    out = parse_dir(RAW_DIR)
    print(f"\n{len(out)} document(s) parsed.")
