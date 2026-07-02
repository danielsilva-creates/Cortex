"""PDF parse + sanitize. Strips recurring headers/footers, page numbers, and
copyright boilerplate BEFORE chunking to prevent vector poisoning.

Strategy:
  1. find_tables() pass: detect tables with PyMuPDF, emit each as an atomic Document.
  2. Extract per-page text blocks (excluding table bboxes to avoid duplication).
  3. Detect headers/footers by frequency: lines appearing in the top/bottom band
     on > HEADER_FREQ of pages are boilerplate -> drop.
  4. Regex-strip page numbers, copyright lines, and known junk.
  5. Return one prose Document per PDF plus N table Documents (one per table).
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


def _table_to_markdown(tab) -> str:
    """Render a PyMuPDF TableFinder table as a Markdown table string."""
    rows = tab.extract()
    if not rows:
        return ""
    # Coerce every cell to a string and strip None/whitespace.
    def cell(v) -> str:
        return re.sub(r"\s+", " ", str(v).strip()) if v is not None else ""

    str_rows = [[cell(c) for c in row] for row in rows]
    header, *body = str_rows
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in body:
        # Pad short rows so column counts align.
        row = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(row[:len(header)]) + " |")
    return "\n".join(lines)


def find_tables(path: Path, source_name: str) -> list[Document]:
    """Detect all tables in a PDF and return each as an atomic Document.

    Each returned Document carries is_table=True so the caller can route it
    to a node parser that keeps it as a single chunk.
    """
    doc = fitz.open(path)
    table_docs: list[Document] = []
    for page_num, page in enumerate(doc, start=1):
        try:
            tabs = page.find_tables()
        except Exception:
            continue
        for i, tab in enumerate(tabs):
            md = _table_to_markdown(tab)
            if not md.strip():
                continue
            table_docs.append(Document(
                text=md,
                metadata={
                    "source": source_name,
                    "page": page_num,
                    "table_index": i,
                    "is_table": True,
                },
            ))
    doc.close()
    return table_docs


def _table_bboxes_for_page(page) -> list:
    """Return fitz.Rect bboxes of all tables on a page (empty list on failure)."""
    try:
        return [tab.bbox for tab in page.find_tables()]
    except Exception:
        return []


def _block_overlaps_any(block_rect, bboxes: list) -> bool:
    r = fitz.Rect(block_rect)
    return any(r.intersects(fitz.Rect(b)) for b in bboxes)


def parse_pdf(path: Path) -> Document | None:
    """Return a sanitized prose LlamaIndex Document, or None if no text is found.

    Table regions are excluded from this Document; call find_tables() separately
    to get table Documents that should each be kept as a single chunk.
    """
    doc = fitz.open(path)
    page_lines: list[list[str]] = []
    for page in doc:
        table_bboxes = _table_bboxes_for_page(page)
        if table_bboxes:
            # Use block-level extraction so we can drop blocks that fall inside tables.
            blocks = page.get_text("blocks")  # (x0,y0,x1,y1, text, block_no, block_type)
            lines = []
            for blk in blocks:
                if blk[6] != 0:  # skip image blocks
                    continue
                if _block_overlaps_any(blk[:4], table_bboxes):
                    continue
                lines.extend(blk[4].splitlines())
        else:
            text = page.get_text("text")
            lines = text.splitlines()
        page_lines.append(lines)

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
        table_docs = find_tables(pdf, pdf.name)
        if d:
            docs.append(d)
            print(f"  parsed {pdf.name}: {len(d.text):,} chars, "
                  f"{d.metadata['n_pages']} pages, {len(table_docs)} table(s)")
        else:
            print(f"  SKIP {pdf.name}: no extractable text (scanned? needs OCR)")
        docs.extend(table_docs)
    return docs


if __name__ == "__main__":
    from config import RAW_DIR
    out = parse_dir(RAW_DIR)
    print(f"\n{len(out)} document(s) parsed.")
