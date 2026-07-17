"""PDF parse using pymupdf4llm for layout-aware Markdown extraction.

Strategy:
  1. pymupdf4llm converts each page to Markdown, preserving heading hierarchy,
     prose blocks, and tables. Headers/footers are stripped automatically.
  2. Pages are joined into a single Markdown string per PDF and returned as one
     Document. MarkdownNodeParser (in build_index) then chunks by heading section
     rather than by raw token count.
  3. Image caption fragments (<!-- picture text --> blocks) are removed as noise.
"""
from __future__ import annotations
import hashlib
import re
from pathlib import Path

import pymupdf4llm
from llama_index.core import Document

# Remove HTML comment blocks pymupdf4llm emits for image caption text.
_PICTURE_TEXT = re.compile(
    r"<!--\s*Start of picture text\s*-->.*?<!--\s*End of picture text\s*-->",
    re.DOTALL | re.IGNORECASE,
)


def _clean(md: str) -> str:
    md = _PICTURE_TEXT.sub("", md)
    # Collapse 3+ consecutive blank lines to 2 (keeps section spacing readable).
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_raw_dir(raw_dir: Path) -> dict[str, str]:
    """Cheap {filename: content_hash} for every PDF in raw_dir, no parsing —
    used to diff against the indexed catalog before doing any expensive work."""
    return {pdf.name: file_sha256(pdf) for pdf in sorted(raw_dir.glob("*.pdf"))}


def parse_pdf(path: Path) -> Document | None:
    """Return a layout-aware Markdown Document, or None if the PDF yields no text."""
    md = pymupdf4llm.to_markdown(
        str(path),
        ignore_images=True,       # skip embedded images, keep text
        table_strategy="lines_strict",  # prefer explicit ruling lines for table detection
        show_progress=False,
    )
    md = _clean(md)
    if not md:
        return None

    n_pages = len(pymupdf4llm.to_markdown(
        str(path), ignore_images=True, page_chunks=True, show_progress=False
    ))

    return Document(
        text=md,
        metadata={"source": path.name, "n_pages": n_pages, "content_hash": file_sha256(path)},
    )


def parse_files(paths: list[Path]) -> list[Document]:
    docs = []
    for pdf in paths:
        d = parse_pdf(pdf)
        if d:
            docs.append(d)
            print(f"  parsed {pdf.name}: {len(d.text):,} chars, {d.metadata['n_pages']} pages")
        else:
            print(f"  SKIP {pdf.name}: no extractable text (scanned? needs OCR)")
    return docs


def parse_dir(raw_dir: Path) -> list[Document]:
    return parse_files(sorted(raw_dir.glob("*.pdf")))


if __name__ == "__main__":
    from config import RAW_DIR
    out = parse_dir(RAW_DIR)
    print(f"\n{len(out)} document(s) parsed.")
