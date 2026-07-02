"""LLM-based metadata extraction.

Runs once per PDF at ingest. Reads only the header window (cover + intro, where
manufacturer/model info lives) and extracts structured fields via Anthropic
structured output. Fields default to 'Unknown' — the schema + prompt forbid guessing.

Extracted fields propagate to Document.metadata -> every chunk in ChromaDB, which
enables metadata-filtered retrieval and richer citations.

ChromaDB metadata must be scalar (str/int/float/bool). Lists (e.g. multiple model
numbers) are joined to comma-separated strings by `to_chroma_metadata`.
"""
from __future__ import annotations

from pydantic import BaseModel, Field
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.anthropic import Anthropic

import config

UNKNOWN = "Unknown"


class ManualMetadata(BaseModel):
    """Structured metadata for one OEM equipment manual. Use 'Unknown' when a field
    is not clearly stated in the text — never infer or guess."""

    manufacturer: str = Field(
        default=UNKNOWN,
        description="OEM / brand that made the equipment (e.g. 'Cisco-Eagle', 'Hytrol', "
        "'Dorner'). 'Unknown' if not stated.",
    )
    product_type: str = Field(
        default=UNKNOWN,
        description="Category of equipment (e.g. 'safety gate', 'roller conveyor', "
        "'pallet rack', 'palletizer'). 'Unknown' if unclear.",
    )
    product_line: str = Field(
        default=UNKNOWN,
        description="Named product line or series (e.g. 'AisleCop', 'ProSort', "
        "'E24'). 'Unknown' if none stated.",
    )
    model_numbers: str = Field(
        default=UNKNOWN,
        description="Model / part / catalog numbers, comma-separated if several. "
        "'Unknown' if none appear.",
    )
    document_type: str = Field(
        default=UNKNOWN,
        description="Kind of document (e.g. 'installation manual', 'safety guide', "
        "'spec sheet', 'wiring diagram', 'user manual').",
    )
    revision: str = Field(
        default=UNKNOWN,
        description="Document revision / version / date if printed (e.g. 'Rev C', "
        "'v2.1', '2023-04'). 'Unknown' if absent.",
    )


_PROMPT = PromptTemplate(
    "You are cataloging OEM material-handling equipment manuals for a technician "
    "knowledge base. Extract metadata from the document header below.\n"
    "STRICT RULES:\n"
    "- Use ONLY information explicitly present in the text.\n"
    "- If a field is not clearly stated, return 'Unknown'. Do NOT guess or infer.\n"
    "- Preserve exact model numbers and revision strings verbatim.\n\n"
    "DOCUMENT HEADER:\n---\n{document_text}\n---"
)

_CHROMA_KEYS = (
    "manufacturer",
    "product_type",
    "product_line",
    "model_numbers",
    "document_type",
    "revision",
)


def _extractor_llm() -> Anthropic:
    return Anthropic(
        model=config.METADATA_LLM_MODEL,
        api_key=config.ANTHROPIC_API_KEY,
        max_tokens=512,
        temperature=0.0,
    )


def extract_metadata(text: str, source: str, llm: Anthropic | None = None) -> dict:
    """Return a Chroma-safe metadata dict for one document. Never raises — on any
    failure it returns all-Unknown fields + source so ingest continues."""
    base = {k: UNKNOWN for k in _CHROMA_KEYS}
    base["source"] = source

    if not config.METADATA_ENABLED:
        return base

    llm = llm or _extractor_llm()
    header = text[: config.METADATA_MAX_CHARS]
    try:
        meta: ManualMetadata = llm.structured_predict(
            ManualMetadata, _PROMPT, document_text=header
        )
        base.update(_to_chroma_metadata(meta))
    except Exception as e:  # noqa: BLE001 — extraction is best-effort
        print(f"    metadata extract failed for {source}: {e} -> Unknown fields")
    return base


def _to_chroma_metadata(meta: ManualMetadata) -> dict:
    """Coerce the Pydantic model to scalar-only values ChromaDB accepts."""
    out = {}
    for k, v in meta.model_dump().items():
        if isinstance(v, (list, tuple)):
            v = ", ".join(str(x) for x in v) or UNKNOWN
        out[k] = str(v).strip() or UNKNOWN
    return out


if __name__ == "__main__":
    from config import RAW_DIR
    from ingest.parse import parse_dir

    llm = _extractor_llm()
    for d in parse_dir(RAW_DIR):
        m = extract_metadata(d.text, d.metadata["source"], llm=llm)
        print(f"\n{m['source']}")
        for k in _CHROMA_KEYS:
            print(f"  {k:15} {m[k]}")
