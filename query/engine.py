"""Query engine: load persisted Chroma index -> Top-K retrieve -> strict-prompt API synth.

The system prompt hard-locks the LLM to the retrieved context. If the answer is not
in context, it must say so rather than hallucinate from parametric knowledge.
"""
from __future__ import annotations
from functools import lru_cache

import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic
from llama_index.vector_stores.chroma import ChromaVectorStore

import config

# Fields exposed as retrieval filters (must match keys written by ingest/metadata.py,
# except "source" which is written by ingest/parse.py for every chunk).
FILTERABLE = ("manufacturer", "product_line", "product_type", "document_type", "source")

SYSTEM_PROMPT = (
    "You are a field-technician assistant for Cisco-Eagle material handling equipment. "
    "Answer ONLY from the provided context, which is drawn from OEM equipment manuals. "
    "Rules:\n"
    "1. If the context does not contain the answer, reply exactly: "
    "'Not found in the indexed manuals.' Do not guess or use outside knowledge.\n"
    "2. Be concise and technical. Preserve exact part numbers, torque specs, "
    "voltages, and model identifiers verbatim.\n"
    "3. For any procedure or safety step, cite the source manual in brackets, "
    "e.g. [AisleCop_Manual.pdf].\n"
    "4. Never invent specifications. If a value is ambiguous in context, say so."
)


@lru_cache(maxsize=1)
def _index() -> VectorStoreIndex:
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL, device="cpu"  # query-time embed is light
    )
    Settings.llm = Anthropic(
        model=config.LLM_MODEL,
        api_key=config.ANTHROPIC_API_KEY,
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        system_prompt=SYSTEM_PROMPT,
    )
    client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
    collection = client.get_collection(config.CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store)


def _build_filters(filters: dict | None) -> MetadataFilters | None:
    """dict like {'manufacturer': 'Hytrol'} -> ANDed MetadataFilters. Skips empty,
    None, and '(any)' sentinels. Returns None if nothing to filter on."""
    if not filters:
        return None
    active = [
        MetadataFilter(key=k, value=v, operator=FilterOperator.EQ)
        for k, v in filters.items()
        if v and v != "(any)"
    ]
    if not active:
        return None
    return MetadataFilters(filters=active, condition=FilterCondition.AND)


def list_facets() -> dict[str, list[str]]:
    """Distinct, non-'Unknown' values per filterable field, read straight from the
    Chroma collection. Powers UI dropdowns. Returns empty lists if not yet indexed."""
    facets: dict[str, set] = {k: set() for k in FILTERABLE}
    try:
        client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
        col = client.get_collection(config.CHROMA_COLLECTION)
        got = col.get(include=["metadatas"])
    except Exception:
        return {k: [] for k in FILTERABLE}
    for md in got.get("metadatas") or []:
        for k in FILTERABLE:
            v = (md or {}).get(k)
            if v and v != "Unknown":
                facets[k].add(v)
    return {k: sorted(v) for k, v in facets.items()}


def list_sources() -> list[str]:
    """Distinct source filenames currently indexed, read straight from the Chroma
    collection. Powers the admin page's "what's indexed" list."""
    sources: set = set()
    try:
        client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
        col = client.get_collection(config.CHROMA_COLLECTION)
        got = col.get(include=["metadatas"])
    except Exception:
        return []
    for md in got.get("metadatas") or []:
        v = (md or {}).get("source")
        if v:
            sources.add(v)
    return sorted(sources)


def ask(question: str, filters: dict | None = None):
    """Return (answer_text, source_nodes). `filters` restricts retrieval by metadata,
    e.g. {'manufacturer': 'Hytrol', 'product_line': 'AisleCop'}."""
    qe = _index().as_query_engine(
        similarity_top_k=config.TOP_K,
        filters=_build_filters(filters),
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=config.MIN_SCORE)],
    )
    resp = qe.query(question)
    return str(resp), resp.source_nodes


def ask_stream(question: str, filters: dict | None = None):
    """Streaming counterpart to ask(). Return (response_gen, source_nodes): source_nodes
    are available immediately, response_gen yields answer text incrementally."""
    qe = _index().as_query_engine(
        similarity_top_k=config.TOP_K,
        filters=_build_filters(filters),
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=config.MIN_SCORE)],
        streaming=True,
    )
    resp = qe.query(question)
    return resp.response_gen, resp.source_nodes


if __name__ == "__main__":
    import sys
    # Tokens like manufacturer=Hytrol become filters; everything else is the query.
    # e.g.  python -m query.engine product_line=AisleCop what is the rated voltage
    filters, words = {}, []
    for tok in sys.argv[1:]:
        k, sep, v = tok.partition("=")
        if sep and k in FILTERABLE:
            filters[k] = v
        else:
            words.append(tok)
    q = " ".join(words) or "What is the rated voltage of the AisleCop safety gate?"
    if filters:
        print(f"(filters: {filters})")
    answer, sources = ask(q, filters=filters or None)
    print(f"\nQ: {q}\n\nA: {answer}\n")
    for s in sources:
        m = s.node.metadata
        tag = " / ".join(v for v in (m.get("manufacturer"), m.get("product_line"),
                                     m.get("product_type")) if v and v != "Unknown")
        print(f"  [{s.score:.3f}] {m.get('source')}  ({tag or 'no metadata'})")
