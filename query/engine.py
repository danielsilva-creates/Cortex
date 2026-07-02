"""Query engine: load persisted Chroma index -> Top-K retrieve -> strict-prompt API synth.

The system prompt hard-locks the LLM to the retrieved context. If the answer is not
in context, it must say so rather than hallucinate from parametric knowledge.
"""
from __future__ import annotations
from functools import lru_cache

import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic
from llama_index.vector_stores.chroma import ChromaVectorStore

import config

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


def ask(question: str):
    """Return (answer_text, source_nodes). source_nodes carry score + metadata."""
    qe = _index().as_query_engine(
        similarity_top_k=config.TOP_K,
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=config.MIN_SCORE)],
    )
    resp = qe.query(question)
    return str(resp), resp.source_nodes


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is the rated voltage of the AisleCop safety gate?"
    answer, sources = ask(q)
    print(f"\nQ: {q}\n\nA: {answer}\n")
    for s in sources:
        print(f"  [{s.score:.3f}] {s.node.metadata.get('source')}")
