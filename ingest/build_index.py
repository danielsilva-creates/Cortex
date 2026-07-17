"""Ingest pipeline: parse (pymupdf4llm) -> chunk by Markdown section -> embed -> persist to ChromaDB.

pymupdf4llm converts PDFs to layout-aware Markdown (headings, tables, prose).
MarkdownNodeParser then splits by heading section so chunk boundaries follow
document structure rather than raw token counts.

Run:  python -m ingest.build_index
Re-run is idempotent: it resets the collection so re-ingest never double-counts.
"""
from __future__ import annotations
import sys

import chromadb
import torch
from llama_index.core import StorageContext, VectorStoreIndex, Settings, Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

import config
from ingest.parse import parse_dir
from ingest.metadata import extract_metadata, _extractor_llm

# Keep these out of the embedded text (filenames / bookkeeping add noise to vectors)
# but retain them for metadata filtering and LLM citation context.
_EMBED_EXCLUDE = ["source", "n_pages", "revision", "document_type"]


def _device() -> str:
    if config.EMBED_DEVICE == "mps" and not torch.backends.mps.is_available():
        print("  MPS unavailable -> falling back to cpu")
        return "cpu"
    return config.EMBED_DEVICE


def _enrich(docs) -> None:
    """LLM-extract metadata per doc and merge into Document.metadata in place."""
    if not config.METADATA_ENABLED:
        print("  metadata extraction disabled (config.METADATA_ENABLED=False)")
        return
    print("Extracting metadata...")
    llm = _extractor_llm()
    for d in docs:
        meta = extract_metadata(d.text, d.metadata.get("source", "?"), llm=llm)
        d.metadata.update(meta)
        d.excluded_embed_metadata_keys = _EMBED_EXCLUDE
        print(f"  {meta['source']}: {meta['manufacturer']} / "
              f"{meta['product_line']} / {meta['product_type']}")


def _docs_to_nodes(docs):
    """Chunk by Markdown heading section; fall back to sentence splitting for
    any section that exceeds CHUNK_SIZE tokens (guards against unusually long sections)."""
    md_parser = MarkdownNodeParser()
    sentence_splitter = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )

    md_nodes = md_parser.get_nodes_from_documents(docs)

    nodes = []
    for node in md_nodes:
        # Rough token estimate: ~0.75 tokens per character for English text.
        if len(node.text) > config.CHUNK_SIZE / 0.75:
            sub_doc = Document(text=node.text, metadata=node.metadata)
            nodes.extend(sentence_splitter.get_nodes_from_documents([sub_doc]))
        else:
            nodes.append(node)

    return nodes


def build() -> None:
    docs = parse_dir(config.RAW_DIR)
    if not docs:
        raise RuntimeError(f"No parsable PDFs in {config.RAW_DIR}. Drop manuals there and retry.")

    _enrich(docs)

    Settings.embed_model = HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL, device=_device()
    )

    nodes = _docs_to_nodes(docs)
    print(f"  nodes: {len(nodes)} section chunks")

    client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(config.CHROMA_COLLECTION)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(nodes, storage_context=storage, show_progress=True)
    n = collection.count()
    print(f"\nIndexed {len(docs)} doc(s) -> {n} chunks in '{config.CHROMA_COLLECTION}'.")
    return index


if __name__ == "__main__":
    try:
        build()
    except RuntimeError as e:
        sys.exit(str(e))
