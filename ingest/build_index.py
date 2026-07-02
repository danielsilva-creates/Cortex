"""Ingest pipeline: parse -> find_tables -> chunk (512/50) -> embed (BGE on MPS) -> persist to ChromaDB.

Table Documents (is_table=True) bypass SentenceSplitter and are stored as single chunks
so row/column relationships are never broken across chunk boundaries.

Run:  python -m ingest.build_index
Re-run is idempotent: it resets the collection so re-ingest never double-counts.
"""
from __future__ import annotations
import sys

import chromadb
import torch
from llama_index.core import StorageContext, VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

import config
from ingest.parse import parse_dir
from ingest.metadata import extract_metadata, _extractor_llm

# Keep these out of the embedded text (filenames / bookkeeping add noise to vectors)
# but retain them for metadata filtering and LLM citation context.
_EMBED_EXCLUDE = ["source", "n_pages", "revision", "document_type", "page", "table_index", "is_table"]


def _device() -> str:
    if config.EMBED_DEVICE == "mps" and not torch.backends.mps.is_available():
        print("  MPS unavailable -> falling back to cpu")
        return "cpu"
    return config.EMBED_DEVICE


def _enrich(docs) -> None:
    """LLM-extract metadata per doc and merge into Document.metadata in place.

    Table Documents are skipped — they carry source metadata from parse_pdf already.
    """
    if not config.METADATA_ENABLED:
        print("  metadata extraction disabled (config.METADATA_ENABLED=False)")
        return
    print("Extracting metadata...")
    llm = _extractor_llm()
    for d in docs:
        if d.metadata.get("is_table"):
            continue
        meta = extract_metadata(d.text, d.metadata.get("source", "?"), llm=llm)
        d.metadata.update(meta)
        d.excluded_embed_metadata_keys = _EMBED_EXCLUDE
        print(f"  {meta['source']}: {meta['manufacturer']} / "
              f"{meta['product_line']} / {meta['product_type']}")


def _docs_to_nodes(docs, splitter: SentenceSplitter) -> list[TextNode]:
    """Split prose docs normally; keep each table doc as a single atomic node."""
    nodes = []
    prose = [d for d in docs if not d.metadata.get("is_table")]
    tables = [d for d in docs if d.metadata.get("is_table")]

    nodes.extend(splitter.get_nodes_from_documents(prose))

    for td in tables:
        node = TextNode(
            text=td.text,
            metadata=td.metadata,
            excluded_embed_metadata_keys=_EMBED_EXCLUDE,
        )
        nodes.append(node)

    return nodes


def build() -> None:
    docs = parse_dir(config.RAW_DIR)
    if not docs:
        sys.exit(f"No parsable PDFs in {config.RAW_DIR}. Drop manuals there and retry.")

    _enrich(docs)

    device = _device()
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL, device=device
    )

    splitter = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    nodes = _docs_to_nodes(docs, splitter)

    n_prose = sum(1 for n in nodes if not n.metadata.get("is_table"))
    n_tables = sum(1 for n in nodes if n.metadata.get("is_table"))
    print(f"  nodes: {n_prose} prose chunks + {n_tables} table chunks")

    client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
    # Reset for clean rebuild.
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
    build()
