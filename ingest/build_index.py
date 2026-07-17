"""Ingest pipeline: parse (pymupdf4llm) -> chunk by Markdown section -> embed -> persist to ChromaDB.

pymupdf4llm converts PDFs to layout-aware Markdown (headings, tables, prose).
MarkdownNodeParser then splits by heading section so chunk boundaries follow
document structure rather than raw token counts.

Run:  python -m ingest.build_index
Default is incremental: only new/changed PDFs (by content hash) are parsed,
enriched, and embedded; removed PDFs are pruned. Pass --full to force a
wipe-and-rebuild of the whole collection (required after changing
EMBED_MODEL/CHUNK_SIZE/CHUNK_OVERLAP, since old embeddings become incompatible).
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
from ingest.parse import parse_dir, parse_files, scan_raw_dir
from ingest.metadata import extract_metadata, _extractor_llm

# Keep these out of the embedded text (filenames / bookkeeping add noise to vectors)
# but retain them for metadata filtering and LLM citation context.
_EMBED_EXCLUDE = ["source", "n_pages", "revision", "document_type", "content_hash", "embed_fingerprint"]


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
        print(f"  {meta['source']}: {meta['manufacturer']} / "
              f"{meta['product_line']} / {meta['product_type']}")


def _embed_fingerprint() -> str:
    return f"{config.EMBED_MODEL}::{config.CHUNK_SIZE}::{config.CHUNK_OVERLAP}"


def _finalize_docs(docs, fingerprint: str) -> None:
    for d in docs:
        d.metadata["embed_fingerprint"] = fingerprint
        d.excluded_embed_metadata_keys = _EMBED_EXCLUDE


def _indexed_state(collection) -> dict[str, dict]:
    """{source: {"content_hash": ..., "embed_fingerprint": ...}} reduced from
    per-chunk metadata (all chunks of one source carry the same values)."""
    got = collection.get(include=["metadatas"])
    state: dict[str, dict] = {}
    for md in got.get("metadatas") or []:
        src = (md or {}).get("source")
        if src and src not in state:
            state[src] = {
                "content_hash": md.get("content_hash"),
                "embed_fingerprint": md.get("embed_fingerprint"),
            }
    return state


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


def _full_rebuild(client, fingerprint: str) -> VectorStoreIndex:
    docs = parse_dir(config.RAW_DIR)
    if not docs:
        raise RuntimeError(f"No parsable PDFs in {config.RAW_DIR}. Drop manuals there and retry.")

    _enrich(docs)
    _finalize_docs(docs, fingerprint)

    Settings.embed_model = HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL, device=_device()
    )

    nodes = _docs_to_nodes(docs)
    print(f"  nodes: {len(nodes)} section chunks")

    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(config.CHROMA_COLLECTION)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(nodes, storage_context=storage, show_progress=True)
    n = collection.count()
    print(f"\nFull rebuild: indexed {len(docs)} doc(s) -> {n} chunks in '{config.CHROMA_COLLECTION}'.")
    return index


def build(full: bool = False) -> VectorStoreIndex:
    client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
    fingerprint = _embed_fingerprint()

    if full:
        return _full_rebuild(client, fingerprint)

    try:
        collection = client.get_collection(config.CHROMA_COLLECTION)
    except Exception:
        collection = None

    if collection is None or collection.count() == 0:
        print("No existing collection -> performing initial full build.")
        return _full_rebuild(client, fingerprint)

    indexed_state = _indexed_state(collection)
    seen_fps = {v["embed_fingerprint"] for v in indexed_state.values() if v.get("embed_fingerprint")}
    if seen_fps and seen_fps != {fingerprint}:
        raise RuntimeError(
            f"Embedding/chunk config changed (indexed with {sorted(seen_fps)}, "
            f"current is '{fingerprint}'). Old and new embeddings are incompatible in the "
            "same collection. Run `python -m ingest.build_index --full` to rebuild."
        )

    raw_hashes = scan_raw_dir(config.RAW_DIR)
    if not raw_hashes:
        raise RuntimeError(f"No parsable PDFs in {config.RAW_DIR}. Drop manuals there and retry.")

    to_process = {
        name for name, h in raw_hashes.items()
        if name not in indexed_state or indexed_state[name]["content_hash"] != h
    }
    to_delete = set(indexed_state) - set(raw_hashes)
    unchanged = set(raw_hashes) - to_process

    print(f"  {len(unchanged)} unchanged, {len(to_process)} new/changed, {len(to_delete)} removed")

    for src in to_process | to_delete:
        collection.delete(where={"source": src})  # prune stale/changed chunks before re-adding

    Settings.embed_model = HuggingFaceEmbedding(model_name=config.EMBED_MODEL, device=_device())
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    if to_process:
        paths = [config.RAW_DIR / name for name in sorted(to_process)]
        docs = parse_files(paths)
        if docs:
            _enrich(docs)
            _finalize_docs(docs, fingerprint)
            nodes = _docs_to_nodes(docs)
            index.insert_nodes(nodes)

    print(f"\nIncremental update: {len(to_process)} doc(s) reprocessed, "
          f"{len(to_delete)} removed -> {collection.count()} chunks in '{config.CHROMA_COLLECTION}'.")
    return index


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Ingest pipeline (incremental by default).")
    p.add_argument("--full", "--rebuild", dest="full", action="store_true",
                   help="Force a full wipe-and-rebuild (required after changing "
                        "EMBED_MODEL, CHUNK_SIZE, or CHUNK_OVERLAP in config.py).")
    args = p.parse_args()
    try:
        build(full=args.full)
    except RuntimeError as e:
        sys.exit(str(e))
