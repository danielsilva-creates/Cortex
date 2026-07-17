"""Central config. Single source of truth for paths, models, and retrieval params."""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"        # drop OEM PDFs here
STORAGE_DIR = ROOT / "storage"          # persisted ChromaDB
CHROMA_COLLECTION = "cisco_eagle_manuals"

# --- Embedding (local, runs on Apple Silicon MPS) ---
# bge-small = 384-dim, fast iteration. Upgrade to BAAI/bge-large-en-v1.5 for accuracy.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DEVICE = "mps"                     # falls back to cpu in build_index if unavailable

# --- Chunking ---
CHUNK_SIZE = 512                        # tokens
CHUNK_OVERLAP = 50                      # tokens

# --- Retrieval ---
TOP_K = 5
MIN_SCORE = 0.30                        # drop weak matches (cosine sim floor)

# --- Generation (API) ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL = "claude-sonnet-4-6"
LLM_MAX_TOKENS = 1024
LLM_TEMPERATURE = 0.0                   # deterministic, no creative drift

# --- Metadata extraction (LLM, runs once per PDF at ingest) ---
# Cheap/fast model — extraction is a bounded classification task, not synthesis.
METADATA_LLM_MODEL = "claude-haiku-4-5-20251001"
METADATA_MAX_CHARS = 4000               # header window fed to extractor (cover + intro)
METADATA_ENABLED = True                 # toggle to skip extraction during fast rebuilds

# --- Admin UI ---
# Gates pages/1_Admin.py. Unset = admin page is locked entirely (fail closed).
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

RAW_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
