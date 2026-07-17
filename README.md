# Cisco-Eagle Manual RAG

Pure vector RAG over messy OEM equipment manuals. Local parse + embed (Apple Silicon MPS),
ChromaDB vector store, Anthropic API for answer synthesis. Bare-bones Streamlit UI.

## Architecture

```
PDFs ─▶ ingest/parse.py ─▶ ingest/build_index.py ─▶ ChromaDB (storage/)
        (PyMuPDF +           (512/50 chunks,
         boilerplate strip)   BGE-small on MPS)
                                                          │
                              query/engine.py ◀───────────┘
                              (Top-K=5 retrieve +
                               strict anti-hallucination
                               prompt + Claude synth)
                                     │
                                  app.py (Streamlit)
```

## Setup (macOS / Apple Silicon)

```bash
cd "~/Claude/Projects/RAG System - Cisco Eagle"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
cp .env.example .env        # then add your ANTHROPIC_API_KEY
```

## Usage

```bash
# 1. Drop OEM PDFs into data/raw/
# 2. Build the index
python -m ingest.build_index

# 3. CLI smoke test
python -m query.engine "What is the rated voltage of the AisleCop safety gate?"

# 4. Launch UI
streamlit run app.py
```

## Tuning knobs (config.py)

| Param | Default | Notes |
|---|---|---|
| `EMBED_MODEL` | bge-small-en-v1.5 | Upgrade to bge-large for accuracy |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 512 / 50 | Per sprint spec |
| `TOP_K` | 5 | Retrieved chunks per query |
| `MIN_SCORE` | 0.30 | Cosine floor; drops weak matches |
| `LLM_TEMPERATURE` | 0.0 | Deterministic, no drift |

## Notes
- Scanned PDFs (image-only) are skipped — add OCR (pytesseract/ocrmypdf) if needed.
- `build_index.py` resets the collection on every run (idempotent rebuild).

## Local Deployment

Runs the query API (`api.py`, FastAPI) in Docker on a dedicated Mac Mini so other
machines on the local network can query Cortex over HTTP. The Streamlit UI (`app.py`)
and ingestion (`ingest/build_index.py`) still run natively on the host — see
[docs/LOCAL_NETWORK_SETUP.md](docs/LOCAL_NETWORK_SETUP.md) for network access details.

### Prerequisites
- Docker Desktop for Mac
- Python 3.11 (for running `scripts/reindex.sh` / ingestion natively, using Apple
  Silicon MPS acceleration)
- A `.env` file populated from `.env.example` (`ANTHROPIC_API_KEY`, `API_KEY`)

### First-time setup

```bash
git clone <repo-url> && cd Cortex
cp .env.example .env        # fill in ANTHROPIC_API_KEY and API_KEY
docker compose up -d        # builds and starts cortex-api on port 8000
scripts/reindex.sh data/raw # or point it at any directory of PDFs
```

### Check that everything is running

```bash
scripts/network_info.sh          # local IP, container status, health check
curl http://localhost:8000/health
```

### Stop / restart

```bash
docker compose down
docker compose restart
```

### View logs

```bash
docker compose logs -f cortex-api
```

### Auto-start on boot

Register the launchd agent so `docker compose up -d` runs automatically on login:

```bash
cp scripts/com.cortex.server.plist ~/Library/LaunchAgents/com.cortex.server.plist
# edit the paths inside to match this machine, then:
mkdir -p ~/Library/Logs/cortex
launchctl load ~/Library/LaunchAgents/com.cortex.server.plist
```
