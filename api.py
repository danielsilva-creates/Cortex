"""FastAPI wrapper around query/engine.py and ingest/build_index.py for network deployment.

The Streamlit app (app.py) remains the primary interactive UI; this API exists so other
machines on the local network (and future integrations) can query the index over HTTP.

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations
from datetime import datetime, timezone
import hmac
import os

import chromadb
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

import config
from query.engine import FILTERABLE, ask, list_facets

app = FastAPI(title="Cortex RAG API")


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("API_KEY")
    if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


class QueryRequest(BaseModel):
    question: str
    filters: dict[str, str] | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.get("/health")
def health():
    try:
        client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
        client.get_collection(config.CHROMA_COLLECTION)
        vector_db_status = "connected"
    except Exception:
        vector_db_status = "unavailable"
    return {
        "status": "ok",
        "vector_db": vector_db_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
def query(req: QueryRequest):
    answer, source_nodes = ask(req.question, filters=req.filters)
    sources = [
        {
            "score": s.score,
            "source": s.node.metadata.get("source"),
            "metadata": {k: s.node.metadata.get(k) for k in FILTERABLE},
            "text": s.node.get_content()[:1500],
        }
        for s in source_nodes
    ]
    return QueryResponse(answer=answer, sources=sources)


@app.get("/facets", dependencies=[Depends(require_api_key)])
def facets():
    return list_facets()
