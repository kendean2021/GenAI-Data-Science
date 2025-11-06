import json
import os
from typing import Optional

from fastapi import FastAPI, Query
from pydantic import BaseModel

from hybrid_search import HybridSearcher

app = FastAPI(title="Hybrid AI Search System")

_searcher: Optional[HybridSearcher] = None

def get_searcher() -> HybridSearcher:
    global _searcher
    if _searcher is None:
        sample_path = os.getenv("HYBRID_SAMPLE_PATH", "sample_data.json")
        with open(sample_path, "r", encoding="utf-8") as f:
            docs = json.load(f)
        _searcher = HybridSearcher(docs)
    return _searcher

class SearchResponse(BaseModel):
    results: list

@app.get("/healthz")
def health():
    return {"ok": True}

@app.get("/search", response_model=SearchResponse)
def search(q: str = Query(..., description="Search query"),
           k: int = Query(5, ge=1, le=50),
           alpha: float = Query(0.5, ge=0.0, le=1.0)):
    s = get_searcher()
    results = s.search(q, k=k, alpha=alpha)
    return {"results": results}
