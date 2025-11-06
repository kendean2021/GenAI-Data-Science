# Hybrid AI Search System (Semantic ✕ Keyword)

A compact, production-quality demo that **combines semantic understanding** (embeddings) with **keyword precision** (BM25). It exposes both a **CLI** and a **FastAPI** service.

---

## Highlights
- **Hybrid scoring**: cosine(embeddings) ⨉ BM25 with tunable weight `alpha`.
- **Zero external services required** by default (uses a local SentenceTransformers model).
- **Re-ranking** & **query-operator support** (quoted phrases, `+must`, `-must_not`).
- Clean, typed Python with tests.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1) Run the CLI
```bash
python cli.py "cloud migration savings" --k 5 --alpha 0.6
```

### 2) Run the API
```bash
uvicorn app:app --reload --port 8000
# In another terminal:
curl -G "http://localhost:8000/search" --data-urlencode "q=disaster recovery" --data-urlencode "k=5" --data-urlencode "alpha=0.55"
```

---

## Repo Structure
```
HybridAISearchDemo/
├─ app.py                # FastAPI service
├─ cli.py                # Command line interface
├─ hybrid_search.py      # Core hybrid searcher (semantic + BM25)
├─ sample_data.json      # Small starter corpus
├─ requirements.txt
├─ tests/
│  └─ test_hybrid.py
└─ README.md
```

---

## Tuning
- `alpha` (0..1) — higher favors semantic; lower favors keyword/BM25.
- `k` — number of results returned.
- For larger corpora, consider FAISS/Annoy/HNSW for ANN over embeddings.

---

## Notes
- Default model: `sentence-transformers/all-MiniLM-L6-v2` (~80MB).
- You can swap models by setting the `HYBRID_EMBED_MODEL` env var.
