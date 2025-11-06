from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import minmax_scale


@dataclass
class Doc:
    id: str
    title: str
    text: str
    tags: Optional[List[str]] = None


class HybridSearcher:
    """
    Combines BM25 keyword precision with semantic cosine similarity.
    Score = alpha * semantic + (1 - alpha) * bm25
    """
    def __init__(self, docs: List[Dict[str, Any]], embed_model: Optional[str] = None):
        self.docs = [Doc(**d) for d in docs]
        self.corpus_texts = [f"{d.title}. {d.text}" for d in self.docs]
        self.tokenized_corpus = [self._tokenize(t) for t in self.corpus_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        model_name = embed_model or os.getenv("HYBRID_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.model = SentenceTransformer(model_name)
        self.doc_embeddings = self.model.encode(self.corpus_texts, normalize_embeddings=True)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[A-Za-z0-9_#@\-/]+", text.lower())

    @staticmethod
    def _parse_query(q: str) -> Tuple[str, List[str], List[str], List[str]]:
        """
        Parses simple operators:
          - Quoted phrases: "kubernetes service"
          - +must_term  (term must be present)
          - -must_not   (term must be absent)
          - tags:tagname (filters by tag equality)
        Returns: (bare_query, must_terms, must_not_terms, tag_filters)
        """
        must_terms, must_not_terms, tag_filters = [], [], []
        # tags:xyz
        for tag in re.findall(r"tags:([A-Za-z0-9_\-]+)", q):
            tag_filters.append(tag.lower())
        q = re.sub(r"tags:[A-Za-z0-9_\-]+", "", q)

        # +must and -must_not
        for t in re.findall(r"\+([^\s\"']+)", q):
            must_terms.append(t.lower())
        q = re.sub(r"\+[^\s\"']+", "", q)

        for t in re.findall(r"\-([^\s\"']+)", q):
            must_not_terms.append(t.lower())
        q = re.sub(r"\-[^\s\"']+", "", q)

        # Keep quoted phrases verbatim; remainder is bare
        phrases = re.findall(r"\"([^\"]+)\"", q)
        bare = re.sub(r"\"[^\"]+\"", " ", q).strip()
        full_bare = " ".join([bare] + phrases).strip()
        return full_bare, must_terms, must_not_terms, tag_filters

    def _filter_by_tags_and_terms(self, indices: List[int], must: List[str], must_not: List[str], tags: List[str]) -> List[int]:
        def ok(i: int) -> bool:
            d = self.docs[i]
            text = (d.title + " " + d.text).lower()
            if tags:
                doc_tags = [t.lower() for t in (d.tags or [])]
                if not all(t in doc_tags for t in tags):
                    return False
            if must and not all(t in text for t in must):
                return False
            if must_not and any(t in text for t in must_not):
                return False
            return True
        return [i for i in indices if ok(i)]

    def search(self, q: str, k: int = 10, alpha: float = 0.5) -> List[Dict[str, Any]]:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        bare_q, must, must_not, tag_filters = self._parse_query(q)

        # BM25
        tokenized_q = self._tokenize(bare_q)
        bm25_scores = self.bm25.get_scores(tokenized_q) if tokenized_q else np.zeros(len(self.docs))
        bm25_scores = minmax_scale(bm25_scores) if np.max(bm25_scores) > 0 else bm25_scores

        # Semantic
        if bare_q.strip():
            q_emb = self.model.encode([bare_q], normalize_embeddings=True)[0]
            sem_scores = np.dot(self.doc_embeddings, q_emb)  # cosine with normalized vectors ∈ [-1,1]
            sem_scores = (sem_scores + 1) / 2.0
        else:
            sem_scores = np.zeros(len(self.docs))
        sem_scores = minmax_scale(sem_scores) if np.max(sem_scores) > 0 else sem_scores

        # Hybrid
        final_scores = alpha * sem_scores + (1 - alpha) * bm25_scores

        # Preselect top N then apply filters and re-rank
        pre_idx = np.argsort(-final_scores)[: max(k * 3, k + 5)].tolist()
        filtered = self._filter_by_tags_and_terms(pre_idx, must, must_not, tag_filters)

        # Final sort by hybrid score
        ranked = sorted(filtered, key=lambda i: final_scores[i], reverse=True)[:k]

        results: List[Dict[str, Any]] = []
        for i in ranked:
            d = self.docs[i]
            results.append({
                "id": d.id,
                "title": d.title,
                "score": float(final_scores[i]),
                "bm25": float(bm25_scores[i]),
                "semantic": float(sem_scores[i]),
                "tags": d.tags or [],
                "snippet": d.text[:220] + ("…" if len(d.text) > 220 else "")
            })
        return results
