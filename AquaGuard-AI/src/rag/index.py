"""Chunk, embed, index (FAISS) and retrieve with page citations."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class Chunk:
    document: str
    page: int
    text: str
    score: float = 0.0


def chunk_documents(docs: list[dict], size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Word-based chunks that never cross a page, so page numbers stay exact."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks = []
    for doc in docs:
        for page_no, page in enumerate(doc["pages"], 1):
            words = page.split()
            for start in range(0, len(words), size - overlap):
                chunks.append(Chunk(doc["name"], page_no, " ".join(words[start:start + size])))
                if start + size >= len(words):
                    break
    return chunks


class VectorIndex:
    """Sentence-Transformers embeddings; TF-IDF (keyword) fallback if the model is unavailable."""

    def __init__(self, chunks: list[Chunk], use_embeddings: bool | None = None):
        if not chunks:
            raise ValueError("Nothing to index.")
        self.chunks = chunks
        texts = [c.text for c in chunks]
        if use_embeddings is None:
            use_embeddings = os.getenv("AQUAGUARD_OFFLINE") != "1"
        self.model = None
        if use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(EMBED_MODEL)
            except Exception:  # no internet / no cached model
                self.model = None
        if self.model is None:
            self.backend, self.min_score = "TF-IDF keyword fallback", 0.08
            self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
            vectors = self.vectorizer.fit_transform(texts).toarray().astype("float32")
        else:
            self.backend, self.min_score = "Sentence-Transformers MiniLM", 0.30
            vectors = self.model.encode(texts, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, k: int = 4) -> list[dict]:
        """Returns only passages above the evidence threshold (may be empty)."""
        if self.model is None:
            q = self.vectorizer.transform([query]).toarray().astype("float32")
        else:
            q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [{**asdict(self.chunks[i]), "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i >= 0 and s >= self.min_score]


def hit_rate(index: VectorIndex, cases: list[tuple[str, str]], k: int = 4) -> float:
    """Retrieval evaluation: share of (question, expected phrase) found in the top k."""
    hits = sum(any(exp.lower() in r["text"].lower() for r in index.search(q, k)) for q, exp in cases)
    return hits / len(cases)
