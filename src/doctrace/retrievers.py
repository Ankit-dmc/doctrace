"""BM25, Dense (BGE + FAISS/NumPy fallback), RRF Hybrid, and Cross-Encoder Reranker."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from doctrace.config import (
    DENSE_MODEL_NAME,
    DENSE_QUERY_INSTRUCTION,
    RERANKER_MODEL_NAME,
    RRF_K,
)
from doctrace.data import Passage
from doctrace.metrics import sort_scored_docs

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer used for BM25."""
    return _TOKEN_RE.findall(text.lower())


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class BM25Retriever:
    """In-memory BM25Okapi baseline with deterministic tie handling."""

    def __init__(self, passages: Sequence[Passage]) -> None:
        self.passages = list(passages)
        self.doc_ids = [p.doc_id for p in self.passages]
        t0 = time.perf_counter()
        tokenized = [tokenize(p.full_text) for p in self.passages]
        self.bm25 = BM25Okapi(tokenized)
        self.index_time_s = time.perf_counter() - t0

    def search(self, query_text: str, top_k: int) -> List[Tuple[str, float]]:
        q_tokens = tokenize(query_text)
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
        # Keep a deterministic top slice before full tie-break sort
        k = min(top_k, len(self.doc_ids))
        if k == 0:
            return []
        # Full stable sort is fast for ~72k floats (~5ms) and guarantees strict tie ordering
        order = np.lexsort((np.array(self.doc_ids), -scores))[:k]
        return [(self.doc_ids[int(i)], float(scores[int(i)])) for i in order]


class DenseRetriever:
    """Dense retriever using BAAI/bge-small-en-v1.5 and exact inner-product search.

    Uses FAISS IndexFlatIP when available; falls back to normalized NumPy matrix multiply.
    """

    def __init__(
        self,
        passages: Sequence[Passage],
        model_name: str = DENSE_MODEL_NAME,
        query_instruction: str = DENSE_QUERY_INSTRUCTION,
        cache_dir: Optional[Path] = None,
        batch_size: int = 128,
        use_faiss: bool = True,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.passages = list(passages)
        self.doc_ids = [p.doc_id for p in self.passages]
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.batch_size = batch_size

        t_load = time.perf_counter()
        self.model = SentenceTransformer(model_name, device=_device())
        self.model_load_time_s = time.perf_counter() - t_load

        t_idx = time.perf_counter()
        cache_file = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(
                f"{model_name}|{len(self.doc_ids)}|{self.doc_ids[0]}|{self.doc_ids[-1]}".encode(
                    "utf-8"
                )
            ).hexdigest()[:16]
            cache_file = cache_dir / f"emb_{key}.npy"

        if cache_file is not None and cache_file.exists():
            embeddings = np.load(cache_file)
            self.used_cache = True
        else:
            texts = [p.full_text for p in self.passages]
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            if cache_file is not None:
                np.save(cache_file, embeddings)
            self.used_cache = False

        # Ensure L2 normalization for exact cosine similarity via inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = (embeddings / norms).astype(np.float32)

        self.backend = "numpy"
        self.index = None
        if use_faiss:
            try:
                import faiss

                index = faiss.IndexFlatIP(self.embeddings.shape[1])
                index.add(self.embeddings)
                self.index = index
                self.backend = f"faiss-{faiss.__version__}"
            except ImportError:
                self.backend = "numpy-fallback"

        self.index_time_s = time.perf_counter() - t_idx

    def search(self, query_text: str, top_k: int) -> List[Tuple[str, float]]:
        prefixed = (
            f"{self.query_instruction}{query_text}"
            if self.query_instruction
            else query_text
        )
        q_emb = self.model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

        k = min(top_k, len(self.doc_ids))
        if k == 0:
            return []

        if self.index is not None:
            # Fetch slightly more if needed? For exact cosine ties are rare, still apply tie-break.
            scores, indices = self.index.search(q_emb, k)
            pairs = [
                (self.doc_ids[int(idx)], float(sc))
                for sc, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]
            return sort_scored_docs(pairs)

        sims = self.embeddings @ q_emb[0]
        order = np.lexsort((np.array(self.doc_ids), -sims))[:k]
        return [(self.doc_ids[int(i)], float(sims[int(i)])) for i in order]


def rrf_fuse(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]],
    k: int = RRF_K,
    top_n: int = 30,
) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion across multiple ranked (doc_id, score) lists.

    Deterministic tie handling: highest RRF score first, then doc_id ascending.
    """
    rrf_scores: Dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    fused = sort_scored_docs(list(rrf_scores.items()))
    return fused[:top_n]


class CrossEncoderReranker:
    """Reranks a fixed candidate set using cross-encoder/ms-marco-MiniLM-L6-v2.

    Enforces the candidate-set invariant: output IDs == input IDs.
    """

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        t0 = time.perf_counter()
        self.model = CrossEncoder(model_name, device=_device())
        self.model_load_time_s = time.perf_counter() - t0

    def rerank(
        self,
        query_text: str,
        candidates: Sequence[Tuple[str, float]],
        passage_map: Dict[str, Passage],
    ) -> List[Tuple[str, float]]:
        """Reorder exactly the given candidate doc IDs by cross-encoder score."""
        if not candidates:
            return []
        input_ids = [doc_id for doc_id, _ in candidates]
        if len(set(input_ids)) != len(input_ids):
            raise ValueError("Duplicate candidate doc IDs passed to reranker.")

        pairs = [(query_text, passage_map[doc_id].full_text) for doc_id in input_ids]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scored = [(doc_id, float(sc)) for doc_id, sc in zip(input_ids, scores)]
        reranked = sort_scored_docs(scored)

        output_ids = [doc_id for doc_id, _ in reranked]
        if set(output_ids) != set(input_ids):
            raise RuntimeError(
                "Reranker violated candidate-set invariant: output IDs != input IDs."
            )
        return reranked
