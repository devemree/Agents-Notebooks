"""Dual BM25 + Dense Hybrid Retriever with seen-chunk deduplication and Part 16 controls."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Protocol
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

from .chunker import DocumentChunk
from .config import Settings, ensure_unsloth_model_loaded


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")


def tokenize_bm25(text: str) -> list[str]:
    """Tokenizer preserving identifiers, arXiv IDs, table codes, and numeric metrics."""
    return [tok.strip("._-") for tok in TOKEN_RE.findall(text.lower()) if tok.strip("._-")]


class Embedder(Protocol):
    backend_name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...


class FastEmbedBackend:
    """Zero-VRAM local CPU embedder using quantized ONNX models via fastembed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.backend_name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = list(self._model.embed(texts))
        mat = np.asarray(vectors, dtype=np.float32)
        return _l2_normalize(mat)


class UnslothEmbedBackend:
    """Unsloth Studio /v1/embeddings backend (e.g., unsloth/embeddinggemma-2-GGUF)."""

    def __init__(self, settings: Settings) -> None:
        self.backend_name = f"unsloth:{settings.embed_model}"
        self._settings = settings
        self._client = OpenAI(base_url=settings.api_url, api_key=settings.api_key)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        ensure_unsloth_model_loaded(
            self._settings.api_url,
            self._settings.api_key,
            self._settings.embed_model,
        )
        resp = self._client.embeddings.create(model=self._settings.embed_model, input=texts)
        vectors = [item.embedding for item in resp.data]
        mat = np.asarray(vectors, dtype=np.float32)
        return _l2_normalize(mat)


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "unsloth":
        return UnslothEmbedBackend(settings)
    return FastEmbedBackend(settings.fastembed_model)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


@dataclass(frozen=True)
class SearchHit:
    chunk: DocumentChunk
    score: float
    source: str


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    skipped_seen: int


class DualHybridIndex:
    """Persistent dual BM25 + Dense index with seen-chunk deduplication."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        embedder: Embedder,
        index_meta: dict,
    ) -> None:
        self.chunks = chunks
        self.embeddings = _l2_normalize(embeddings.astype(np.float32))
        self.embedder = embedder
        self.index_meta = index_meta
        self._id_to_idx = {c.chunk_id: idx for idx, c in enumerate(chunks)}
        corpus_tokens = [tokenize_bm25(f"{c.doc_name} {c.section} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    @classmethod
    def build_and_save(
        cls,
        chunks: list[DocumentChunk],
        embedder: Embedder,
        index_dir: Path,
        batch_size: int = 32,
    ) -> "DualHybridIndex":
        if not chunks:
            raise ValueError("Cannot build index from zero document chunks.")

        index_dir.mkdir(parents=True, exist_ok=True)
        texts = [f"[{c.doc_name} | Page {c.page} | {c.section}]\n{c.text}" for c in chunks]

        batches: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batches.append(embedder.embed_texts(texts[i : i + batch_size]))
        embeddings = np.vstack(batches).astype(np.float32)

        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

        np.save(index_dir / "embeddings.npy", embeddings)
        meta = {
            "embedding_backend": embedder.backend_name,
            "num_chunks": len(chunks),
            "embedding_dim": int(embeddings.shape[1]),
        }
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return cls(chunks=chunks, embeddings=embeddings, embedder=embedder, index_meta=meta)

    @classmethod
    def load(cls, index_dir: Path, embedder: Embedder) -> "DualHybridIndex":
        chunks_path = index_dir / "chunks.jsonl"
        emb_path = index_dir / "embeddings.npy"
        meta_path = index_dir / "meta.json"
        if not chunks_path.exists() or not emb_path.exists():
            raise FileNotFoundError(
                f"Index files not found in {index_dir}. Run `index` first."
            )

        chunks: list[DocumentChunk] = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(DocumentChunk(**json.loads(line)))

        embeddings = np.load(emb_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(chunks=chunks, embeddings=embeddings, embedder=embedder, index_meta=meta)

    def list_documents(self) -> list[dict]:
        summary: dict[str, dict] = {}
        for c in self.chunks:
            entry = summary.setdefault(
                c.doc_name,
                {"doc_name": c.doc_name, "chunks": 0, "pages": []},
            )
            entry["chunks"] += 1
            if c.page not in entry["pages"]:
                entry["pages"].append(c.page)
        return list(summary.values())

    def search_bm25(
        self,
        query: str,
        top_k: int = 4,
        seen_ids: set[str] | None = None,
    ) -> SearchResult:
        if not self._bm25 or not query.strip():
            return SearchResult(hits=[], skipped_seen=0)

        q_tokens = tokenize_bm25(query)
        if not q_tokens:
            return SearchResult(hits=[], skipped_seen=0)

        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1]
        return self._select_unseen(ranked_indices, scores, top_k, seen_ids, source="bm25")

    def search_dense(
        self,
        query: str,
        top_k: int = 4,
        seen_ids: set[str] | None = None,
    ) -> SearchResult:
        if len(self.chunks) == 0 or not query.strip():
            return SearchResult(hits=[], skipped_seen=0)

        q_vec = self.embedder.embed_texts([query])[0]
        scores = self.embeddings @ q_vec
        ranked_indices = np.argsort(scores)[::-1]
        return self._select_unseen(ranked_indices, scores, top_k, seen_ids, source="dense")

    def search_hybrid_rrf(
        self,
        query: str,
        top_k: int = 5,
        seen_ids: set[str] | None = None,
        rrf_k: int = 60,
    ) -> SearchResult:
        """Reciprocal Rank Fusion (RRF) over BM25 and Dense rankings (used by One-Pass baseline)."""
        candidate_pool = min(len(self.chunks), max(top_k * 3, 15))
        bm25_res = self.search_bm25(query, top_k=candidate_pool, seen_ids=None)
        dense_res = self.search_dense(query, top_k=candidate_pool, seen_ids=None)

        fused_scores: dict[int, float] = {}
        for rank, hit in enumerate(bm25_res.hits, start=1):
            idx = self._id_to_idx[hit.chunk.chunk_id]
            fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        for rank, hit in enumerate(dense_res.hits, start=1):
            idx = self._id_to_idx[hit.chunk.chunk_id]
            fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
        hits: list[SearchHit] = []
        skipped = 0
        for idx, score in ordered:
            chunk = self.chunks[idx]
            if seen_ids and chunk.chunk_id in seen_ids:
                skipped += 1
                continue
            hits.append(SearchHit(chunk=chunk, score=float(score), source="hybrid_rrf"))
            if len(hits) >= top_k:
                break
        return SearchResult(hits=hits, skipped_seen=skipped)

    def read_adjacent_chunks(
        self,
        chunk_id: str,
        window: int = 1,
        seen_ids: set[str] | None = None,
    ) -> SearchResult:
        """Expands context around `chunk_id` within the same document without re-querying."""
        idx = self._id_to_idx.get(chunk_id)
        if idx is None:
            return SearchResult(hits=[], skipped_seen=0)

        target_doc = self.chunks[idx].doc_name
        lo = max(0, idx - window)
        hi = min(len(self.chunks), idx + window + 1)

        hits: list[SearchHit] = []
        skipped = 0
        for i in range(lo, hi):
            c = self.chunks[i]
            if c.doc_name != target_doc:
                continue
            if seen_ids and c.chunk_id in seen_ids:
                skipped += 1
                continue
            hits.append(SearchHit(chunk=c, score=1.0, source="adjacent"))
        return SearchResult(hits=hits, skipped_seen=skipped)

    def _select_unseen(
        self,
        ranked_indices: np.ndarray,
        scores: np.ndarray,
        top_k: int,
        seen_ids: set[str] | None,
        source: str,
    ) -> SearchResult:
        hits: list[SearchHit] = []
        skipped = 0

        for idx_raw in ranked_indices:
            idx = int(idx_raw)
            score = float(scores[idx])
            if source == "bm25" and score <= 0.0 and len(hits) > 0:
                break
            chunk = self.chunks[idx]
            if seen_ids and chunk.chunk_id in seen_ids:
                skipped += 1
                continue
            hits.append(SearchHit(chunk=chunk, score=score, source=source))
            if len(hits) >= top_k:
                break

        return SearchResult(hits=hits, skipped_seen=skipped)
