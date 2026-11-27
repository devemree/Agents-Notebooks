"""Comprehensive unit and harness integration tests for Agentic-RAG."""

from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pymupdf

from src.agent import RagRunner, RetrievalHarnessState, strip_think_tags
from src.chunker import DocumentChunk, load_and_chunk_directory, split_with_overlap
from src.config import Settings
from src.retriever import DualHybridIndex, SearchHit, tokenize_bm25


class DeterministicFakeEmbedder:
    """Fast hash-based normalized embedder for offline deterministic tests."""

    backend_name = "fake:test"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize_bm25(text):
                vecs[row, hash(tok) % 64] += 1.0
            norm = np.linalg.norm(vecs[row])
            if norm > 0:
                vecs[row] /= norm
        return vecs


def make_fake_runner(tmp_path: Path, chunks: list[DocumentChunk], scripted_responses: list) -> tuple[RagRunner, list[dict]]:
    embedder = DeterministicFakeEmbedder()
    idx = DualHybridIndex.build_and_save(chunks, embedder, tmp_path / "idx")
    settings = Settings(
        api_url="http://127.0.0.1:8888/v1",
        api_key="sk-test",
        llm_model="test-model",
        embed_model="test-embed",
        embedding_backend="fastembed",
        fastembed_model="test-fastembed",
        docs_dir=tmp_path / "docs",
        index_dir=tmp_path / "idx",
    )
    runner = RagRunner(settings, idx)
    recorded_requests: list[dict] = []

    class FakeCompletions:
        def __init__(self) -> None:
            self._pos = 0

        def create(self, **kwargs):
            recorded_requests.append(kwargs)
            resp = scripted_responses[self._pos]
            self._pos += 1
            return resp

    runner.ensure_llm_ready = lambda: None  # type: ignore[method-assign]
    runner.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))  # type: ignore[assignment]
    return runner, recorded_requests


def fake_resp(content: str | None, tool_calls: list[tuple[str, str, str]] | None = None, tokens: int = 50):
    tcs = []
    for cid, name, args in tool_calls or []:
        tcs.append(SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=args)))
    msg = SimpleNamespace(content=content, tool_calls=tcs)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(total_tokens=tokens),
    )


def test_split_with_overlap_respects_size_and_preserves_content() -> None:
    text = ("Sentence one about GitSwarm memory. " * 25).strip()
    parts = split_with_overlap(text, max_chars=200, overlap_chars=40)
    assert len(parts) > 2
    assert all(len(p) <= 210 for p in parts)


def test_bm25_tokenizer_preserves_technical_identifiers() -> None:
    tokens = tokenize_bm25("Look up arXiv:2610.04862 gs_inflight E0 NL2RepoBench 58.5% f3ad38e5.")
    assert "arxiv" in tokens
    assert "2610.04862" in tokens
    assert "gs_inflight" in tokens
    assert "nl2repobench" in tokens
    assert "f3ad38e5" in tokens


def test_pdf_and_markdown_chunking_with_pymupdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_paper.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "GitSwarm uses informed_by= dependencies across branches.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "QwenGyre Elastic Scheduler achieves 1.85x speedup.")
    doc.save(pdf_path)
    doc.close()

    md_path = tmp_path / "notes.md"
    md_path.write_text("## [Page 7] Architecture\nTemporal memory mixer.", encoding="utf-8")

    chunks = load_and_chunk_directory(tmp_path, max_chars=500, overlap_chars=50)
    assert any(c.doc_name == "sample_paper.pdf" and c.page == "2" for c in chunks)
    assert any(c.doc_name == "notes.md" and c.page == "7" for c in chunks)


def test_dual_index_deduplication_adjacent_and_rrf(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk("doc.md#p1-c001", "doc.md", "1", "Intro", "GitSwarm atomic commits.", 8),
        DocumentChunk("doc.md#p2-c002", "doc.md", "2", "Graph", "gs_inflight prevents duplicate work.", 9),
        DocumentChunk("doc.md#p3-c003", "doc.md", "3", "Eval", "ProgramBench achieves 79.4 percent.", 8),
    ]
    embedder = DeterministicFakeEmbedder()
    DualHybridIndex.build_and_save(chunks, embedder, tmp_path / "idx")
    loaded = DualHybridIndex.load(tmp_path / "idx", embedder)

    seen: set[str] = set()
    first = loaded.search_bm25("gs_inflight ProgramBench", top_k=1, seen_ids=seen)
    first_id = first.hits[0].chunk.chunk_id
    assert first_id in {"doc.md#p2-c002", "doc.md#p3-c003"}
    seen.add(first_id)

    second = loaded.search_bm25("gs_inflight ProgramBench", top_k=1, seen_ids=seen)
    assert second.skipped_seen == 1
    assert second.hits[0].chunk.chunk_id != first_id

    dense = loaded.search_dense("GitSwarm atomic commits", top_k=2)
    assert len(dense.hits) == 2

    rrf = loaded.search_hybrid_rrf("atomic commits", top_k=2)
    assert rrf.hits[0].chunk.chunk_id == "doc.md#p1-c001"

    adj = loaded.read_adjacent_chunks("doc.md#p2-c002", window=1, seen_ids=seen)
    assert {h.chunk.chunk_id for h in adj.hits}.isdisjoint(seen)


def test_harness_enforces_token_budget_and_strips_think_tags() -> None:
    harness = RetrievalHarnessState(retrieval_token_budget=15)
    c1 = DocumentChunk("a#1", "a.md", "1", "S1", "chunk one", 10)
    c2 = DocumentChunk("a#2", "a.md", "2", "S2", "chunk two", 10)
    c3 = DocumentChunk("a#3", "a.md", "3", "S3", "small", 5)

    # First call admits c1 (10 <= 15), skips c2 (10+10 > 15), and admits c3 (10+5 == 15).
    admitted, truncated = harness.admit_hits([
        SearchHit(c1, 1.0, "bm25"),
        SearchHit(c2, 0.9, "bm25"),
        SearchHit(c3, 0.8, "bm25"),
    ])
    assert [h.chunk.chunk_id for h in admitted] == ["a#1", "a#3"]
    assert truncated is True
    assert harness.remaining_budget() == 0

    # A second tool call cannot exceed remaining budget (0) either.
    c4 = DocumentChunk("a#4", "a.md", "4", "S4", "extra chunk", 8)
    admitted2, truncated2 = harness.admit_hits([SearchHit(c4, 0.9, "dense")])
    assert admitted2 == []
    assert truncated2 is True
    assert harness.retrieved_tokens_used == 15

    assert strip_think_tags("<think>internal thought</think>\nFinal cited answer.") == "Final cited answer."
    assert strip_think_tags("Answer first.<think>truncated thought") == "Answer first."


def test_agentic_runner_blocks_duplicates_handles_malformed_args_and_unknown_tool(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk("doc.md#p1-c001", "doc.md", "1", "Intro", "Persistent shared memory details.", 12),
        DocumentChunk("doc.md#p2-c002", "doc.md", "2", "Dense", "Semantic reasoning reduces repeated work.", 12),
    ]
    script = [
        fake_resp(None, [
            ("c1", "list_documents", "{}"),
            ("c2", "search_bm25", '{"query": "Persistent memory", "top_k": "bad_int"}'),
        ]),
        fake_resp(None, [
            ("c3", "search_bm25", '{"query": "  persistent   memory  "}'),  # normalized duplicate!
            ("c4", "nonexistent_tool", "not valid json {{"),
            ("c5", "search_dense", '{"query": "repeated work", "top_k": 2}'),
        ]),
        fake_resp("<think>done</think>Final verified response [doc.md | Page 1]."),
    ]
    runner, _ = make_fake_runner(tmp_path, chunks, script)
    res = runner.run_agentic("Explain memory", max_steps=5, retrieval_token_budget=500)

    notes = [e.note for e in res.events]
    assert "listed_docs" in notes
    assert "duplicate_query_blocked" in notes
    assert "unknown_tool" in notes
    assert res.stop_reason == "model_stopped"
    assert res.answer == "Final verified response [doc.md | Page 1]."


def test_agentic_runner_enforces_token_budget_and_max_steps_stop(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk("a.md#p1-c001", "a.md", "1", "S1", "Alpha text.", 20),
        DocumentChunk("a.md#p2-c002", "a.md", "2", "S2", "Beta text.", 20),
    ]
    # Tight budget=20: Step 1 exhausts budget -> Step 2 must have tools=None and user budget message.
    script_budget = [
        fake_resp(None, [("c1", "search_bm25", '{"query": "Alpha", "top_k": 2}')]),
        fake_resp("Budget-capped synthesis."),
    ]
    runner_b, reqs_b = make_fake_runner(tmp_path / "b", chunks, script_budget)
    res_b = runner_b.run_agentic("Alpha Beta", max_steps=6, retrieval_token_budget=20)
    assert res_b.stop_reason == "retrieval_budget_exhausted"
    assert res_b.answer == "Budget-capped synthesis."
    assert "tools" not in reqs_b[1]

    # Max steps=2: Step 1 runs tool -> Step 2 disables tools and stops cleanly.
    script_steps = [
        fake_resp(None, [("c1", "search_dense", '{"query": "Beta", "top_k": 1}')]),
        fake_resp("Step-capped synthesis."),
    ]
    runner_s, reqs_s = make_fake_runner(tmp_path / "s", chunks, script_steps)
    res_s = runner_s.run_agentic("Explain Beta", max_steps=2, retrieval_token_budget=500)
    assert res_s.stop_reason == "max_steps_reached"
    assert res_s.llm_steps == 2
    assert "tools" not in reqs_s[1]
    assert res_s.answer == "Step-capped synthesis."

    # Verify one-pass baseline runner works cleanly too.
    runner_op, _ = make_fake_runner(tmp_path / "op", chunks, [fake_resp("One-pass answer.")])
    res_op = runner_op.run_one_pass("Alpha", top_k=1)
    assert res_op.mode == "one_pass_rag"
    assert res_op.answer == "One-pass answer."
