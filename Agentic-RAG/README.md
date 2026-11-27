# Agentic RAG — When the Model Decides What to Retrieve (Part 16)

A standalone, 100% local Python implementation of **Agentic Retrieval** powered by **Unsloth Studio** (`Qwen3.5-4B-MTP-GGUF`) and zero-VRAM local embeddings (`fastembed`), contrasting traditional **One-Pass Hybrid RRF RAG** against an **Agentic Retrieval Control Loop**.

## Architecture

1. **Page-Aware Chunker (`src/chunker.py`):** Parses `.pdf` (via PyMuPDF), `.md`, and `.txt` files inside `docs/` with overlapping chunks preserving document name, page number, and section titles.
2. **Dual Hybrid Index (`src/retriever.py`):** Combines **BM25 (`rank_bm25`)** for exact lexical identifiers (`arXiv IDs`, tables, tool names, metrics) with **Dense Cosine Search** (`fastembed` CPU ONNX by default so `Qwen3.5-4B` stays pinned in GPU VRAM, or optional `unsloth/embeddinggemma-2-GGUF`).
3. **Production Retrieval Harness (`src/agent.py`):**
   - Model-selectable tools: `search_bm25`, `search_dense`, `read_adjacent_chunks`, `list_documents`.
   - **Seen-Chunk Deduplication:** Automatically filters out already-read chunks across follow-up queries.
   - **Duplicate Query Guard:** Blocks repeated identical tool queries and forces reformulation.
   - **Token & Step Budgets:** Caps retrieved context tokens (`--budget`) and iterations (`--max-steps`) to guarantee bounded termination.
4. **Included Research Corpus (`docs/`):**
   - `GitSwarm_arXiv_2610_04862.md` (*GitSwarm: Decentralized Compounding Inference*)
   - `QwenGyre_arXiv_2609_33848.md` (*QWENGYRE: An Elastic Reinforcement Learning Framework for Training XLong-Horizon Agents*)

## Quick Start

```powershell
cd Agentic-RAG

# 1. Run unit tests
.\.venv\Scripts\python.exe -m pytest -q

# 2. Index docs/ (GitSwarm + QwenGyre + any PDF you drop into docs/)
.\.venv\Scripts\python.exe -m src.main index

# 3. Side-by-side comparison: One-Pass Hybrid RRF vs Agentic Retrieval Loop
.\.venv\Scripts\python.exe -m src.main compare "Compare GitSwarm's ProgramBench vs IMOProofBench selected-solution ancestry percentages, and explain how QwenGyre's J_max=5 budget saves backward pass time."

# 4. Interactive REPL
.\.venv\Scripts\python.exe -m src.main repl
```
