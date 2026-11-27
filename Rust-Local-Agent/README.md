# 🦀 Rust Local AI Agent (2026 SOTA Harness + Skill++ + WikiTrace + MCP)

A high-performance, 100% local autonomous AI agent written in **Rust (2024 Edition)** with **Tokio Async**, powered by **Unsloth Studio** (`Qwen3.5-4B-MTP-GGUF` & `LiquidAI/LFM3-Audio-2B-GGUF`) with zero cloud API fees.

## 🚀 Key Capabilities (November 2026 Architecture)

- **⚡ Hybrid Tool-Calling Engine:** Primary OpenAI-compatible native `tools` / `tool_calls` execution with automatic `<think>` separation, inference speed telemetry (`tok/s`, KV cache hits), loop detection, and a balanced-JSON ReAct text fallback (`--plain-react`).
- **🔄 Automatic Unsloth Model Loader:** Inspects `GET /v1/models` and automatically calls `POST /api/inference/load` when your configured GGUF model is unloaded.
- **🔬 Skill++ with Persistent Cache:** Implements contrastive negative boundary refinement (*"Do NOT use this for X; use <other_tool> instead"*) cached by library fingerprint in `.agent_state/skill_cache.json` (`--skill++`, `--force-refine`, and live REPL `/skill++`).
- **🧬 WikiTrace Evidence-Linked Memory (`arXiv:2611.14320`):** Extracts operational workspace insights only when strictly anchored to an observed execution step (`evidence_trace_id`, `evidence_tool`, `evidence_snippet`) in `.agent_state/memory.jsonl`.
- **🛡️ Frozen-Weights Failure Guardrails (`arXiv:2611.11342`):** Captures failing tool patterns in `.agent_state/failures.jsonl` and injects avoidance rules into future matching prompts without retraining the model.
- **📚 Learning by Doing (`arXiv:2611.01386`):** Compiles verified multi-step execution traces into reusable workflow skills in `.agent_state/compiled_skills.json`.
- **🔒 Workspace Sandbox & Tool Receipts:** Canonical workspace boundary enforcement prevents path traversal outside the project root. `Supervised` mode auto-approves read-only diagnostics and prompts before arbitrary shell commands (`--yolo` enables autonomous shell execution while blocking catastrophic patterns). Every call writes a receipt to `.agent_state/receipts.jsonl`.
- **🔌 Stdio MCP Client:** Drop an optional `mcp_servers.json` file in the workspace root to dynamically mount external MCP servers (`tools/list` + `tools/call`), automatically refined by Skill++.

## 🛠️ Built-in Tools

- `read_file(path)`: Reads a workspace file (UTF-8 safe truncation at 4000 bytes).
- `write_file(path, content)`: Creates or overwrites a workspace file inside the sandbox.
- `list_dir(path)`: Lists immediate directory entries.
- `search_files(query, path?)`: Fast recursive case-insensitive text search across workspace source files.
- `run_command(command)`: Executes PowerShell/shell commands inside the workspace under policy control.
- `web_search(query)`: Free live search via DuckDuckGo.
- `transcribe_audio(path)`: Local speech-to-text via `LiquidAI/LFM3-Audio-2B-GGUF`.

## ⚙️ Configuration (`.env`)

```env
UNSLOTH_API_URL=http://127.0.0.1:8888/v1
UNSLOTH_API_KEY=sk-unsloth-your-token-here
UNSLOTH_MODEL=unsloth/Qwen3.5-4B-MTP-GGUF
UNSLOTH_AUDIO_MODEL=LiquidAI/LFM3-Audio-2B-GGUF
```

## ▶️ Build, Test & Run

```bash
cd Rust-Local-Agent

# Run unit & integration test suite
cargo test

# One-shot task with Skill++ optimization (uses cache after first run)
cargo run -- --skill++ "Inspect Cargo.toml and list dependencies"

# Autonomous shell mode (YOLO) + forced Skill++ refresh
cargo run -- --force-refine --yolo "Run cargo test and summarize results"

# Interactive REPL mode (/skill++, /tools, /memory, /skills, q)
cargo run
```
