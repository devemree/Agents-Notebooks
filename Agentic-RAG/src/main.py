"""CLI entrypoint for Agentic RAG (Part 16: Model-Driven Retrieval Loop)."""

import argparse
from pathlib import Path
import sys
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .agent import RagRunResult, RagRunner
from .chunker import load_and_chunk_directory
from .config import Settings, load_settings
from .retriever import DualHybridIndex, create_embedder


console = Console()


def build_index(settings: Settings, max_chars: int, overlap: int) -> DualHybridIndex:
    console.print(f"[cyan]Chunking documents from:[/cyan] {settings.docs_dir}")
    chunks = load_and_chunk_directory(
        settings.docs_dir, max_chars=max_chars, overlap_chars=overlap
    )
    console.print(
        f"[green]Extracted {len(chunks)} chunks.[/green] "
        f"Building embeddings with [yellow]{settings.embedding_backend}[/yellow]..."
    )
    embedder = create_embedder(settings)
    index = DualHybridIndex.build_and_save(chunks, embedder, settings.index_dir)
    console.print(
        f"[bold green]Index ready![/bold green] Saved {index.index_meta['num_chunks']} chunks "
        f"(dim={index.index_meta['embedding_dim']}) to {settings.index_dir}\n"
    )
    return index


def load_or_build_index(settings: Settings) -> DualHybridIndex:
    embedder = create_embedder(settings)
    try:
        return DualHybridIndex.load(settings.index_dir, embedder)
    except FileNotFoundError:
        return build_index(settings, max_chars=1100, overlap=180)


def render_result(result: RagRunResult, title: str) -> None:
    if result.events:
        table = Table(title=f"{title} — Retrieval Trajectory")
        table.add_column("Step", style="cyan", justify="right")
        table.add_column("Tool", style="yellow")
        table.add_column("Args", style="white")
        table.add_column("Chunks", style="green", justify="right")
        table.add_column("Skipped Seen", style="magenta", justify="right")
        table.add_column("+Tokens", style="blue", justify="right")
        table.add_column("Note", style="dim")

        for ev in result.events:
            table.add_row(
                str(ev.step),
                ev.tool,
                str(ev.args),
                str(ev.returned_chunks),
                str(ev.skipped_seen),
                str(ev.added_tokens),
                ev.note,
            )
        console.print(table)

    console.print(
        Panel(
            result.answer or "(no answer generated)",
            title=f"{title} ({result.elapsed_seconds:.2f}s | {result.stop_reason})",
            border_style="green" if result.mode == "agentic_rag" else "blue",
        )
    )
    console.print(
        f"[dim]Metrics -> steps={result.llm_steps} | tool_calls={result.tool_calls_count} | "
        f"unique_chunks={result.unique_chunks_read} | skipped_seen={result.deduped_chunks_skipped} | "
        f"retrieved_tokens={result.retrieved_tokens_used} | total_llm_tokens={result.total_llm_tokens}[/dim]\n"
    )


def render_comparison(one_pass: RagRunResult, agentic: RagRunResult) -> None:
    render_result(one_pass, "Baseline: One-Pass Hybrid RRF RAG")
    render_result(agentic, "Part 16: Agentic Retrieval Loop")

    comp = Table(title="Head-to-Head Summary: One-Pass vs. Agentic RAG")
    comp.add_column("Metric", style="bold cyan")
    comp.add_column("One-Pass Hybrid RRF", justify="right")
    comp.add_column("Agentic Loop (Part 16)", justify="right", style="green")

    comp.add_row("Elapsed Time (s)", f"{one_pass.elapsed_seconds:.2f}", f"{agentic.elapsed_seconds:.2f}")
    comp.add_row("LLM Calls", str(one_pass.llm_steps), str(agentic.llm_steps))
    comp.add_row("Tool Calls", str(one_pass.tool_calls_count), str(agentic.tool_calls_count))
    comp.add_row("Unique Chunks Read", str(one_pass.unique_chunks_read), str(agentic.unique_chunks_read))
    comp.add_row("Deduped Chunks Skipped", str(one_pass.deduped_chunks_skipped), str(agentic.deduped_chunks_skipped))
    comp.add_row("Retrieved Context Tokens", str(one_pass.retrieved_tokens_used), str(agentic.retrieved_tokens_used))
    comp.add_row("Total LLM Tokens", str(one_pass.total_llm_tokens), str(agentic.total_llm_tokens))
    console.print(comp)


def run_repl(runner: RagRunner, index: DualHybridIndex, max_steps: int, budget: int) -> None:
    console.print(
        Panel(
            "Commands: ask any question directly, `/compare <question>` for One-Pass vs Agentic, "
            "`/docs` to inspect indexed files, `exit` to quit.",
            title="Agentic RAG REPL",
            border_style="cyan",
        )
    )
    while True:
        try:
            raw = console.input("[bold green]RAG > [/bold green]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw:
            continue
        if raw.lower() in {"q", "quit", "exit"}:
            break
        if raw == "/docs":
            for doc in index.list_documents():
                console.print(f"• [yellow]{doc['doc_name']}[/yellow]: {doc['chunks']} chunks")
            continue
        if raw.startswith("/compare "):
            q = raw[len("/compare ") :].strip()
            render_comparison(
                runner.run_one_pass(q),
                runner.run_agentic(q, max_steps=max_steps, retrieval_token_budget=budget),
            )
            continue

        res = runner.run_agentic(raw, max_steps=max_steps, retrieval_token_budget=budget)
        render_result(res, "Part 16: Agentic Retrieval Loop")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part 16 Agentic RAG CLI (Unsloth Local)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Parse docs/ and build BM25 + Dense index")
    p_idx.add_argument("--chunk-size", type=int, default=1100)
    p_idx.add_argument("--overlap", type=int, default=180)

    p_ask = sub.add_parser("ask", help="Run Part 16 Agentic Retrieval Loop")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--max-steps", type=int, default=6)
    p_ask.add_argument("--budget", type=int, default=3500)

    p_base = sub.add_parser("baseline", help="Run traditional One-Pass Hybrid RRF RAG")
    p_base.add_argument("question", type=str)
    p_base.add_argument("--top-k", type=int, default=5)

    p_cmp = sub.add_parser("compare", help="Compare One-Pass RAG vs Agentic RAG side-by-side")
    p_cmp.add_argument("question", type=str)
    p_cmp.add_argument("--top-k", type=int, default=5)
    p_cmp.add_argument("--max-steps", type=int, default=6)
    p_cmp.add_argument("--budget", type=int, default=3500)

    p_repl = sub.add_parser("repl", help="Interactive Q&A mode")
    p_repl.add_argument("--max-steps", type=int, default=6)
    p_repl.add_argument("--budget", type=int, default=3500)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings(Path(__file__).resolve().parent.parent)

    if args.command == "index":
        build_index(settings, max_chars=args.chunk_size, overlap=args.overlap)
        return 0

    index = load_or_build_index(settings)
    runner = RagRunner(settings, index)

    if args.command == "ask":
        render_result(
            runner.run_agentic(
                args.question, max_steps=args.max_steps, retrieval_token_budget=args.budget
            ),
            "Part 16: Agentic Retrieval Loop",
        )
    elif args.command == "baseline":
        render_result(
            runner.run_one_pass(args.question, top_k=args.top_k),
            "Baseline: One-Pass Hybrid RRF RAG",
        )
    elif args.command == "compare":
        render_comparison(
            runner.run_one_pass(args.question, top_k=args.top_k),
            runner.run_agentic(
                args.question, max_steps=args.max_steps, retrieval_token_budget=args.budget
            ),
        )
    elif args.command == "repl":
        run_repl(runner, index, max_steps=args.max_steps, budget=args.budget)

    return 0


if __name__ == "__main__":
    sys.exit(main())
