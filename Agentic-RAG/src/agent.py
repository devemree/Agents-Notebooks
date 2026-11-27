"""Part 16 Agentic Retrieval Loop vs. Traditional One-Pass RAG Baseline."""

from dataclasses import dataclass, field
import json
import re
import time
from openai import OpenAI

from .config import Settings, ensure_unsloth_model_loaded
from .retriever import DualHybridIndex, SearchHit


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_tags(text: str | None) -> str:
    if not text:
        return ""
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    if "<think>" in cleaned:
        before, _, after = cleaned.partition("<think>")
        cleaned = before.strip() if before.strip() else after.strip()
    return cleaned


def safe_int(value: object, default: int, lo: int, hi: int) -> int:
    try:
        parsed = int(value) if value is not None else default
    except (TypeError, ValueError):
        parsed = default
    return max(lo, min(hi, parsed))


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_bm25",
            "description": (
                "Exact lexical BM25 keyword search over indexed document chunks. "
                "Best for exact identifiers, arXiv IDs, table names (e.g. 'Table 13'), "
                "function/tool names (e.g. 'gs_inflight'), exact numbers, or formulas. "
                "Already-seen chunks are automatically filtered out."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Focused keyword query."},
                    "top_k": {
                        "type": "integer",
                        "description": "Number of unseen chunks to return (1-6, default 4).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_dense",
            "description": (
                "Semantic vector similarity search over indexed document chunks. "
                "Best for conceptual questions, comparisons, causes/tradeoffs, and paraphrased topics. "
                "Already-seen chunks are automatically filtered out."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Semantic natural-language query."},
                    "top_k": {
                        "type": "integer",
                        "description": "Number of unseen chunks to return (1-6, default 4).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_adjacent_chunks",
            "description": (
                "Reads neighboring chunks immediately before and after a known `chunk_id` "
                "inside the same document when a retrieved snippet cuts off mid-explanation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chunk_id": {
                        "type": "string",
                        "description": "Exact chunk_id returned by a previous search.",
                    },
                    "window": {
                        "type": "integer",
                        "description": "Adjacent chunks on each side (1 or 2, default 1).",
                    },
                },
                "required": ["chunk_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "Lists all indexed document filenames, chunk counts, and available pages.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@dataclass
class AgentTraceEvent:
    step: int
    tool: str
    args: dict
    returned_chunks: int
    skipped_seen: int
    added_tokens: int
    note: str = ""


@dataclass
class RagRunResult:
    mode: str
    question: str
    answer: str
    elapsed_seconds: float
    llm_steps: int
    tool_calls_count: int
    unique_chunks_read: int
    deduped_chunks_skipped: int
    retrieved_tokens_used: int
    total_llm_tokens: int
    cited_chunk_ids: list[str] = field(default_factory=list)
    events: list[AgentTraceEvent] = field(default_factory=list)
    stop_reason: str = "completed"


@dataclass
class RetrievalHarnessState:
    """Enforces seen-chunk deduplication, query loop guardrails, and token budgets."""

    retrieval_token_budget: int = 3500
    seen_chunk_ids: set[str] = field(default_factory=set)
    seen_queries: set[tuple[str, str]] = field(default_factory=set)
    retrieved_tokens_used: int = 0
    deduped_chunks_skipped: int = 0

    def remaining_budget(self) -> int:
        return max(0, self.retrieval_token_budget - self.retrieved_tokens_used)

    def admit_hits(self, hits: list[SearchHit]) -> tuple[list[SearchHit], bool]:
        admitted: list[SearchHit] = []
        truncated_by_budget = False
        for hit in hits:
            cid = hit.chunk.chunk_id
            if cid in self.seen_chunk_ids:
                self.deduped_chunks_skipped += 1
                continue
            cost = hit.chunk.token_estimate
            would_exceed = self.retrieved_tokens_used + cost > self.retrieval_token_budget
            # Allow at least one initial chunk across the whole session even on ultra-tiny budgets.
            if would_exceed and len(self.seen_chunk_ids) > 0:
                truncated_by_budget = True
                continue
            self.seen_chunk_ids.add(cid)
            self.retrieved_tokens_used += cost
            admitted.append(hit)
        return admitted, truncated_by_budget


def format_hits_for_model(hits: list[SearchHit], remaining_budget: int, skipped: int) -> str:
    if not hits:
        return (
            f"NO_NEW_CHUNKS (skipped_already_seen={skipped}, remaining_retrieval_budget={remaining_budget} tokens). "
            "Try a different query formulation, switch between BM25 and dense search, or synthesize your final answer."
        )

    blocks = []
    for hit in hits:
        c = hit.chunk
        blocks.append(
            f"[chunk_id={c.chunk_id} | doc={c.doc_name} | page={c.page} | section={c.section} | score={hit.score:.4f} | tokens={c.token_estimate}]\n"
            f"{c.text}"
        )
    footer = (
        f"\n--- Harness Status: returned={len(hits)}, skipped_seen={skipped}, "
        f"remaining_retrieval_budget={remaining_budget} tokens ---"
    )
    return "\n\n".join(blocks) + footer


class RagRunner:
    """Runs both Traditional One-Pass RAG and Part 16 Agentic RAG against Unsloth Studio."""

    def __init__(self, settings: Settings, index: DualHybridIndex) -> None:
        self.settings = settings
        self.index = index
        self.client = OpenAI(base_url=settings.api_url, api_key=settings.api_key)

    def ensure_llm_ready(self) -> None:
        ensure_unsloth_model_loaded(
            self.settings.api_url,
            self.settings.api_key,
            self.settings.llm_model,
        )

    def run_one_pass(self, question: str, top_k: int = 5) -> RagRunResult:
        """Traditional RAG: single pre-generation Hybrid RRF lookup followed by one LLM call."""
        self.ensure_llm_ready()
        t0 = time.perf_counter()

        res = self.index.search_hybrid_rrf(question, top_k=top_k)
        context_text = format_hits_for_model(res.hits, remaining_budget=0, skipped=0)
        retrieved_tokens = sum(h.chunk.token_estimate for h in res.hits)

        system_prompt = (
            "You are a precise technical assistant answering strictly from the retrieved excerpts. "
            "Cite sources inline as `[doc_name | Page X]`. "
            "NEVER infer or guess definitions of undefined symbols, acronyms, or mechanisms; "
            "if retrieved excerpts omit part of the answer or symbol definitions, explicitly state what is missing."
        )
        user_prompt = f"Question:\n{question}\n\nRetrieved Context (One-Pass Top-{top_k}):\n{context_text}"

        resp = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )

        elapsed = time.perf_counter() - t0
        answer = strip_think_tags(resp.choices[0].message.content)
        total_tokens = int(resp.usage.total_tokens) if resp.usage and resp.usage.total_tokens else 0

        return RagRunResult(
            mode="one_pass_rag",
            question=question,
            answer=answer,
            elapsed_seconds=elapsed,
            llm_steps=1,
            tool_calls_count=1,
            unique_chunks_read=len(res.hits),
            deduped_chunks_skipped=0,
            retrieved_tokens_used=retrieved_tokens,
            total_llm_tokens=total_tokens,
            cited_chunk_ids=[h.chunk.chunk_id for h in res.hits],
            events=[
                AgentTraceEvent(
                    step=1,
                    tool="hybrid_rrf_pre_pass",
                    args={"query": question, "top_k": top_k},
                    returned_chunks=len(res.hits),
                    skipped_seen=0,
                    added_tokens=retrieved_tokens,
                )
            ],
            stop_reason="single_pass_completed",
        )

    def run_agentic(
        self,
        question: str,
        max_steps: int = 6,
        retrieval_token_budget: int = 3500,
    ) -> RagRunResult:
        """Part 16 Agentic Control Loop: model decides search strategy, follow-ups, and stopping."""
        self.ensure_llm_ready()
        t0 = time.perf_counter()
        harness = RetrievalHarnessState(retrieval_token_budget=retrieval_token_budget)

        system_prompt = (
            "You are an Agentic RAG investigator with control over your own retrieval loop.\n"
            "Strategy & Grounding rules:\n"
            "1. Start by decomposing multi-part or comparative questions into targeted searches.\n"
            "2. Choose `search_bm25` for exact names, IDs, table numbers, tool names, or metrics, "
            "and `search_dense` for conceptual explanations or paraphrased questions.\n"
            "3. Inspect returned chunks carefully; if evidence is incomplete or spans two documents, "
            "issue refined follow-up searches or call `read_adjacent_chunks`.\n"
            "4. Never repeat the exact same search query. Already-seen chunks are deduplicated automatically.\n"
            "5. STRICT GROUNDING: Report ONLY facts, numbers, and symbol meanings explicitly stated in retrieved chunks. "
            "NEVER guess what a symbol, variable (e.g., `B`, `E[d]`), or unretrieved mechanism stands for—if its definition is absent from the retrieved text, keep the raw identifier without inventing an explanation and state what was not retrieved.\n"
            "6. Stop searching once you have verified evidence, and cite `[doc_name | Page X]`."
        )

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        max_steps = max(2, int(max_steps))
        events: list[AgentTraceEvent] = []
        total_llm_tokens = 0
        tool_calls_count = 0
        steps_taken = 0
        answer = ""
        stop_reason = "model_stopped"
        budget_notice_sent = False

        for step in range(1, max_steps + 1):
            steps_taken = step
            budget_left = harness.remaining_budget()
            active_tools = None if budget_left <= 0 or step == max_steps else TOOL_SCHEMAS

            if budget_left <= 0 and tool_calls_count > 0 and not budget_notice_sent:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Retrieval token budget exhausted. Do not call any further tools. "
                            "Synthesize ONLY what is explicitly proven in the retrieved chunks with `[doc_name | Page X]` citations; "
                            "do NOT guess undefined symbol meanings or missing sections—explicitly state what could not be retrieved."
                        ),
                    }
                )
                stop_reason = "retrieval_budget_exhausted"
                budget_notice_sent = True
            elif step == max_steps and tool_calls_count > 0 and not budget_notice_sent:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Step budget reached. Do not call any further tools. "
                            "Synthesize ONLY what is explicitly proven in the retrieved chunks with `[doc_name | Page X]` citations; "
                            "do NOT guess undefined symbol meanings or missing sections—explicitly state what could not be retrieved."
                        ),
                    }
                )
                stop_reason = "max_steps_reached"

            kwargs: dict = {
                "model": self.settings.llm_model,
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": 1200,
            }
            if active_tools is not None:
                kwargs["tools"] = active_tools
                kwargs["tool_choice"] = "auto"

            resp = self.client.chat.completions.create(**kwargs)
            if resp.usage and resp.usage.total_tokens:
                total_llm_tokens += int(resp.usage.total_tokens)

            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                answer = strip_think_tags(msg.content)
                if answer or step == max_steps or budget_left <= 0:
                    break
                continue

            assistant_msg: dict = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in tool_calls:
                tool_calls_count += 1
                tool_name = tc.function.name
                try:
                    parsed = json.loads(tc.function.arguments or "{}")
                    args = parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    args = {}

                obs_text, evt = self._execute_tool(step, tool_name, args, harness)
                events.append(evt)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tool_name,
                        "content": obs_text,
                    }
                )

            if harness.remaining_budget() <= 0:
                stop_reason = "retrieval_budget_exhausted"

        elapsed = time.perf_counter() - t0
        return RagRunResult(
            mode="agentic_rag",
            question=question,
            answer=answer,
            elapsed_seconds=elapsed,
            llm_steps=steps_taken,
            tool_calls_count=tool_calls_count,
            unique_chunks_read=len(harness.seen_chunk_ids),
            deduped_chunks_skipped=harness.deduped_chunks_skipped,
            retrieved_tokens_used=harness.retrieved_tokens_used,
            total_llm_tokens=total_llm_tokens,
            cited_chunk_ids=sorted(harness.seen_chunk_ids),
            events=events,
            stop_reason=stop_reason,
        )

    def _execute_tool(
        self,
        step: int,
        tool_name: str,
        args: dict,
        harness: RetrievalHarnessState,
    ) -> tuple[str, AgentTraceEvent]:
        if harness.remaining_budget() <= 0 and tool_name in {"search_bm25", "search_dense", "read_adjacent_chunks"}:
            note = "budget_exhausted"
            return (
                "RETRIEVAL_BUDGET_EXHAUSTED: No remaining token budget for new chunks. "
                "Synthesize your final answer from the chunks already retrieved.",
                AgentTraceEvent(step, tool_name, args, 0, 0, 0, note=note),
            )

        if tool_name == "list_documents":
            docs = self.index.list_documents()
            payload = json.dumps(docs, indent=2)
            return payload, AgentTraceEvent(step, tool_name, args, 0, 0, 0, note="listed_docs")

        if tool_name in {"search_bm25", "search_dense"}:
            raw_query = str(args.get("query", "")).strip()
            norm_key = (tool_name, " ".join(raw_query.lower().split()))
            if norm_key in harness.seen_queries:
                return (
                    f"DUPLICATE_QUERY_BLOCKED: You already ran `{tool_name}` with '{raw_query}'. "
                    "Reformulate with different keywords, try the complementary search tool, or answer now.",
                    AgentTraceEvent(step, tool_name, args, 0, 0, 0, note="duplicate_query_blocked"),
                )
            harness.seen_queries.add(norm_key)

            top_k = safe_int(args.get("top_k"), default=4, lo=1, hi=6)
            res = (
                self.index.search_bm25(raw_query, top_k=top_k, seen_ids=harness.seen_chunk_ids)
                if tool_name == "search_bm25"
                else self.index.search_dense(raw_query, top_k=top_k, seen_ids=harness.seen_chunk_ids)
            )
            harness.deduped_chunks_skipped += res.skipped_seen
            admitted, truncated = harness.admit_hits(res.hits)
            added_tokens = sum(h.chunk.token_estimate for h in admitted)
            note = "budget_cap_trimmed" if truncated else ""
            text = format_hits_for_model(admitted, harness.remaining_budget(), res.skipped_seen)
            return text, AgentTraceEvent(
                step,
                tool_name,
                args,
                len(admitted),
                res.skipped_seen,
                added_tokens,
                note=note,
            )

        if tool_name == "read_adjacent_chunks":
            chunk_id = str(args.get("chunk_id", "")).strip()
            window = safe_int(args.get("window"), default=1, lo=1, hi=2)
            res = self.index.read_adjacent_chunks(
                chunk_id, window=window, seen_ids=harness.seen_chunk_ids
            )
            harness.deduped_chunks_skipped += res.skipped_seen
            admitted, truncated = harness.admit_hits(res.hits)
            added_tokens = sum(h.chunk.token_estimate for h in admitted)
            note = "budget_cap_trimmed" if truncated else ""
            text = format_hits_for_model(admitted, harness.remaining_budget(), res.skipped_seen)
            return text, AgentTraceEvent(
                step,
                tool_name,
                args,
                len(admitted),
                res.skipped_seen,
                added_tokens,
                note=note,
            )

        return (
            f"UNKNOWN_TOOL: '{tool_name}' is not registered.",
            AgentTraceEvent(step, tool_name, args, 0, 0, 0, note="unknown_tool"),
        )
