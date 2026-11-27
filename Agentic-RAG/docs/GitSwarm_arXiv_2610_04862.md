# GitSwarm: Decentralized Compounding Inference

**Source:** `arXiv:2610.04862v1 [cs.AI] 4 Oct 2026`  
**Authors:** Vedant Shah, Ankur Samanta, Paras Dahal, Mikhail Plekhanov, Carole-Jean Wu, Scott Yih, Remi Munos, Rob Fergus, Jakob Foerster, Ruslan Salakhutdinov, Sanjeev Arora, Jason Weston, Aaron Courville, Anirudh Goyal (Meta Superintelligence Labs, Mila, Université de Montréal, Columbia, CMU, Princeton)

## [Page 1] Abstract & Introduction
- **Core Paradigm — Compounding Inference:** Organizing inference-time computation so that intermediate work (partial solutions, experimental findings, negative/unsuccessful approaches) persists and can be inspected, extended, combined, or challenged by subsequent computation rather than disappearing when an episode terminates.
- **GitSwarm Overview:** Asynchronous system in which homogeneous workers independently decide how to advance a task while collaborating over a shared, branchable Git repository acting as structured persistent memory. Atomic commits preserve intermediate artifacts, while explicit semantic dependencies (`informed_by=`) record cross-branch influence. No central intellectual planner assigns tasks or roles.
- **Headline Results:**
  - **IMOProofBench-Advanced:** Solves all **30/30** problems in one run using GPT-5.5.
  - **ProgramBench:** Achieves **79.4%** mean score vs **65.1%** for the strongest reported baseline (Forced Codex) under comparable compute budget.
  - **Neural Architecture Research:** Improves upon starting baselines on **Residual Matrix Transformer (RMT)**, **Looped Transformer**, and **NanoChat**.
  - **Accumulation Metrics:** On ProgramBench, **94.7%** of contributions are subsequently built upon, and the selected solution's transitive ancestry covers **82–93%** (specifically **81.6–92.6%**) of the contribution graph.

## [Page 2] Architecture Schematic & Benchmark Overview
- **5-Step Worker Workflow (Figure 1):** (1) Inspect the repo (`20 commits, 4 lineages`), (2) Scope a contribution, (3) Pick parent commits (including refuted commits with salvageable bounds), (4) Do the work, (5) Publish commit or abstain.
- **State Separation:** Distinguishes the physical repository state (`Git parent`) from semantic dependencies (`informed_by=`).
- **Evaluation Regimes:**
  - *Long-horizon problem solving:* IMOProofBench-Advanced (under 1M output tokens with Codex GPT-5.5-High) and ProgramBench (79.39% vs 65.12% Forced Codex on 50 stratified tasks, worker concurrency 5).
  - *Sustained experimental research:* Open-ended GPU-backed ML research (RMT, Looped Transformer, NanoChat).

## [Page 3] Section 2 — Design Principles & Shared Computation Graph
- **Three Properties of Shared Memory (Section 2.1):**
  1. **Persistence:** Intermediate discoveries survive their authors.
  2. **Branchability:** Competing approaches develop without prematurely committing to one solution.
  3. **Attribution:** Subsequent workers identify dependencies between contributions across branches.
- **Computation Graph Formulation (Section 2.2):** Task `q`, model `p_theta`, budget `B` charged episodes, immutable root `v_0`. Graph `G_t = (V_t, E_t)`:
  - Each accepted commit `v_i` has physical parent `p_i in V_{i-1}` and mandatory declared semantic sources `U_i subseteq V_{i-1}` in `informed_by=` (`p_i in U_i`).
  - Edge set: `E_t = {(p_i, v_i)} U {(u, v_i) : u in U_i \ {p_i}}` (Equation 1). Allows inheriting one branch while reusing discoveries from others without Git merges.

## [Page 4] Sections 2.3–2.5 — Asynchronous Worker Protocol, Live State & Decentralized Readout
- **Asynchronous Worker Protocol (Section 2.3):** Budget `B` charged episodes, max concurrency `C`. Homogeneous workers in isolated Git worktrees select one of three terminal actions:
  1. **Contribute:** Publish one validated atomic commit (enforces structural/publication requirements, not answer correctness).
  2. **Nominate:** Select an existing candidate commit and publish a separate rationale-bearing nomination record without modifying the candidate.
  3. **Abstain:** Terminate without publication when no useful non-redundant work exists. Voluntary abstentions trigger worker replacement without consuming budget `B` (though still spending inference tokens).
- **Live Swarm Interfaces (Section 2.4):**
  - `gs_dashboard`: Reports remaining worker budget, in-flight workers, nomination tally (for research tasks: GPU/CPU/job usage, utilization warnings, best validation score).
  - `gs_inflight`: Public activity log announcing worker scope (`Gap`, `Deliverable`, `Success`, `Abort`), progress updates, and visible uncommitted changes so peers avoid duplicate work.
- **Decentralized Readout (Section 2.5):** No privileged final judge; selects candidate `v* = argmax_{v in V_cand} sum_i I[c_i = v]` (Equation 2) with deterministic lexicographic commit-SHA tie-breaking.

## [Page 5] Section 3.1 — Experimental Setup
- **Benchmarks:** IMOProofBench-Advanced (30 math proof problems) and ProgramBench (fixed 50-task subset out of 200; plus 9 dev tasks and 6 dev proof problems).
- **Models & Baselines:** Gemini-3.1-Pro, GPT-5.5-High (Codex), default GPT-5.5; compared against `Forced` single-agent baselines (repeatedly prompted *"Keep working..."* on bash, mini-SWE-agent, or Codex CLI). Concurrency `C = 5` for problem solving.
- **Budgets:** ProgramBench `B in {100, 200, 300, 500}`; Proof `B in {20, 40, 80, 120, 160}`.
- **Coordination Tool Trace Example (Figure 2):** `gs_dashboard` showing `val_loss=3.9004` best protected dev commit; `gs_inflight inspect w0101` showing `announce` + `update` progress logs before commit.

## [Page 6] Section 3.2 — Inference-Time Scaling & Benchmark Performance
- **ProgramBench Results (50 tasks):**
  - GitSwarm (Codex GPT-5.5-high): improves monotonically from **73.1%** (`B=100`) to **79.4%** (`B=500`).
  - GitSwarm (base GPT-5.5): **64.6%** (`B=100`) to **71.2%** (`B=300`).
  - Forced Codex baseline: plateaus between **63.1%** and **65.1%**.
- **IMOProofBench-Advanced Results (30 problems, 7/7 full score):**
  - GitSwarm (Gemini-3.1-Pro): improves from **23.3** (`B=20`) to **29.0** (`B=160`), non-monotonic dip at `B=80`.
  - Baselines (Gemini-3.1-Pro): Forced mini-SWE-agent reaches **23**, Forced bash agent reaches **26.5**.
  - GitSwarm (GPT-5.5-high): **28/30** at `B=20`, **30/30** at `B=40` and `B=80` (note: Best-of-N with oracle verifier also saturates at lower tokens).

## [Page 7] Section 3.3 — Residual Matrix Transformer (RMT) & Looped Transformer
- **Residual Matrix Transformer (RMT):** Matrix-valued residual stream, <=350M params, 1.3B OpenWebText token budget, 12 Codex (`GPT-5.6-sol xHigh`) workers for 72h on 8-GPU H200 node (8-GPU or 4-GPU allocations).
  - Held-out losses: **2.890** (8-GPU swarm) and **2.894** (4-GPU swarm) vs **3.147** reference (all at 1.3B tokens).
  - Forced GPT-5.6-sol reaches 2.927 using 3.0B tokens; Codex reaches 2.690 using 10.1B tokens (mostly width/budget scaling).
  - **Key Reuse Episode:** A failed single-previous-token memory idea was revisited **49.5 hours** later by another worker who generalized it into a multi-lag temporal mixer (`1, 2, 4, 8` tokens). 4 of 6 mechanisms in the final 8-GPU model came from side branches; declared dependencies span **24 commits by 24 workers**.
  - **Seeded Cross-Pollination Run:** Seeded from winning commits of 3 independent runs -> reduced dev loss from **2.909** to **2.898** in ~28h.
- **Looped Transformer (Huginn 308M):** Weight-tied recurrence, <=350M unique params, 12 Codex (`GPT-5.5 High`) workers, 48h budget (evaluated at 26h).
  - Protected-dev loss: **3.187** vs **3.265** reference, **3.274** direct GPT, **3.479** Codex.
  - Winning change: replaces linear recurrent input adapter with a gated feed-forward network (parameter-matched control retains two-thirds gain at **3.212**).
  - **False Rejection Recovery:** Winning adapter was initially rejected after 128-example evaluation; other workers re-checked on 512 examples and full 4,873-example dev set (`128` misranked **5 of 12** pairs vs 1 at `512`).

## [Page 8] Section 3.3 (NanoChat) & Section 3.4 (Evidence for Compounding Computation)
- **Looped Transformer Trace Metrics:** Winning commit declares **89 commit dependencies**; 395 architectural experiments across 12 families; **74%** of negative architectural results were later cited.
- **NanoChat:** Starting from 50.3M model, 5-minute GPU training clock per candidate, validation BPB (lower is better), 16 H200/GB300 GPUs over 24 active hours.
  - **GPT-6-Astra + GB300 (20 workers):** Reduces BPB from **0.993** (`0.992692`) to **0.905** (`0.905235`) across **1,465** successful evaluations. Model grows to **1.72B** parameters (`1,723.9M`, primarily shared hashed bigram/trigram lexical table).
  - **Failure Recovery:** Separate trigram tables failed early; 21 active hours later another worker reused their causal hash inside a shared table and enlarged it into the 24h incumbent. **70.1%** of negative-labelled commits in the first 24h are cited later.
- **Section 3.4 Declared Reuse:** Workers cite earlier contributions in **99.9%** of ProgramBench episodes and **96.2%** of IMOProofBench episodes; **94.7%** (ProgramBench) and **44.4%** (IMOProofBench) of published contributions are later built upon.

## [Page 9] Section 3.4 — Selected-Solution Ancestry & Artifact Consumption
- **Selected-Solution Ancestry:**
  - **ProgramBench:** Winner's transitive ancestry covers **81.6–92.6%** of the graph (`~25%` via physical Git parent, majority via cross-branch `informed_by=` edges).
  - **IMOProofBench-Advanced:** Winner's ancestry covers **21.3–33.0%** because valid proofs appear early and later workers verify/nominate rather than extend.
- **Artifact Consumption (Execution Traces):**
  - ProgramBench: **79.9–82.5%** of eligible voluntary artifact bundles are actively reused across branches.
  - IMOProofBench: Workers open **583 of 759** computational probe bundles; **172** executed/adapted with citation; **52** enter winner ancestry.
  - Protocol files (`MY_THOUGHTS.md`, `EVALUATION.md`) accessed in **98–99%** of eligible revisions.

## [Page 10] Sections 3.4–3.5 — Collaboration Workflows & Adaptive Coordination
- **ProgramBench (`ffmpeg` B100, Figure 8):** Winner transitive ancestry reaches **83.7%** of contribution graph.
- **Emergent Collaboration Workflows without Assigned Roles (Figure 9):**
  - *Late integration (`delta`, B100):* Separate branches improve subsystems independently and integrate at ~80% progress; winner at 92%.
  - *Search-and-pivot (`cheat`, B500):* First 35% focuses on CLI/YAML/config, then bursts into 4 renderer experiments (JSON, palettes, Go, HTML/XML) and pivots to renderer lineage until synthesis.

## [Page 11] Section 3.5 — Worker Activity, Abstention, Selective History & Design Tradeoffs
- **Winner Creation Timing:**
  - ProgramBench: Final winner first appears late at **93.1–98.0%** median progress.
  - IMOProofBench: Final winner appears early at **8.6–17.5%** median progress; candidate selection rises from **44.2%** (`B=20`) to **69.7%** (`B=160`).
- **Redundancy Abstention & Selective Inspection:**
  - **~1 in 6** ProgramBench workers abstains due to redundant/in-flight overlap vs **<2.7%** on IMOProofBench.
  - Workers inspect a bounded **5–7 candidate commits** (ProgramBench) or **~3 commits** (IMOProofBench), rather than reading the entire growing repo.
- **Design Tradeoffs (9 dev ProgramBench tasks, `GPT-5.5`, `B=50`, `C=5`):**
  - Asynchronous + Decentralized nomination (default): **62.06 +- 2.44%** score in **38.0 min**.
  - Synchronous waves: **63.11 +- 0.58%** (`+1.05 pp`) in **49.3 min** (`1.30x` runtime).
  - Central selector: **64.40 +- 1.49%** in **34.9 min**; Central aggregator: **58.19 +- 4.53%** in **43.9 min**.

## [Page 12–13] Sections 4–5 — Limitations, Causal Attribution & Conclusion
- **Causal Attribution Caveat:** `informed_by=` and trace reads prove observed reuse rather than isolating causal performance gains (ablation via matched-compute resume is needed).
- **Computational Overhead:** Input tokens grow as repos expand; abstentions and failing GPU evaluations spend tokens/time before aborting.
- **Dual-Use Ethics:** Isolated Git worktrees with no internet access; program reconstruction and automated AI R&D warrant pre-deployment behavioral auditing.

## [Page 21–23] Appendix A–B — System Comparison & ProgramBench 50-Task Evaluation Subset
- **Table 1 & Table 2 Comparisons:** GitSwarm satisfies all 7 properties (*shared memory, durable branches, self-directed, no fixed roles, async workers, cross-branch deps, separate sources*) compared to MetaGPT, AutoGen, AgentGit, CAID, SwarmResearch.
- **Table 3 ProgramBench Evaluation Subset (50 tasks):** 26 Rust (e.g., `ripgrep`, `xsv`, `tokei`, `delta`, `onefetch`), 11 Go, 8 C (e.g., `ffmpeg`, `jq`, `sqlite`, `lua`), 3 C++ (`gromacs`, `gdal`, `halite`), 1 Haskell (`pandoc`), 1 Java (`ditaa`).

## [Page 23–28] Appendix C — Controlled Tests of Substrate Properties (`Gemini-3.1-Pro`)
1. **C.1 Persistence — Hidden Rulebook:** `P` target chains of depth `D` modulo 997 (`Q = P(D+1)` records). Shared persistent memory achieves **~100%** relevant-record coverage across growing `P` and `D`, vs **70–75%** (`B=2` independent) and **20–23%** (`k=4` short independent) despite baselines having `4Q/3` total query budget.
2. **C.2 Branchability — Hidden Maze:** Tree depth `D in {4,6,8,10}`, branching `N in {2,4,6,8}`. Branch-native checkpoint restoration (`checkpoint.json`) slashes repeated-move fraction dramatically vs flat persistent memory (`memory/paths.jsonl`).
3. **C.3 Attribution — Retracted Evidence:** Traces invalidation when an intermediate source (`Lab Saffron`) is retracted. Explicit attribution metadata (`producer`, `parent IDs`) keeps fraction of archive read near ~20% across depth `L=3..6` and ambiguity `A=2..8`, whereas without attribution archive reading climbs up to ~75%+.

## [Page 30–39] Appendix E — Detailed AutoResearch Records
- **Table 6 (Best RMT 8-GPU Mechanisms):** Depth-scaling fix, Tied embeddings, SwiGLU feed-forward, Cross-head router, Wider attention (`16->32->64`), Temporal memory mixer (`1, 2, 4, 8` lags).
- **Table 7 (19 RMT Idea Families, 120 commits):** 6 adopted in final model, 7 refuted, 2 stalled when combined, 2 inconclusive, 1 superseded (`Differential attention`), 1 controls.
- **Table 8 (RMT Origins):** `SwiGLU` (0.8h side -> 5.9h main), `Cross-head router` (5.2h side -> 34.6h), `Wider attention` (8.2h -> 53.1h), `Temporal memory mixer` (50.8h generalizing 1.2h failure -> 65.9h).
- **Table 9 (Looped Transformer 12 Families, 395 commits):** `Feed-forward re-injection adapter` (13 commits, 0 neg, 20 evals -> Final model). `Gate on recurrent state` led early then vanished at `124M/188M`. `128 -> 512 -> 4,873` evaluation funnel emerged autonomously.
- **Appendix E.4 (NanoChat Incumbent at 24h):** Width `512->768`, 8 x `96-d` heads, local windows `1024->512`, back-loaded MLP (4x first 4 layers, 8x last 4 layers), 2,097,152-row shared hashed bigram/trigram table (`1,610.6M` of `1,723.9M` total params), pre-RoPE QK-norm, `0.5` residual multiplier. Verification worker `w1456` recorded 4.64% peak memory drop (`88,331.6 -> 84,233.8 MB`). Worker `w0033` avoided duplicate `depth-10 head-dim-64` GPU run via `gs_inflight`.

## [Page 40–54] Appendices F–G — Voluntary Artifacts, Abstention Calibration & Coordination Telemetry
- **Table 10 Voluntary Artifact Categories:**
  - *ProgramBench:* Captured evidence (`n=957`, 66% accessed, 56% winner-linked), Human-readable findings (`n=5,054`, 73% accessed, 50% winner-linked), Exploratory probe (`n=3,238`, 97% accessed, 92% reused, 87% winner-linked), Validation harness (`n=2,416`, 96% accessed, 90% reused, 84% winner-linked), Input fixture (`n=424`, 82% accessed, 70% reused, 51% winner-linked), Artifact documentation (`n=225`, 64% accessed, 62% winner-linked).
  - *IMOProofBench:* Computation or probe (`n=759`), Captured evidence (`n=7`), Auxiliary proof note (`n=42`), Proof-edit aid (`n=15`), Other (`n=40`).
- **Appendix G.4 Redundancy Audit (Figure 28):** **94.9%** (`1,349 / 1,421`) of reviewed ProgramBench abstentions were *Justified*; **97.1%** (`407 / 419`) of committed-only collisions occurred asynchronously after the abstainer's episode had begun; ProgramBench abstainers consume ~6–7% of total tokens.
- **Appendix G.6 Full Tradeoffs Table (Table 13):** Comparing Async (`62.06%`, `38.0m`), Sync waves (`63.11%`, `49.3m`), Central selector (`64.40%`, `34.9m`), Central aggregator (`58.19%`, `43.9m`).
