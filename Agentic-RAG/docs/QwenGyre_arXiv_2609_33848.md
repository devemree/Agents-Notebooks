# QWENGYRE: An Elastic Reinforcement Learning Framework for Training XLong-Horizon Agents

**Source:** `arXiv:2609.33848v1 [cs.LG] 27 Sep 2026`  
**Authors:** Weiqi Wang, Yuxin Zhou, Mouxiang Chen, Siyuan Zhang, Yi Zhang, Yuyan Luo, Zhiyu Yin, Chencan Wu, Jiemin Jiang, Wentao Yao, Chujie Zheng, JianWei Zhang (Alibaba Token Hub, USTC, Tsinghua University)

## [Page 1] Abstract & Overview
- **Problem Setting — XLong-Horizon Agentic RL:** Single rollout executions span hours, hundreds of model–environment interactions, and up to ~1M tokens per rollout. Online RL faces two bottlenecks:
  1. Severe long-tail execution variance and prolonged rollout delays cause massive GPU idling.
  2. Non-linear trajectory branching (context compaction, sub-agent delegation, retries) causes massive prefix redundancy and uneven weighting during training.
- **Solution — QWENGYRE:** End-to-end online RL framework with two core planes:
  1. **Elastic Scheduler:** Dynamically reallocates GPUs between rollout and training without interrupting running black-box harnesses.
  2. **Trajectory Processor:** Organizes branching token histories into trajectory trees (TITO), evaluates partial progress after timeouts, bounds trajectories (`J_max`), and masks shared prefixes once.
- **Headline Results:**
  - Scaled to **Qwen 3.8 2.4T** (700K tokens/rollout) on **NL2RepoBench**: improves pass rate from **52.5% to 58.5%** (+6.0% absolute gain) in **48 steps**, achieving **1.78×** speedup over Async and **1.21×** over Colocate.
  - Across workloads (`NL2RepoBench`, `DeepSWE`, `TerminalBench`), achieves up to **1.85×** speedup over Colocate and **1.78×** over Async.

## [Page 2–3] Sections 1–2 — Motivation, Group-Relative RL & Scheduling Challenges
- **Black-Box Harness Proxy:** Models are accessed via proxy rather than reimplementing evolving closed harnesses like Claude Code or Codex. Live harnesses cannot be arbitrarily checkpointed/paused; if model requests drop or stall, task outcomes break. Therefore GPU role transitions must reroute active inference requests cleanly.
- **Limitations of Baselines:**
  - *Colocate (HybridFlow, ReaL):* Alternates entire GPU pool between rollout and training; forces all GPUs to wait idle on the slowest straggler rollout tail.
  - *Async (AReaL, StreamRL):* Static GPU pool partition; fixed split prevents training GPUs from helping long rollouts and leaves rollout GPUs idle near completion.
- **Data Dispatch & Scheduling Staleness (Equations 1–2):**
  - Boundary dispatch queue depth: `Q_b = (phi + mu) * B` groups (`B` = batch size in groups, `mu` = training steps per burst, `phi >= 0` = extra dispatch).
  - Steady-state mean scheduling staleness: `E[d] = phi + (mu - 1) / 2`.
- **Trajectory & Reward Challenges (Section 2.3):** Context compaction rewrites prompts mid-run; sub-agents maintain isolated contexts. Naive concatenation corrupts conditioning context; naive flat averaging overweights multi-branch or multi-compaction executions. Missing evaluator scores must remain distinct from zero rewards.

## [Page 4–6] Sections 3–4 — Architecture & Elastic Scheduler
- **Resource Organization (Section 4.1):** Megatron for training, SGLang for rollout. Cluster divided into `K` elastic cells sharing identical training parallel layout (TP/PP/EP/CP contained inside each cell), plus optional standalone rollout pool (`C_s >= 0`).
  - Available rollout capacity with `k(t)` cells in training: `C_R(t) = C_s + (K - k(t)) * C_e` (Equation 3).
  - **Core cell** owns authoritative weights and optimizer state; **satellite cells** join dynamically via Mooncake Transfer Engine RDMA.
- **Waterlevel Control & Supply Check (Section 4.2, Equations 4–6):**
  - Tracks dispatched `d(t)`, launched `p(t)`, finished `f(t)` executions; rollout waterlevel `w(t) = d(t) - f(t)`.
  - Next cell moves Rollout -> Training (`R->T`) only when remaining rollout capacity covers active work `w(t) <= C_R(t) - C_e` (Equation 5) AND ready unassigned batch fraction reaches `rho_min * B` continuously for dwell window `tau`.
  - Switching latencies (Section 6.2): avg **8.52 s** (`Rollout -> Train`) and **3.46 s** (`Train -> Rollout`).
- **Harness-Preserving Transitions (Section 4.3):** Proxy pauses source admissions, reserves capacity on standalone/high-index rollout cells, transfers pinned KV-cache blocks via RDMA before canceling source request, then offloads SGLang weights/KV cache to load training buffers.
- **Streaming Training (Section 4.4):** `K - 1` prebuilt NCCL prefix communication groups; shared micro-step queue consumed atomically by active training cells running continuous 1F1B pipelines so cells finish batches together despite staggered entry.

## [Page 7–8] Section 5 — Trajectory Processor (TITO, Partial Scoring & Sampling)
- **TITO & Tool-Call Restoration (Section 5.1):** Token-In Token-Out records exact prompt token IDs, output token IDs, and rollout behavior log-probs. Proxy caches original tool-call payloads by `call_id` to prevent spurious history prefix mismatches after harness reformatting/compaction.
- **Prefix-Sharing Trajectory Trees:** Divergent compactions and sub-agent calls create tree branches while preserving shared token segments and original conditioning context.
- **Partial Scoring (Section 5.2):** Harness timeouts (hitting execution time cap) preserve workspace state and still receive valid partial scores from task verifiers (e.g., unit tests or Qwen 3.7-Max evaluator). Overall timeouts (exceeding total evaluation deadline) are discarded.
- **Role-Priority Bounded Admission (Section 5.3, Equation 7):**
  - Only policy-sampled SGLang tokens carry loss (system/user/tool/harness summaries are masked).
  - Up to `J_max` (default `J_max = 5`) leaves admitted per execution using strict priority:
    `main > main-summary > sub-agent > sub-agent-summary` (Equation 7).
  - Selecting a leaf masks its entire root-to-leaf path so **shared prefix targets contribute gradient signal at most once**, while preserving context.

## [Page 8–10] Section 6.1–6.2 — Experimental Setup & End-to-End Speedups
- **Workloads & Verifiers (all running inside Claude Code 2.1.220 harness):**
  1. `NL2RepoBench`: Building repos from natural-language specs (`Qwen 3.7-Max` evaluator + independent tests; `B=32`, `N=16`).
  2. `DeepSWE`: Issue resolution in existing repos (`B=48`, `N=16`).
  3. `TerminalBench`: Multi-turn CLI/terminal tasks (`B=48`, `N=16`).
- **RL Algorithm (GSPO Adaptation, Appendix B Equations 26–30):**
  - Token importance weights clipped at `5`; sequence-level ratio `s_i(theta)` detached and clipped to `[0.995, 1.005]`.
  - Loss per execution `L_i(theta) = (1 / L_i) * sum_{u in T_i} l_u(theta)` normalizes over unique unmasked tokens `L_i`, ensuring extra trajectories never overweight an execution. Batch loss averages over `B * N`.
- **NL2RepoBench on Qwen 3.6 122B (32 nodes = 8 x 4-node cells, concurrency 144/cell):**
  - Mean durations: `1.93h` per rollout, `2.96h` per query (`9.51%` >= 4h); harness timeout `6.25%`, overall timeout `0.87%`.
  - 48-step speedups at `E[d] = 1` & `1.5`: **1.42–1.53×** over Async and **1.36–1.47×** over Colocate, matching train scores (`max |Delta log p|` controlled).
- **NL2RepoBench on Qwen 3.8 2.4T (4 x 48-node cells, concurrency 384 total):**
  - `61.1%` queries >= 4h (`38.2%` hit overall timeout on slowest rollout; `9.37%` harness timeout, `4.63%` overall rollout timeout).
  - 48 steps completed in **75.42 hours** vs **134.55 hours** (Async, **1.784× speedup**) and **91.47 hours** (Colocate, **1.213× speedup**).
  - Pass rate rises from **52.48%** to **58.54%** over 48 training steps.

## [Page 11–13] Table 2, Section 6.3 Ablations & Limitations
- **Table 2 — DeepSWE & TerminalBench (Qwen 3.6 122B, 24 steps, 24 nodes / 6 cells):**
  - **DeepSWE:** `E[d]=1` (`phi=0.5, mu=2`) -> **1.569×** vs Async, **1.610×** vs Colocate; `E[d]=1.5` (`phi=0.5, mu=3`) -> **1.572×** vs Async, **1.824×** vs Colocate.
  - **TerminalBench:** `E[d]=1` -> **1.383×** vs Async, **1.809×** vs Colocate; `E[d]=1.5` -> **1.430×** vs Async, **1.849×** vs Colocate.
- **Table 1 — Scheduling Ablations (12 NL2RepoBench steps, Qwen 3.6 122B, `E[d]=1.5`):**
  - `E0` (QWENGYRE, 8x4 cells, stream, `phi=0.5, mu=3`): **16.12h** (`1.000`).
  - `E2` (4x8-node cells): **16.47h** (`1.022`, only +2.2% slower).
  - `E1` (1 step/burst `phi=1.5, mu=1`): **17.87h** (`1.109`, preserves global minibatch shuffle option).
  - `C2` (Coarse Colocate+stream+role switch): **19.23h** (`1.193`); `C0` (Original Colocate): **23.23h** (`1.442`).
  - `A3` (Async+stream): **22.18h** (`1.376`); `A0` (Original Async `16T/16R`): **25.08h** (`1.556`); `A2` (`mu=3`): **32.58h** (`2.021`).
- **Trajectory Budget Ablation (Figure 9, Steps 1–42):** `J_max = 1` (main only) drops train score and causes larger gradient norms; `J_max = 5` matches uncapped scores while cutting forward-backward time by **25.2%** (`74.8%` vs `100%` uncapped; `J_max = 1` is `41.4%`).

## [Page 18–21] Appendix A — Exact Dispatch Staleness & Step-Time Analysis
- **Theorem A.1 (Boundary Staleness):** `E_b[d] = Q_b / B - (mu + 1)/2 = phi + (mu - 1)/2`.
- **Theorem A.4 (Continuous Staleness):** `E_c[d] = (Q_c + R)/B + (mu - 1)/2` where `R` is publication-time ready backlog.
- **Theorems A.7 & A.8 (Mean Step Time, `mu=1`):** Continuous `T_c = B*L / Q_c`; Boundary `T_b = (L + B/v_T) / (Q_b/B - 1 + beta)`.
- **Theorem A.11 & Corollary A.12:** At matched interpolated staleness `d`, `T_c / T_b ~ (d + beta)/(d + alpha)`; matching discrete staleness yields `T_c / T_b ~ 1 + beta/d`.

## [Page 23–24] Appendix C — Case Study (`execution f3ad38e5`)
- Claude Code task: Build Python analytics SDK (`9` packages: catalog, frames, Flight, FDW, pipelines, etc.) in a shared workspace.
- **Trace Statistics:** **636** proxy requests, **1,347** unique message nodes across **10 candidate trajectories** (2 main, 1 main-summary, 6 sub-agent, 1 sub-agent-summary).
- **Deduplication Savings:** Naive expansion produces `1,716` nodes vs `1,347` shared tree nodes (**369** redundant nodes eliminated; main prefix 168 messages, catalog prefix 193 messages).
- **Harness Events Captured:** Sub-agent concurrency cap (`2` concurrent), user/harness tool interruption (`TOOL[1036]`), test failure (`ModuleNotFoundError: No module named 'acloud_fdw'`), retry (`FDW attempt 1` interrupted at 53 nodes -> `FDW attempt 2` 202-node path). With `J_max = 4`, admits 2 main, 1 main-summary, and 1 sub-agent trajectory while keeping shared prefixes masked once.
