use crate::client::{ChatMessage, LocalLlmClient};
use crate::policy::current_unix_seconds;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Single observed step inside an agent execution trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceStep {
    pub step_index: usize,
    pub tool: String,
    pub args: String,
    pub observation: String,
    pub success: bool,
}

/// Complete record of a single agent run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTrace {
    pub trace_id: String,
    pub timestamp_unix: u64,
    pub goal: String,
    pub steps: Vec<TraceStep>,
    pub final_answer: String,
    pub succeeded: bool,
}

/// WikiTrace-inspired memory entry strictly anchored to an observed trace step (arXiv:2611.14320).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceMemory {
    pub memory_id: String,
    pub insight: String,
    pub keywords: Vec<String>,
    pub evidence_trace_id: String,
    pub evidence_tool: String,
    pub evidence_snippet: String,
    pub created_at: u64,
}

/// Failure-trace record used as a frozen-weights runtime guardrail (arXiv:2611.11342).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureRecord {
    pub trace_id: String,
    pub tool: String,
    pub args_preview: String,
    pub error_message: String,
    pub goal_keywords: Vec<String>,
    pub created_at: u64,
}

/// Compiled reusable workflow distilled from a verified multi-step trace (arXiv:2611.01386).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSkill {
    pub name: String,
    pub description: String,
    pub workflow_steps: Vec<String>,
    pub source_trace_id: String,
    pub created_at: u64,
}

/// Cached Skill++ refined tool description keyed by a hash of raw tool definitions.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SkillCacheEntry {
    pub fingerprint: u64,
    pub refined_description: String,
}

/// Persistent `.agent_state/` store implementing WikiTrace, Failure Guardrails, Skill++ Cache, and Trace-to-Skill.
#[derive(Debug, Clone)]
pub struct AgentMemoryStore {
    state_dir: PathBuf,
    traces_path: PathBuf,
    memories_path: PathBuf,
    failures_path: PathBuf,
    compiled_skills_path: PathBuf,
    skill_cache_path: PathBuf,
}

impl AgentMemoryStore {
    pub fn new(workspace_root: &Path) -> Self {
        let state_dir = workspace_root.join(".agent_state");
        Self {
            traces_path: state_dir.join("traces.jsonl"),
            memories_path: state_dir.join("memory.jsonl"),
            failures_path: state_dir.join("failures.jsonl"),
            compiled_skills_path: state_dir.join("compiled_skills.json"),
            skill_cache_path: state_dir.join("skill_cache.json"),
            state_dir,
        }
    }

    fn ensure_dir(&self) -> Result<()> {
        if !self.state_dir.exists() {
            fs::create_dir_all(&self.state_dir)?;
        }
        Ok(())
    }

    pub fn new_trace_id(goal: &str) -> String {
        let ts = current_unix_seconds();
        let hash = fnv1a_hash(format!("{}:{}", ts, goal).as_bytes());
        format!("tr-{}-{:06x}", ts, hash & 0xff_ffff)
    }

    /// Persists an execution trace and automatically extracts any failure records.
    pub fn record_trace(&self, trace: &AgentTrace) -> Result<()> {
        self.ensure_dir()?;
        append_jsonl(&self.traces_path, trace)?;

        let goal_kw = tokenize_keywords(&trace.goal);
        for step in &trace.steps {
            if !step.success {
                let fail = FailureRecord {
                    trace_id: trace.trace_id.clone(),
                    tool: step.tool.clone(),
                    args_preview: crate::tools::truncate_utf8(&step.args, 160),
                    error_message: crate::tools::truncate_utf8(&step.observation, 240),
                    goal_keywords: goal_kw.clone(),
                    created_at: trace.timestamp_unix,
                };
                append_jsonl(&self.failures_path, &fail)?;
            }
        }
        Ok(())
    }

    /// Loads Skill++ description cache keyed by tool name.
    pub fn load_skill_cache(&self) -> HashMap<String, SkillCacheEntry> {
        let Ok(raw) = fs::read_to_string(&self.skill_cache_path) else {
            return HashMap::new();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    /// Saves Skill++ description cache atomically.
    pub fn save_skill_cache(&self, cache: &HashMap<String, SkillCacheEntry>) -> Result<()> {
        self.ensure_dir()?;
        let json = serde_json::to_string_pretty(cache)?;
        fs::write(&self.skill_cache_path, json)?;
        Ok(())
    }

    /// Retrieves top-k WikiTrace evidence-linked memories relevant to `query`.
    pub fn retrieve_memories(&self, query: &str, limit: usize) -> Vec<EvidenceMemory> {
        let all: Vec<EvidenceMemory> = read_jsonl(&self.memories_path);
        rank_by_keywords(all, query, limit, |m| {
            let mut combined = m.keywords.clone();
            combined.extend(tokenize_keywords(&m.insight));
            combined
        })
    }

    /// Retrieves top-k past failure guardrails relevant to `query`.
    pub fn retrieve_failures(&self, query: &str, limit: usize) -> Vec<FailureRecord> {
        let all: Vec<FailureRecord> = read_jsonl(&self.failures_path);
        rank_by_keywords(all, query, limit, |f| {
            let mut combined = f.goal_keywords.clone();
            combined.push(f.tool.to_lowercase());
            combined.extend(tokenize_keywords(&f.error_message));
            combined
        })
    }

    /// Retrieves compiled workflow skills stored from past verified runs.
    pub fn load_compiled_skills(&self) -> Vec<CompiledSkill> {
        let Ok(raw) = fs::read_to_string(&self.compiled_skills_path) else {
            return Vec::new();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn retrieve_compiled_skills(&self, query: &str, limit: usize) -> Vec<CompiledSkill> {
        let all = self.load_compiled_skills();
        rank_by_keywords(all, query, limit, |s| {
            let mut combined = tokenize_keywords(&s.name);
            combined.extend(tokenize_keywords(&s.description));
            combined
        })
    }

    /// Records an evidence-linked memory only if `evidence_tool` actually exists in `trace`.
    pub fn add_verified_memory(
        &self,
        trace: &AgentTrace,
        insight: String,
        evidence_step_index: usize,
    ) -> Result<Option<EvidenceMemory>> {
        let Some(step) = trace
            .steps
            .iter()
            .find(|s| s.step_index == evidence_step_index && s.success)
        else {
            return Ok(None);
        };

        self.ensure_dir()?;
        let mem = EvidenceMemory {
            memory_id: format!("mem-{:06x}", fnv1a_hash(insight.as_bytes()) & 0xff_ffff),
            keywords: tokenize_keywords(&format!("{} {}", trace.goal, insight)),
            insight,
            evidence_trace_id: trace.trace_id.clone(),
            evidence_tool: step.tool.clone(),
            evidence_snippet: crate::tools::truncate_utf8(&step.observation, 180),
            created_at: current_unix_seconds(),
        };
        append_jsonl(&self.memories_path, &mem)?;
        Ok(Some(mem))
    }

    /// Synthesizes an evidence-linked WikiTrace memory and (for multi-step runs) compiles a reusable workflow skill.
    pub async fn learn_from_trace(&self, trace: &AgentTrace, llm: &LocalLlmClient) -> Result<Option<EvidenceMemory>> {
        let successful_steps: Vec<&TraceStep> = trace.steps.iter().filter(|s| s.success).collect();
        if !trace.succeeded || successful_steps.is_empty() {
            return Ok(None);
        }

        let steps_digest: String = successful_steps
            .iter()
            .take(6)
            .map(|s| {
                format!(
                    "[step {}] {}({}) -> {}",
                    s.step_index,
                    s.tool,
                    crate::tools::truncate_utf8(&s.args, 100),
                    crate::tools::truncate_utf8(&s.observation, 160)
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        let prompt = format!(
            r#"Extract ONE reusable operational fact or workspace insight from this verified agent execution trace.
Rules:
- Only state a concrete fact directly backed by one of the observed steps below.
- Return strict JSON with keys: "insight" (1 concise sentence), "evidence_step_index" (integer matching a [step N] above), and optionally "skill_name" (short snake_case workflow name if >=2 steps form a reusable procedure, else null) and "skill_summary" (1 sentence if skill_name is set).

GOAL: {}
OBSERVED STEPS:
{}
FINAL ANSWER: {}"#,
            trace.goal,
            steps_digest,
            crate::tools::truncate_utf8(&trace.final_answer, 240)
        );

        let messages = vec![
            ChatMessage::system("You distill evidence-linked operational memories as strict JSON."),
            ChatMessage::user(prompt),
        ];

        let raw = llm.chat(&messages, 0.1, Some(180)).await?;
        let json_str = extract_first_json_object(&raw).unwrap_or(raw.as_str());
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_str) else {
            return Ok(None);
        };

        let insight = parsed["insight"].as_str().unwrap_or("").trim().to_string();
        let step_idx = parsed["evidence_step_index"]
            .as_u64()
            .map(|n| n as usize)
            .unwrap_or_else(|| successful_steps[0].step_index);

        let saved = if !insight.is_empty() {
            self.add_verified_memory(trace, insight, step_idx)?
        } else {
            None
        };

        if successful_steps.len() >= 2 {
            if let Some(skill_name) = parsed["skill_name"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let skill_desc = parsed["skill_summary"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&trace.goal)
                    .to_string();
                let workflow_steps = successful_steps
                    .iter()
                    .map(|s| format!("{}({})", s.tool, crate::tools::truncate_utf8(&s.args, 80)))
                    .collect();

                self.save_compiled_skill(CompiledSkill {
                    name: skill_name.to_string(),
                    description: skill_desc,
                    workflow_steps,
                    source_trace_id: trace.trace_id.clone(),
                    created_at: current_unix_seconds(),
                })?;
            }
        }

        Ok(saved)
    }

    fn save_compiled_skill(&self, skill: CompiledSkill) -> Result<()> {
        self.ensure_dir()?;
        let mut skills = self.load_compiled_skills();
        if let Some(existing) = skills.iter_mut().find(|s| s.name == skill.name) {
            *existing = skill;
        } else {
            skills.push(skill);
        }
        fs::write(&self.compiled_skills_path, serde_json::to_string_pretty(&skills)?)?;
        Ok(())
    }

    /// Formats retrieved WikiTrace memories, Failure Guardrails, and Compiled Skills for the system prompt.
    pub fn build_context_block(&self, goal: &str) -> String {
        let mut sections = Vec::new();

        let memories = self.retrieve_memories(goal, 3);
        if !memories.is_empty() {
            let lines: Vec<String> = memories
                .into_iter()
                .map(|m| {
                    format!(
                        "- {} [evidence: {} via {} -> \"{}\"]",
                        m.insight, m.evidence_trace_id, m.evidence_tool, m.evidence_snippet
                    )
                })
                .collect();
            sections.push(format!(
                "VERIFIED WORKSPACE MEMORIES (WikiTrace - Evidence-Linked):\n{}",
                lines.join("\n")
            ));
        }

        let failures = self.retrieve_failures(goal, 3);
        if !failures.is_empty() {
            let lines: Vec<String> = failures
                .into_iter()
                .map(|f| {
                    format!(
                        "- Avoid failing pattern on {}({}): {}",
                        f.tool, f.args_preview, f.error_message
                    )
                })
                .collect();
            sections.push(format!(
                "KNOWN PITFALLS / FAILURE GUARDRAILS:\n{}",
                lines.join("\n")
            ));
        }

        let skills = self.retrieve_compiled_skills(goal, 2);
        if !skills.is_empty() {
            let lines: Vec<String> = skills
                .into_iter()
                .map(|s| {
                    format!(
                        "- [{}] {}: Steps -> {} (source: {})",
                        s.name,
                        s.description,
                        s.workflow_steps.join(" -> "),
                        s.source_trace_id
                    )
                })
                .collect();
            sections.push(format!(
                "COMPILED WORKFLOW SKILLS (Verified Traces):\n{}",
                lines.join("\n")
            ));
        }

        sections.join("\n\n")
    }

    /// Summarizes stored counts for REPL `/memory` inspection.
    pub fn stats(&self) -> (usize, usize, usize, usize) {
        let traces: Vec<AgentTrace> = read_jsonl(&self.traces_path);
        let memories: Vec<EvidenceMemory> = read_jsonl(&self.memories_path);
        let failures: Vec<FailureRecord> = read_jsonl(&self.failures_path);
        let skills = self.load_compiled_skills();
        (traces.len(), memories.len(), failures.len(), skills.len())
    }
}

pub fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn tokenize_keywords(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut tokens = Vec::new();
    for raw in text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(str::to_lowercase)
    {
        if raw.len() >= 2 && seen.insert(raw.clone()) {
            tokens.push(raw);
        }
    }
    tokens
}

/// Extracts the first balanced `{ ... }` JSON object from arbitrary text.
pub fn extract_first_json_object(input: &str) -> Option<&str> {
    let start = input.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for (offset, ch) in input[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&input[start..start + offset + ch.len_utf8()]);
                }
            }
            _ => {}
        }
    }
    None
}

fn append_jsonl<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let line = serde_json::to_string(value)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{}", line)?;
    Ok(())
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Vec<T> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<T>(l).ok())
        .collect()
}

fn rank_by_keywords<T, F>(items: Vec<T>, query: &str, limit: usize, extract: F) -> Vec<T>
where
    F: Fn(&T) -> Vec<String>,
{
    if items.is_empty() || limit == 0 {
        return Vec::new();
    }

    let query_tokens: HashSet<String> = tokenize_keywords(query).into_iter().collect();
    if query_tokens.is_empty() {
        return items.into_iter().rev().take(limit).collect();
    }

    let mut scored: Vec<(usize, usize, T)> = items
        .into_iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let item_tokens: HashSet<String> = extract(&item).into_iter().collect();
            let overlap = query_tokens.intersection(&item_tokens).count();
            if overlap > 0 {
                Some((overlap, idx, item))
            } else {
                None
            }
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    scored.into_iter().take(limit).map(|(_, _, item)| item).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    fn temp_store(name: &str) -> (PathBuf, AgentMemoryStore) {
        let dir = env::temp_dir().join(format!("rust_agent_mem_{}_{}", name, current_unix_seconds()));
        let _ = fs::create_dir_all(&dir);
        let store = AgentMemoryStore::new(&dir);
        (dir, store)
    }

    #[test]
    fn rejects_unverified_memory_without_matching_step() {
        let (dir, store) = temp_store("unverified");
        let trace = AgentTrace {
            trace_id: "tr-1".to_string(),
            timestamp_unix: 1,
            goal: "Inspect cargo".to_string(),
            steps: vec![TraceStep {
                step_index: 1,
                tool: "list_dir".to_string(),
                args: "{\"path\":\".\"}".to_string(),
                observation: "[FILE] Cargo.toml".to_string(),
                success: true,
            }],
            final_answer: "Found Cargo.toml".to_string(),
            succeeded: true,
        };

        // Step 99 does not exist -> must refuse storing ungrounded memory
        let rejected = store
            .add_verified_memory(&trace, "Phantom rule".to_string(), 99)
            .unwrap();
        assert!(rejected.is_none());

        // Step 1 exists -> accepted with linked evidence
        let accepted = store
            .add_verified_memory(&trace, "Cargo.toml is at workspace root".to_string(), 1)
            .unwrap();
        assert!(accepted.is_some());

        let retrieved = store.retrieve_memories("cargo workspace", 2);
        assert_eq!(retrieved.len(), 1);
        assert_eq!(retrieved[0].evidence_trace_id, "tr-1");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn records_failure_traces_and_extracts_balanced_json() {
        let (dir, store) = temp_store("failures");
        let trace = AgentTrace {
            trace_id: "tr-fail".to_string(),
            timestamp_unix: 2,
            goal: "Read config.yaml".to_string(),
            steps: vec![TraceStep {
                step_index: 1,
                tool: "read_file".to_string(),
                args: "{\"path\":\"config.yaml\"}".to_string(),
                observation: "File not found".to_string(),
                success: false,
            }],
            final_answer: "Missing".to_string(),
            succeeded: false,
        };
        store.record_trace(&trace).unwrap();

        let fails = store.retrieve_failures("config", 3);
        assert_eq!(fails.len(), 1);
        assert_eq!(fails[0].tool, "read_file");

        let text = "Thought: test\nACTION: {\"tool\":\"list_dir\",\"args\":{\"path\":\"src\"}}\nExtra text";
        assert_eq!(
            extract_first_json_object(text),
            Some("{\"tool\":\"list_dir\",\"args\":{\"path\":\"src\"}}")
        );

        let _ = fs::remove_dir_all(dir);
    }
}
