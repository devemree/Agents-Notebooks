use crate::client::{ChatMessage, LocalLlmClient};
use crate::memory::fnv1a_hash;
use crate::tools::ToolDefinition;
use anyhow::Result;

pub struct SkillRefiner;

impl SkillRefiner {
    /// Computes a stable fingerprint combining the target tool and its neighbors' raw descriptions.
    pub fn tool_library_fingerprint(
        tool_name: &str,
        raw_description: &str,
        all_tools: &[ToolDefinition],
    ) -> u64 {
        let mut buf = format!("{}::{}", tool_name, raw_description);
        for neighbor in all_tools {
            if neighbor.name != tool_name {
                buf.push('|');
                buf.push_str(&neighbor.name);
                buf.push(':');
                buf.push_str(&neighbor.raw_description);
            }
        }
        fnv1a_hash(buf.as_bytes())
    }

    /// Skill++ Algorithm:
    /// 1. Compares the target tool against neighbors in the active tool library.
    /// 2. Uses the local LLM for contrastive analysis.
    /// 3. Injects explicit negative boundary constraints ("Do NOT use this for X; use <other> instead").
    pub async fn refine_tool_description(
        tool_name: &str,
        raw_description: &str,
        existing_tools: &[ToolDefinition],
        llm: &LocalLlmClient,
    ) -> Result<String> {
        if existing_tools.is_empty() {
            return Ok(raw_description.to_string());
        }

        let existing_summary: Vec<String> = existing_tools
            .iter()
            .filter(|t| t.name != tool_name)
            .map(|t| format!("- {}: {}", t.name, t.raw_description))
            .collect();

        if existing_summary.is_empty() {
            return Ok(raw_description.to_string());
        }

        let existing_list = existing_summary.join("\n");

        let prompt = format!(
            r#"You are an AI Agent Skill Optimizer implementing the 'Skill++' algorithm.
Problem: When multiple tools or newly added MCP skills share similar domains, local routers confuse them.

SKILL TO OPTIMIZE:
Name: {tool_name}
Original Description: {raw_description}

NEIGHBOR SKILLS IN THE LIBRARY:
{existing_list}

YOUR TASK:
Rewrite the description for '{tool_name}' in 1-2 concise sentences strictly following Skill++:
1. State the exact core capability of '{tool_name}'.
2. Contrast it clearly against the closest overlapping neighbor skill.
3. Explicitly specify what it must NOT handle (e.g., "Do NOT use this for X; use <other_tool> instead.").

Return ONLY the refined description text without quotes or markdown formatting."#
        );

        let messages = vec![
            ChatMessage::system(
                "You are a precise technical prompt engineer specialized in AI Agent tool routing.",
            ),
            ChatMessage::user(prompt),
        ];

        let refined = llm.chat(&messages, 0.2, Some(160)).await?;
        let cleaned = refined.trim().trim_matches('"').trim().to_string();

        if cleaned.is_empty() {
            Ok(raw_description.to_string())
        } else {
            Ok(cleaned)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fingerprint_changes_when_neighbor_changes() {
        let t1 = ToolDefinition::builtin(
            "read_file",
            "Read a file",
            json!({"type": "object", "properties": {}}),
        );
        let t2 = ToolDefinition::builtin(
            "search_files",
            "Search text in files",
            json!({"type": "object", "properties": {}}),
        );
        let fp1 = SkillRefiner::tool_library_fingerprint("read_file", "Read a file", &[t1.clone(), t2]);

        let t2_modified = ToolDefinition::builtin(
            "search_files",
            "Grep regex across workspace files",
            json!({"type": "object", "properties": {}}),
        );
        let fp2 = SkillRefiner::tool_library_fingerprint("read_file", "Read a file", &[t1, t2_modified]);

        assert_ne!(fp1, fp2);
    }
}
