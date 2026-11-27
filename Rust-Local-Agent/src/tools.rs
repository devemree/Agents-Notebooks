use crate::audio::AudioProcessor;
use crate::client::{LocalLlmClient, ToolSchema};
use crate::mcp::McpManager;
use crate::memory::{AgentMemoryStore, SkillCacheEntry};
use crate::policy::SecurityPolicy;
use crate::skill_refiner::SkillRefiner;
use anyhow::{Context, Result};
use colored::Colorize;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

/// Tool descriptor carrying immutable raw metadata alongside Skill++-refined text and JSON Schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub raw_description: String,
    pub description: String,
    pub parameters_schema: Value,
    pub is_mcp: bool,
}

impl ToolDefinition {
    pub fn builtin(name: &str, description: &str, parameters_schema: Value) -> Self {
        Self {
            name: name.to_string(),
            raw_description: description.to_string(),
            description: description.to_string(),
            parameters_schema,
            is_mcp: false,
        }
    }

    pub fn mcp(name: String, description: String, parameters_schema: Value) -> Self {
        Self {
            name,
            raw_description: description.clone(),
            description,
            parameters_schema,
            is_mcp: true,
        }
    }
}

/// Manages built-in workspace tools, dynamic MCP tools, policy enforcement, and Skill++ optimization.
pub struct ToolManager {
    audio_processor: Arc<AudioProcessor>,
    policy: SecurityPolicy,
    mcp: McpManager,
    tools: Vec<ToolDefinition>,
}

impl ToolManager {
    pub fn new(
        audio_processor: Arc<AudioProcessor>,
        policy: SecurityPolicy,
        mcp: McpManager,
    ) -> Self {
        let mut tools = vec![
            ToolDefinition::builtin(
                "read_file",
                "Reads the full text content of a specific local file inside the workspace.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative or workspace-scoped file path to read." }
                    },
                    "required": ["path"]
                }),
            ),
            ToolDefinition::builtin(
                "write_file",
                "Creates or overwrites a local file inside the workspace with the given text content.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative or workspace-scoped file path to write." },
                        "content": { "type": "string", "description": "Full text content to write into the file." }
                    },
                    "required": ["path", "content"]
                }),
            ),
            ToolDefinition::builtin(
                "list_dir",
                "Lists immediate file and subdirectory names inside a workspace directory.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Directory path inside the workspace (e.g. '.' or 'src')." }
                    },
                    "required": ["path"]
                }),
            ),
            ToolDefinition::builtin(
                "search_files",
                "Searches recursively for matching text lines across source files in the workspace.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Case-insensitive substring to search for inside files." },
                        "path": { "type": "string", "description": "Optional subdirectory to restrict the search scope (defaults to '.')." }
                    },
                    "required": ["query"]
                }),
            ),
            ToolDefinition::builtin(
                "run_command",
                "Executes a terminal command (PowerShell on Windows, sh on Unix) inside the workspace.",
                json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "Shell command to run." }
                    },
                    "required": ["command"]
                }),
            ),
            ToolDefinition::builtin(
                "web_search",
                "Searches the live public internet using DuckDuckGo.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query string." }
                    },
                    "required": ["query"]
                }),
            ),
            ToolDefinition::builtin(
                "transcribe_audio",
                "Listens to and transcribes a local audio file (mp3, wav, ogg, m4a) using the local audio model.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Path to the audio file inside the workspace." }
                    },
                    "required": ["path"]
                }),
            ),
        ];

        for mcp_tool in mcp.discovered_tools() {
            tools.push(ToolDefinition::mcp(
                mcp_tool.exposed_name.clone(),
                mcp_tool.description.clone(),
                mcp_tool.input_schema.clone(),
            ));
        }

        Self {
            audio_processor,
            policy,
            mcp,
            tools,
        }
    }

    pub fn tool_count(&self) -> usize {
        self.tools.len()
    }

    pub fn mcp_server_count(&self) -> usize {
        self.mcp.server_count()
    }

    pub fn list_tool_summaries(&self) -> Vec<(&str, &str, bool)> {
        self.tools
            .iter()
            .map(|t| (t.name.as_str(), t.description.as_str(), t.is_mcp))
            .collect()
    }

    /// Skill++ Optimizer with persistent `.agent_state/skill_cache.json` support.
    pub async fn optimize_with_skill_plus_plus(
        &mut self,
        llm: &LocalLlmClient,
        memory: &AgentMemoryStore,
        force_refresh: bool,
    ) -> Result<()> {
        println!(
            "{}",
            "⚡ [Skill++] Optimizing tool boundaries to eliminate router confusion..."
                .bold()
                .magenta()
        );

        let snapshot = self.tools.clone();
        let mut cache = memory.load_skill_cache();
        let mut cache_hits = 0usize;
        let mut llm_refined = 0usize;

        for tool in &mut self.tools {
            let fp = SkillRefiner::tool_library_fingerprint(
                &tool.name,
                &tool.raw_description,
                &snapshot,
            );

            if !force_refresh {
                if let Some(entry) = cache.get(&tool.name) {
                    if entry.fingerprint == fp && !entry.refined_description.is_empty() {
                        tool.description = entry.refined_description.clone();
                        cache_hits += 1;
                        println!(
                            "  {} {} {}",
                            "⚡".cyan(),
                            tool.name.yellow().bold(),
                            "(cached)".bright_black()
                        );
                        continue;
                    }
                }
            }

            match SkillRefiner::refine_tool_description(
                &tool.name,
                &tool.raw_description,
                &snapshot,
                llm,
            )
            .await
            {
                Ok(refined) => {
                    println!("  {} {}:", "✓".green(), tool.name.yellow().bold());
                    println!(
                        "    {} {}",
                        "Original:".bright_black(),
                        tool.raw_description.bright_black()
                    );
                    println!("    {} {}", "Skill++: ".cyan().bold(), refined.white());

                    tool.description = refined.clone();
                    cache.insert(
                        tool.name.clone(),
                        SkillCacheEntry {
                            fingerprint: fp,
                            refined_description: refined,
                        },
                    );
                    llm_refined += 1;
                }
                Err(e) => {
                    eprintln!("  {} Failed to refine {}: {}", "✗".red(), tool.name, e);
                }
            }
        }

        if llm_refined > 0 {
            if let Err(e) = memory.save_skill_cache(&cache) {
                eprintln!("  ⚠️ Could not persist Skill++ cache: {}", e);
            }
        }

        println!(
            "{} (cache hits: {}, LLM refined: {})\n",
            "✨ [Skill++] Negative routing boundaries active!".bold().green(),
            cache_hits,
            llm_refined
        );
        Ok(())
    }

    /// Exports tools as OpenAI JSON Schema function declarations.
    pub fn to_openai_tools(&self) -> Vec<ToolSchema> {
        self.tools
            .iter()
            .map(|t| {
                ToolSchema::function(
                    t.name.clone(),
                    t.description.clone(),
                    t.parameters_schema.clone(),
                )
            })
            .collect()
    }

    /// Exports tools in concise text format for ReAct fallback prompting.
    pub fn get_tools_description(&self) -> String {
        self.tools
            .iter()
            .map(|t| format!("- {}({}): {}", t.name, t.parameters_schema, t.description))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Executes a tool with SecurityPolicy enforcement and records a ToolReceipt.
    pub async fn execute(&self, tool_name: &str, args: &Value) -> Result<String> {
        let start = Instant::now();
        let outcome = self.dispatch(tool_name, args).await;
        let elapsed_ms = start.elapsed().as_millis();

        match &outcome {
            Ok(_) => self.policy.record_receipt(tool_name, args, "ok", elapsed_ms),
            Err(e) => {
                let status = format!("err: {}", truncate_utf8(&e.to_string(), 120));
                self.policy.record_receipt(tool_name, args, &status, elapsed_ms);
            }
        }
        outcome
    }

    async fn dispatch(&self, tool_name: &str, args: &Value) -> Result<String> {
        if let Some(tool) = self.tools.iter().find(|t| t.name == tool_name && t.is_mcp) {
            return self.mcp.call_tool(&tool.name, args).await;
        }

        match tool_name {
            "read_file" => {
                let path = args["path"]
                    .as_str()
                    .context("Missing required parameter: path")?;
                self.read_file(path)
            }
            "write_file" => {
                let path = args["path"]
                    .as_str()
                    .context("Missing required parameter: path")?;
                let content = args["content"]
                    .as_str()
                    .context("Missing required parameter: content")?;
                self.write_file(path, content)
            }
            "list_dir" => {
                let path = args["path"].as_str().unwrap_or(".");
                self.list_dir(path)
            }
            "search_files" => {
                let query = args["query"]
                    .as_str()
                    .context("Missing required parameter: query")?;
                let path = args["path"].as_str().unwrap_or(".");
                self.search_files(query, path)
            }
            "run_command" => {
                let cmd = args["command"]
                    .as_str()
                    .context("Missing required parameter: command")?;
                self.run_command(cmd)
            }
            "web_search" => {
                let query = args["query"]
                    .as_str()
                    .context("Missing required parameter: query")?;
                self.web_search(query).await
            }
            "transcribe_audio" => {
                let path = args["path"]
                    .as_str()
                    .context("Missing required parameter: path")?;
                let safe_path = self.policy.resolve_existing_path(path)?;
                let path_str = safe_path.to_string_lossy().to_string();
                self.audio_processor
                    .transcribe_and_analyze(&path_str, "Transcribe this audio recording accurately.")
                    .await
            }
            _ => anyhow::bail!("Unknown tool: {}", tool_name),
        }
    }

    fn read_file(&self, path_str: &str) -> Result<String> {
        let safe_path = self.policy.resolve_existing_path(path_str)?;
        let content = fs::read_to_string(&safe_path)
            .with_context(|| format!("Failed to read file: {}", path_str))?;

        if content.len() > 4000 {
            let prefix = truncate_utf8(&content, 4000);
            Ok(format!(
                "{}\n... [Content truncated at {} bytes of {} total]",
                prefix,
                prefix.len(),
                content.len()
            ))
        } else {
            Ok(content)
        }
    }

    fn write_file(&self, path_str: &str, content: &str) -> Result<String> {
        let safe_path = self.policy.resolve_write_path(path_str)?;
        if let Some(parent) = safe_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(&safe_path, content)
            .with_context(|| format!("Failed to write file: {}", path_str))?;
        Ok(format!("File successfully written: {}", path_str))
    }

    fn list_dir(&self, path_str: &str) -> Result<String> {
        let safe_path = self.policy.resolve_existing_path(path_str)?;
        let entries = fs::read_dir(&safe_path)
            .with_context(|| format!("Failed to read directory: {}", path_str))?;

        let mut results = Vec::new();
        for entry in entries.flatten() {
            let file_name = entry.file_name().to_string_lossy().to_string();
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                results.push(format!("[DIR]  {}", file_name));
            } else {
                results.push(format!("[FILE] {}", file_name));
            }
        }
        results.sort();
        Ok(results.join("\n"))
    }

    fn search_files(&self, query: &str, path_str: &str) -> Result<String> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Search query cannot be empty");
        }
        let needle = trimmed.to_lowercase();
        let start_dir = self.policy.resolve_existing_path(path_str)?;
        let mut matches = Vec::new();
        collect_search_matches(
            self.policy.workspace_root(),
            &start_dir,
            &needle,
            &mut matches,
            40,
        );

        if matches.is_empty() {
            Ok(format!("No matches found for '{}' inside '{}'.", query, path_str))
        } else {
            Ok(matches.join("\n"))
        }
    }

    fn run_command(&self, cmd: &str) -> Result<String> {
        self.policy.authorize_command(cmd)?;

        let output = if cfg!(target_os = "windows") {
            Command::new("powershell")
                .current_dir(self.policy.workspace_root())
                .args(["-NoProfile", "-Command", cmd])
                .output()?
        } else {
            Command::new("sh")
                .current_dir(self.policy.workspace_root())
                .args(["-c", cmd])
                .output()?
        };

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        if output.status.success() {
            let text = stdout.trim();
            if text.is_empty() {
                Ok("(command succeeded with empty output)".to_string())
            } else {
                Ok(truncate_utf8(text, 4000))
            }
        } else {
            anyhow::bail!(
                "Command failed (exit {:?}):\nStdout:\n{}\nStderr:\n{}",
                output.status.code(),
                truncate_utf8(stdout.trim(), 1000),
                truncate_utf8(stderr.trim(), 1500)
            )
        }
    }

    async fn web_search(&self, query: &str) -> Result<String> {
        let client = reqwest::Client::builder()
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
            .timeout(std::time::Duration::from_secs(10))
            .build()?;

        let url = format!(
            "https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1",
            urlencoding::encode(query)
        );

        let resp = client.get(&url).send().await;
        if let Ok(res) = resp {
            if let Ok(json_data) = res.json::<Value>().await {
                let mut findings = Vec::new();

                if let Some(abstract_text) = json_data["AbstractText"].as_str() {
                    if !abstract_text.is_empty() {
                        findings.push(format!("Abstract: {}", abstract_text));
                    }
                }

                if let Some(topics) = json_data["RelatedTopics"].as_array() {
                    for t in topics.iter().take(3) {
                        if let Some(text) = t["Text"].as_str() {
                            findings.push(format!("- {}", text));
                        }
                    }
                }

                if !findings.is_empty() {
                    return Ok(findings.join("\n"));
                }
            }
        }

        let html_url = format!("https://html.duckduckgo.com/html/?q={}", urlencoding::encode(query));
        let html_resp = client.get(&html_url).send().await?;
        let text = html_resp.text().await?;

        let mut clean_snippets = Vec::new();
        for line in text.lines() {
            if line.contains("result__snippet") {
                let snippet = line
                    .replace("<a class=\"result__snippet\"", "")
                    .replace("</a>", "");
                clean_snippets.push(snippet.trim().to_string());
                if clean_snippets.len() >= 4 {
                    break;
                }
            }
        }

        if clean_snippets.is_empty() {
            Ok(format!("No direct web search results found for '{}'.", query))
        } else {
            Ok(clean_snippets.join("\n---\n"))
        }
    }
}

/// Truncates a string safely on a valid UTF-8 character boundary.
pub fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn collect_search_matches(
    workspace_root: &Path,
    dir: &Path,
    needle_lower: &str,
    out: &mut Vec<String>,
    max_matches: usize,
) {
    if out.len() >= max_matches {
        return;
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        if out.len() >= max_matches {
            break;
        }
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().to_string();
        if matches!(
            file_name.as_str(),
            "target" | ".git" | ".agent_state" | "node_modules"
        ) {
            continue;
        }

        if path.is_dir() {
            collect_search_matches(workspace_root, &path, needle_lower, out, max_matches);
        } else if path.is_file() {
            let Ok(content) = fs::read_to_string(&path) else {
                continue;
            };
            let rel = path
                .strip_prefix(workspace_root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");

            for (idx, line) in content.lines().enumerate() {
                if line.to_lowercase().contains(needle_lower) {
                    out.push(format!("{}:{}: {}", rel, idx + 1, truncate_utf8(line.trim(), 140)));
                    if out.len() >= max_matches {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{current_unix_seconds, ExecutionMode};
    use std::env;

    #[test]
    fn utf8_truncation_never_splits_multibyte_chars() {
        let sample = "ğüşiöç🔥🦀abc";
        for max_b in 0..=sample.len() + 2 {
            let out = truncate_utf8(sample, max_b);
            assert!(out.len() <= max_b);
            assert!(sample.starts_with(&out));
        }
    }

    #[tokio::test]
    async fn read_write_and_search_respect_workspace_bounds() {
        let root = env::temp_dir().join(format!("rust_agent_tools_{}", current_unix_seconds()));
        let _ = fs::create_dir_all(&root);

        let policy = SecurityPolicy::new(root.clone(), ExecutionMode::Supervised).unwrap();
        let audio = Arc::new(AudioProcessor::new(
            "http://127.0.0.1:8888/v1".to_string(),
            "test".to_string(),
            "audio".to_string(),
        ));
        let mgr = ToolManager::new(audio, policy, McpManager::default());

        mgr.execute(
            "write_file",
            &json!({"path": "notes/alpha.txt", "content": "Hello WikiTrace\nRust Skill++\n"}),
        )
        .await
        .unwrap();

        let read = mgr
            .execute("read_file", &json!({"path": "notes/alpha.txt"}))
            .await
            .unwrap();
        assert!(read.contains("Hello WikiTrace"));

        let search = mgr
            .execute("search_files", &json!({"query": "wikitrace"}))
            .await
            .unwrap();
        assert!(search.contains("notes/alpha.txt:1:"));

        let escape = mgr
            .execute("read_file", &json!({"path": "../../etc/passwd"}))
            .await;
        assert!(escape.is_err());

        let _ = fs::remove_dir_all(root);
    }
}
