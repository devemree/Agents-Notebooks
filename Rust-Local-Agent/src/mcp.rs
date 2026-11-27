use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

#[derive(Debug, Clone, Deserialize)]
pub struct McpServerSpec {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct McpConfigFile {
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: HashMap<String, McpServerSpec>,
}

/// Discovered tool from a connected stdio MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub server_name: String,
    pub remote_name: String,
    pub exposed_name: String,
    pub description: String,
    pub input_schema: Value,
}

struct StdioTransport {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl StdioTransport {
    async fn spawn(spec: &McpServerSpec) -> Result<Self> {
        let mut cmd = Command::new(&spec.command);
        cmd.args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        for (k, v) in &spec.env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn MCP server command '{}'", spec.command))?;
        let stdin = child.stdin.take().context("MCP server stdin unavailable")?;
        let stdout = child.stdout.take().context("MCP server stdout unavailable")?;

        Ok(Self {
            _child: child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 1,
        })
    }

    async fn request(&mut self, method: &str, params: Option<Value>) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;

        let msg = match params {
            Some(p) => json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": p }),
            None => json!({ "jsonrpc": "2.0", "id": id, "method": method }),
        };

        let mut line = serde_json::to_string(&msg)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;

        // Read lines until we receive the matching JSON-RPC response id (ignoring async notifications).
        loop {
            let mut raw_line = String::new();
            let read_res = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                self.stdout.read_line(&mut raw_line),
            )
            .await
            .context("Timed out waiting for MCP server response")??;

            if read_res == 0 {
                anyhow::bail!("MCP server closed stdout unexpectedly");
            }

            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                    if let Some(err) = val.get("error") {
                        anyhow::bail!("MCP RPC error [{}]: {}", method, err);
                    }
                    return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                }
            }
        }
    }

    async fn notify(&mut self, method: &str) -> Result<()> {
        let msg = json!({ "jsonrpc": "2.0", "method": method });
        let mut line = serde_json::to_string(&msg)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }
}

/// Manages active stdio MCP server connections and dispatches dynamic `tools/call` requests.
#[derive(Clone, Default)]
pub struct McpManager {
    clients: Arc<HashMap<String, Arc<Mutex<StdioTransport>>>>,
    tools: Vec<McpToolInfo>,
}

impl McpManager {
    /// Connects to servers defined in `mcp_servers.json` if present inside `workspace_root`.
    pub async fn connect_from_workspace(workspace_root: &Path) -> Self {
        let cfg_path = workspace_root.join("mcp_servers.json");
        let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
            return Self::default();
        };

        let config: McpConfigFile = match serde_json::from_str(&raw) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("⚠️ Failed to parse {}: {}", cfg_path.display(), e);
                return Self::default();
            }
        };

        Self::connect_from_config(config).await
    }

    pub async fn connect_from_config(config: McpConfigFile) -> Self {
        let mut clients = HashMap::new();
        let mut discovered_tools = Vec::new();

        for (server_name, spec) in config.mcp_servers {
            match StdioTransport::spawn(&spec).await {
                Ok(mut transport) => {
                    let init_params = json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {
                            "name": "rust-local-agent",
                            "version": "0.2.0"
                        }
                    });

                    if let Err(e) = transport.request("initialize", Some(init_params)).await {
                        eprintln!("⚠️ MCP initialize failed for '{}': {}", server_name, e);
                        continue;
                    }
                    let _ = transport.notify("notifications/initialized").await;

                    if let Ok(list_res) = transport.request("tools/list", Some(json!({}))).await {
                        if let Some(arr) = list_res["tools"].as_array() {
                            for t in arr {
                                let remote_name = t["name"].as_str().unwrap_or("").to_string();
                                if remote_name.is_empty() {
                                    continue;
                                }
                                let description = t["description"]
                                    .as_str()
                                    .unwrap_or("External MCP tool.")
                                    .to_string();
                                let input_schema = t
                                    .get("inputSchema")
                                    .cloned()
                                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));

                                discovered_tools.push(McpToolInfo {
                                    server_name: server_name.clone(),
                                    exposed_name: format_mcp_tool_name(&server_name, &remote_name),
                                    remote_name,
                                    description,
                                    input_schema,
                                });
                            }
                        }
                    }

                    clients.insert(server_name, Arc::new(Mutex::new(transport)));
                }
                Err(e) => {
                    eprintln!("⚠️ Could not start MCP server '{}': {}", server_name, e);
                }
            }
        }

        Self {
            clients: Arc::new(clients),
            tools: discovered_tools,
        }
    }

    pub fn discovered_tools(&self) -> &[McpToolInfo] {
        &self.tools
    }

    pub fn server_count(&self) -> usize {
        self.clients.len()
    }

    pub async fn call_tool(&self, exposed_name: &str, arguments: &Value) -> Result<String> {
        let tool = self
            .tools
            .iter()
            .find(|t| t.exposed_name == exposed_name)
            .with_context(|| format!("MCP tool not found: {}", exposed_name))?;

        let transport = self
            .clients
            .get(&tool.server_name)
            .with_context(|| format!("MCP server '{}' is not connected", tool.server_name))?;

        let mut guard = transport.lock().await;
        let result = guard
            .request(
                "tools/call",
                Some(json!({
                    "name": tool.remote_name,
                    "arguments": arguments
                })),
            )
            .await?;

        Ok(extract_mcp_text_content(&result))
    }
}

pub fn format_mcp_tool_name(server: &str, tool: &str) -> String {
    let sanitize = |s: &str| -> String {
        s.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect()
    };
    format!("mcp_{}__{}", sanitize(server), sanitize(tool))
}

pub fn extract_mcp_text_content(result: &Value) -> String {
    if let Some(items) = result["content"].as_array() {
        let parts: Vec<String> = items
            .iter()
            .filter_map(|item| item["text"].as_str().map(str::to_string))
            .collect();
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    serde_json::to_string_pretty(result).unwrap_or_else(|_| result.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mcp_config_and_formats_tool_names() {
        let json_cfg = r#"{
            "mcpServers": {
                "sqlite-db": {
                    "command": "uvx",
                    "args": ["mcp-server-sqlite", "--db-path", "data.db"]
                }
            }
        }"#;
        let parsed: McpConfigFile = serde_json::from_str(json_cfg).unwrap();
        assert!(parsed.mcp_servers.contains_key("sqlite-db"));
        assert_eq!(
            format_mcp_tool_name("sqlite-db", "read-query"),
            "mcp_sqlite_db__read_query"
        );
    }

    #[test]
    fn extracts_text_from_mcp_content_array() {
        let res = json!({
            "content": [
                { "type": "text", "text": "Row 1" },
                { "type": "text", "text": "Row 2" }
            ]
        });
        assert_eq!(extract_mcp_text_content(&res), "Row 1\nRow 2");
    }
}
