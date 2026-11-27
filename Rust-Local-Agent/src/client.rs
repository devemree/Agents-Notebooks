use anyhow::{Context, Result};
use colored::Colorize;
use reqwest::Client;
use serde::{Deserialize, Serialize};

/// OpenAI-compatible function call definition inside a tool call.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Eq)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// OpenAI-compatible tool call emitted by the assistant.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

/// OpenAI-compatible chat message supporting assistant tool calls and tool outputs.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(content: Option<String>, tool_calls: Option<Vec<ToolCall>>) -> Self {
        Self {
            role: "assistant".to_string(),
            content,
            reasoning_content: None,
            tool_calls,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
        }
    }
}

/// OpenAI-compatible function declaration for native tool calling.
#[derive(Debug, Serialize, Clone)]
pub struct FunctionSchema {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// Top-level OpenAI tool descriptor (`type = "function"`).
#[derive(Debug, Serialize, Clone)]
pub struct ToolSchema {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionSchema,
}

impl ToolSchema {
    pub fn function(name: String, description: String, parameters: serde_json::Value) -> Self {
        Self {
            kind: "function".to_string(),
            function: FunctionSchema {
                name,
                description,
                parameters,
            },
        }
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [ToolSchema]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a str>,
}

#[derive(Debug, Deserialize)]
struct ApiResponseMessage {
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ApiResponseMessage,
}

#[derive(Debug, Deserialize, Default)]
struct PromptTokensDetails {
    cached_tokens: Option<u32>,
}

#[derive(Debug, Deserialize, Default)]
struct ApiUsage {
    total_tokens: Option<u32>,
    prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Debug, Deserialize, Default)]
struct ApiTimings {
    prompt_per_second: Option<f64>,
    predicted_per_second: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
    usage: Option<ApiUsage>,
    timings: Option<ApiTimings>,
}

#[derive(Debug, Deserialize)]
struct ModelsListResponse {
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
    loaded: Option<bool>,
    quant: Option<String>,
}

/// Local inference telemetry reported per LLM turn.
#[derive(Debug, Clone, Default)]
pub struct TurnTelemetry {
    pub total_tokens: Option<u32>,
    pub cached_tokens: Option<u32>,
    pub prompt_per_second: Option<f64>,
    pub predicted_per_second: Option<f64>,
}

/// Parsed response from a single LLM completion call.
#[derive(Debug, Clone)]
pub struct LlmTurnResponse {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub telemetry: TurnTelemetry,
}

#[derive(Clone)]
pub struct LocalLlmClient {
    client: Client,
    base_url: String,
    api_key: String,
    model: String,
}

impl LocalLlmClient {
    pub fn new(base_url: String, api_key: String, model: String) -> Self {
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(180))
                .build()
                .unwrap_or_default(),
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            model,
        }
    }

    pub fn model_name(&self) -> &str {
        &self.model
    }

    /// Ensures the target model is loaded on Unsloth Studio before starting the agent loop.
    pub async fn ensure_model_loaded(&self) -> Result<()> {
        let models_url = format!("{}/models", self.base_url);
        let resp = match self
            .client
            .get(&models_url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                anyhow::bail!("Failed to reach local LLM endpoint {}: {}", models_url, e);
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Model discovery failed [{}]: {}", status, body);
        }

        let list: ModelsListResponse = match resp.json().await {
            Ok(parsed) => parsed,
            Err(_) => return Ok(()),
        };

        let matching = list.data.iter().find(|m| m.id == self.model);
        let already_loaded = matching.and_then(|m| m.loaded).unwrap_or(false);
        if already_loaded {
            return Ok(());
        }

        // Only attempt Unsloth Studio auto-load when the endpoint exposes `loaded: false`.
        let explicitly_unloaded = matching.and_then(|m| m.loaded) == Some(false);
        if !explicitly_unloaded {
            return Ok(());
        }

        let (model_path, quant_from_id) = split_model_variant(&self.model);
        let gguf_variant = quant_from_id.or_else(|| matching.and_then(|m| m.quant.as_deref()));

        let root_url = self.base_url.strip_suffix("/v1").unwrap_or(&self.base_url);
        let load_url = format!("{}/api/inference/load", root_url);

        println!(
            "{} Loading '{}' into Unsloth Studio VRAM...",
            "⏳ [Loader]".yellow().bold(),
            self.model.cyan()
        );

        let mut payload = serde_json::json!({ "model_path": model_path });
        if let Some(variant) = gguf_variant {
            payload["gguf_variant"] = serde_json::Value::String(variant.to_string());
        }

        let load_resp = self
            .client
            .post(&load_url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("Failed calling {}", load_url))?;

        if !load_resp.status().is_success() {
            let status = load_resp.status();
            let body = load_resp.text().await.unwrap_or_default();
            anyhow::bail!("Unsloth Studio model load failed [{}]: {}", status, body);
        }

        println!("{} Model '{}' ready!\n", "✅ [Loader]".green().bold(), self.model.cyan());
        Ok(())
    }

    /// Plain text chat completion without tool definitions (used by Skill++ and memory synthesis).
    pub async fn chat(
        &self,
        messages: &[ChatMessage],
        temperature: f32,
        max_tokens: Option<u32>,
    ) -> Result<String> {
        let turn = self
            .chat_with_tools(messages, None, temperature, max_tokens)
            .await?;
        Ok(turn.content.unwrap_or_default())
    }

    /// Chat completion supporting native OpenAI `tools` schemas and reasoning telemetry.
    pub async fn chat_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolSchema]>,
        temperature: f32,
        max_tokens: Option<u32>,
    ) -> Result<LlmTurnResponse> {
        let endpoint = format!("{}/chat/completions", self.base_url);
        let tool_choice = tools.filter(|t| !t.is_empty()).map(|_| "auto");
        let tools_opt = tools.filter(|t| !t.is_empty());

        let payload = ChatCompletionRequest {
            model: &self.model,
            messages,
            temperature,
            max_tokens,
            tools: tools_opt,
            tool_choice,
        };

        let response = self
            .client
            .post(&endpoint)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&payload)
            .send()
            .await
            .context("Failed to connect to local LLM server")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("LLM API Error [{}]: {}", status, body);
        }

        let resp_json: ChatCompletionResponse = response
            .json()
            .await
            .context("Failed to parse LLM response as JSON")?;

        let choice = resp_json
            .choices
            .into_iter()
            .next()
            .context("LLM returned empty choices array")?;

        let (clean_content, extracted_think) = match choice.message.content {
            Some(raw) => extract_think_blocks(&raw),
            None => (None, None),
        };

        let reasoning = choice
            .message
            .reasoning_content
            .filter(|s| !s.trim().is_empty())
            .or(extracted_think);

        let telemetry = TurnTelemetry {
            total_tokens: resp_json.usage.as_ref().and_then(|u| u.total_tokens),
            cached_tokens: resp_json
                .usage
                .as_ref()
                .and_then(|u| u.prompt_tokens_details.as_ref())
                .and_then(|d| d.cached_tokens),
            prompt_per_second: resp_json.timings.as_ref().and_then(|t| t.prompt_per_second),
            predicted_per_second: resp_json.timings.as_ref().and_then(|t| t.predicted_per_second),
        };

        Ok(LlmTurnResponse {
            content: clean_content,
            reasoning,
            tool_calls: choice.message.tool_calls.unwrap_or_default(),
            telemetry,
        })
    }
}

/// Splits `"org/model:QUANT"` into `("org/model", Some("QUANT"))`.
pub fn split_model_variant(model_id: &str) -> (&str, Option<&str>) {
    match model_id.split_once(':') {
        Some((path, variant)) if !variant.is_empty() => (path, Some(variant)),
        _ => (model_id, None),
    }
}

/// Separates inline `<think>...</think>` blocks from final assistant content.
pub fn extract_think_blocks(raw: &str) -> (Option<String>, Option<String>) {
    if let Some(start) = raw.find("<think>") {
        if let Some(rel_end) = raw[start + "<think>".len()..].find("</think>") {
            let think_start = start + "<think>".len();
            let think_end = think_start + rel_end;
            let reasoning = raw[think_start..think_end].trim().to_string();

            let mut cleaned = String::new();
            cleaned.push_str(raw[..start].trim());
            let after = raw[think_end + "</think>".len()..].trim();
            if !cleaned.is_empty() && !after.is_empty() {
                cleaned.push('\n');
            }
            cleaned.push_str(after);

            let content_opt = if cleaned.trim().is_empty() {
                None
            } else {
                Some(cleaned.trim().to_string())
            };
            let reasoning_opt = if reasoning.is_empty() {
                None
            } else {
                Some(reasoning)
            };
            return (content_opt, reasoning_opt);
        }
    }

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        (None, None)
    } else {
        (Some(raw.to_string()), None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_model_variant_cleanly() {
        assert_eq!(
            split_model_variant("unsloth/Qwen3.5-4B-MTP-GGUF:UD-Q4_K_XL"),
            ("unsloth/Qwen3.5-4B-MTP-GGUF", Some("UD-Q4_K_XL"))
        );
        assert_eq!(
            split_model_variant("unsloth/Qwen3.5-4B-MTP-GGUF"),
            ("unsloth/Qwen3.5-4B-MTP-GGUF", None)
        );
    }

    #[test]
    fn extracts_inline_think_tags() {
        let (content, reasoning) =
            extract_think_blocks("<think>check src first</think>\nFINAL_ANSWER: Done.");
        assert_eq!(reasoning.as_deref(), Some("check src first"));
        assert_eq!(content.as_deref(), Some("FINAL_ANSWER: Done."));
    }
}
