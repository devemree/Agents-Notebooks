use crate::client::{ChatMessage, LocalLlmClient, TurnTelemetry};
use crate::memory::{extract_first_json_object, AgentMemoryStore, AgentTrace, TraceStep};
use crate::policy::current_unix_seconds;
use crate::tools::{truncate_utf8, ToolManager};
use anyhow::Result;
use colored::Colorize;
use std::time::Instant;

/// Autonomous agent engine combining OpenAI native tool-calling, ReAct fallback,
/// WikiTrace memory, failure-trace guardrails, and loop protection.
pub struct ReactAgent {
    llm: LocalLlmClient,
    tools: ToolManager,
    memory: AgentMemoryStore,
    max_steps: usize,
    use_memory: bool,
    force_plain_react: bool,
}

impl ReactAgent {
    pub fn new(
        llm: LocalLlmClient,
        tools: ToolManager,
        memory: AgentMemoryStore,
        max_steps: usize,
        use_memory: bool,
        force_plain_react: bool,
    ) -> Self {
        Self {
            llm,
            tools,
            memory,
            max_steps,
            use_memory,
            force_plain_react,
        }
    }

    pub fn tools(&self) -> &ToolManager {
        &self.tools
    }

    pub fn tools_mut(&mut self) -> &mut ToolManager {
        &mut self.tools
    }

    pub fn memory(&self) -> &AgentMemoryStore {
        &self.memory
    }

    pub async fn run(&self, user_goal: &str) -> Result<String> {
        let run_start = Instant::now();
        let trace_id = AgentMemoryStore::new_trace_id(user_goal);
        let openai_tools = if self.force_plain_react {
            Vec::new()
        } else {
            self.tools.to_openai_tools()
        };

        let tools_text = self.tools.get_tools_description();
        let memory_context = if self.use_memory {
            self.memory.build_context_block(user_goal)
        } else {
            String::new()
        };

        let memory_section = if memory_context.is_empty() {
            String::new()
        } else {
            format!("\n\n{}", memory_context)
        };

        let system_prompt = if self.force_plain_react {
            format!(
                r#"You are a high-performance autonomous AI agent built in Rust.
Accomplish the user's task accurately using the available workspace tools.

AVAILABLE TOOLS:
{tools_text}

BEHAVIORAL RULES (ReAct Loop):
1. Think concisely: "THOUGHT: <your reasoning>"
2. When a tool is needed, emit strictly ONE call per step:
ACTION: {{"tool": "<tool_name>", "args": {{<parameters>}}}}
3. When finished, output:
FINAL_ANSWER: <clear, concise answer in English>{memory_section}"#
            )
        } else {
            format!(
                r#"You are a high-performance autonomous AI agent built in Rust.
Accomplish the user's goal using the registered function tools whenever workspace inspection, execution, search, or audio transcription is required.

TOOL USAGE RULES:
- Pay strict attention to tool boundaries and negative constraints ("Do NOT use this for...").
- Verify workspace facts via tools before claiming file paths, symbols, or command outputs.
- When finished, respond directly in clear, concise English without inventing unverified results.{memory_section}"#
            )
        };

        let mut conversation: Vec<ChatMessage> = vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_goal),
        ];

        println!("\n{}", "=".repeat(64).cyan());
        println!("{} {}", "🎯 Goal: ".bold().cyan(), user_goal.white().bold());
        println!(
            "{} {}  |  {} {}",
            "🧠 Model:".bold().cyan(),
            self.llm.model_name().yellow(),
            "Mode:".bold().cyan(),
            if self.force_plain_react {
                "Text ReAct"
            } else {
                "Native Tools + ReAct Fallback"
            }
            .green()
        );
        if !memory_context.is_empty() {
            println!(
                "{} WikiTrace / Guardrails injected from .agent_state/",
                "🧬 Memory:".bold().magenta()
            );
        }
        println!("{}\n", "=".repeat(64).cyan());

        let mut trace_steps: Vec<TraceStep> = Vec::new();
        let mut last_call_sig: Option<String> = None;
        let mut consecutive_repeats: usize = 0;
        let mut last_telemetry = TurnTelemetry::default();
        let mut final_answer = String::new();
        let mut succeeded = false;

        for step in 1..=self.max_steps {
            println!("{} {}/{}", "🔄 Step".bold().blue(), step, self.max_steps);

            let tools_slice = if openai_tools.is_empty() {
                None
            } else {
                Some(openai_tools.as_slice())
            };

            let turn = self
                .llm
                .chat_with_tools(&conversation, tools_slice, 0.2, Some(1024))
                .await?;
            last_telemetry = turn.telemetry.clone();

            if let Some(ref thought) = turn.reasoning {
                let preview = truncate_utf8(thought.trim(), 180);
                println!("  {} {}", "💭 Thinking:".bright_black(), preview.bright_black());
            }

            // 1. Primary path: OpenAI-native structured tool_calls
            if !turn.tool_calls.is_empty() {
                conversation.push(ChatMessage::assistant(
                    turn.content.clone(),
                    Some(turn.tool_calls.clone()),
                ));

                for tc in &turn.tool_calls {
                    let args_val: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                        .unwrap_or_else(|_| serde_json::json!({}));

                    let call_sig = format!("{}:{}", tc.function.name, args_val);
                    if last_call_sig.as_deref() == Some(call_sig.as_str()) {
                        consecutive_repeats += 1;
                    } else {
                        last_call_sig = Some(call_sig);
                        consecutive_repeats = 0;
                    }

                    let (obs_text, step_ok) = if consecutive_repeats >= 2 {
                        (
                            format!(
                                "Loop guardrail triggered: '{}' was repeated with identical arguments. Use the previous observation or choose a different approach.",
                                tc.function.name
                            ),
                            false,
                        )
                    } else {
                        println!(
                            "  {} {}({})",
                            "⚡ Tool Call:".bold().magenta(),
                            tc.function.name.bold().yellow(),
                            truncate_utf8(&args_val.to_string(), 140).bright_black()
                        );

                        match self.tools.execute(&tc.function.name, &args_val).await {
                            Ok(out) => (out, true),
                            Err(e) => (format!("Tool execution error: {}", e), false),
                        }
                    };

                    let display_obs = truncate_utf8(obs_text.trim(), 500);
                    println!(
                        "  {} {}",
                        if step_ok {
                            "👁️ Observation:".bold().blue()
                        } else {
                            "⚠️ Tool Error:".bold().red()
                        },
                        display_obs
                    );

                    trace_steps.push(TraceStep {
                        step_index: trace_steps.len() + 1,
                        tool: tc.function.name.clone(),
                        args: args_val.to_string(),
                        observation: obs_text.clone(),
                        success: step_ok,
                    });

                    conversation.push(ChatMessage::tool_result(
                        &tc.id,
                        &tc.function.name,
                        obs_text,
                    ));
                }
                continue;
            }

            // 2. Fallback path: Text ReAct / Final answer parsing
            let raw_text = turn.content.unwrap_or_default();
            let trimmed = raw_text.trim();
            conversation.push(ChatMessage::assistant(Some(raw_text.clone()), None));

            if let Some(answer) = parse_final_answer(trimmed) {
                final_answer = answer;
                succeeded = true;
                break;
            }

            if let Some((tool_name, tool_args)) = parse_react_action(trimmed) {
                println!(
                    "  {} {}({})",
                    "⚡ Tool Call (ReAct):".bold().magenta(),
                    tool_name.bold().yellow(),
                    truncate_utf8(&tool_args.to_string(), 140).bright_black()
                );

                let (obs_text, step_ok) = match self.tools.execute(&tool_name, &tool_args).await {
                    Ok(out) => (out, true),
                    Err(e) => (format!("Tool execution error: {}", e), false),
                };

                println!(
                    "  {} {}",
                    if step_ok {
                        "👁️ Observation:".bold().blue()
                    } else {
                        "⚠️ Tool Error:".bold().red()
                    },
                    truncate_utf8(obs_text.trim(), 500)
                );

                trace_steps.push(TraceStep {
                    step_index: trace_steps.len() + 1,
                    tool: tool_name,
                    args: tool_args.to_string(),
                    observation: obs_text.clone(),
                    success: step_ok,
                });

                conversation.push(ChatMessage::user(format!("OBSERVATION: {}", obs_text)));
                continue;
            }

            // Direct response without ACTION:/THOUGHT: markers
            if !trimmed.is_empty() && !trimmed.contains("ACTION:") {
                final_answer = trimmed.to_string();
                succeeded = true;
                break;
            }
        }

        if !succeeded && final_answer.is_empty() {
            final_answer = "Maximum step limit reached before producing a final answer.".to_string();
            println!("{}", "⚠️ Maximum step limit reached.".yellow());
        } else {
            println!("\n{}", "✅ Final Answer:".bold().green());
            println!("{}\n", final_answer.white());
        }

        print_telemetry(&last_telemetry, run_start.elapsed().as_millis());

        let trace = AgentTrace {
            trace_id: trace_id.clone(),
            timestamp_unix: current_unix_seconds(),
            goal: user_goal.to_string(),
            steps: trace_steps,
            final_answer: final_answer.clone(),
            succeeded,
        };

        if self.use_memory {
            if let Err(e) = self.memory.record_trace(&trace) {
                eprintln!("  ⚠️ Trace persistence error: {}", e);
            } else if succeeded && !trace.steps.is_empty() {
                match self.memory.learn_from_trace(&trace, &self.llm).await {
                    Ok(Some(mem)) => {
                        println!(
                            "  {} Saved WikiTrace insight [{}]: {}\n",
                            "🧬 [Memory]".bright_magenta(),
                            mem.evidence_trace_id.cyan(),
                            mem.insight.bright_black()
                        );
                    }
                    Ok(None) => {}
                    Err(e) => {
                        eprintln!("  ⚠️ Memory distillation skipped: {}", e);
                    }
                }
            }
        }

        Ok(final_answer)
    }
}

fn parse_final_answer(text: &str) -> Option<String> {
    let idx = text.find("FINAL_ANSWER:")?;
    let ans = text[idx + "FINAL_ANSWER:".len()..].trim();
    if ans.is_empty() {
        None
    } else {
        Some(ans.to_string())
    }
}

fn parse_react_action(text: &str) -> Option<(String, serde_json::Value)> {
    let idx = text.find("ACTION:")?;
    let after = &text[idx + "ACTION:".len()..];
    let json_slice = extract_first_json_object(after)?;
    let parsed: serde_json::Value = serde_json::from_str(json_slice).ok()?;
    let tool = parsed["tool"].as_str()?.trim().to_string();
    if tool.is_empty() {
        return None;
    }
    let args = parsed
        .get("args")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    Some((tool, args))
}

fn print_telemetry(t: &TurnTelemetry, wall_ms: u128) {
    let prefill = t
        .prompt_per_second
        .map(|s| format!("{:.0} p/s", s))
        .unwrap_or_else(|| "n/a".to_string());
    let decode = t
        .predicted_per_second
        .map(|s| format!("{:.1} tok/s", s))
        .unwrap_or_else(|| "n/a".to_string());
    let cached = t.cached_tokens.unwrap_or(0);
    let tokens = t.total_tokens.unwrap_or(0);
    println!(
        "{}",
        format!(
            "📊 Telemetry: decode={} | prefill={} | total_tokens={} | kv_cached={} | elapsed={}ms",
            decode, prefill, tokens, cached, wall_ms
        )
        .bright_black()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_react_action_even_with_trailing_commentary() {
        let output = "THOUGHT: inspect src\nACTION: {\"tool\": \"list_dir\", \"args\": {\"path\": \"src\"}}\nWait for observation.";
        let parsed = parse_react_action(output).unwrap();
        assert_eq!(parsed.0, "list_dir");
        assert_eq!(parsed.1["path"], "src");
    }

    #[test]
    fn parses_final_answer_cleanly() {
        let output = "THOUGHT: complete\nFINAL_ANSWER: Cargo.toml defines tokio 1.41.";
        assert_eq!(
            parse_final_answer(output).as_deref(),
            Some("Cargo.toml defines tokio 1.41.")
        );
    }
}
