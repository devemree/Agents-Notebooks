mod agent;
mod audio;
mod client;
mod mcp;
mod memory;
mod policy;
mod skill_refiner;
mod tools;

use agent::ReactAgent;
use audio::AudioProcessor;
use client::LocalLlmClient;
use colored::Colorize;
use mcp::McpManager;
use memory::AgentMemoryStore;
use policy::{ExecutionMode, SecurityPolicy};
use std::env;
use std::io::{self, Write};
use std::sync::Arc;
use tools::ToolManager;

struct CliOptions {
    enable_skill_plus_plus: bool,
    force_refine: bool,
    yolo: bool,
    use_memory: bool,
    plain_react: bool,
    max_steps: usize,
    task: Option<String>,
}

fn parse_cli_args(raw_args: Vec<String>) -> CliOptions {
    let mut opts = CliOptions {
        enable_skill_plus_plus: false,
        force_refine: false,
        yolo: false,
        use_memory: true,
        plain_react: false,
        max_steps: 8,
        task: None,
    };

    let mut task_parts = Vec::new();
    let mut iter = raw_args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--skill++" | "--refine" => opts.enable_skill_plus_plus = true,
            "--force-refine" => {
                opts.enable_skill_plus_plus = true;
                opts.force_refine = true;
            }
            "--yolo" => opts.yolo = true,
            "--no-memory" => opts.use_memory = false,
            "--plain-react" => opts.plain_react = true,
            "--max-steps" => {
                if let Some(val) = iter.next() {
                    if let Ok(parsed) = val.parse::<usize>() {
                        opts.max_steps = parsed.max(1);
                    }
                }
            }
            _ => task_parts.push(arg),
        }
    }

    if !task_parts.is_empty() {
        opts.task = Some(task_parts.join(" "));
    }
    opts
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    let api_url = env::var("UNSLOTH_API_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8888/v1".to_string());
    let api_key = env::var("UNSLOTH_API_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("UNSLOTH_API_KEY is not set. Add it to Rust-Local-Agent/.env before running.")
        })?;
    let text_model = env::var("UNSLOTH_MODEL")
        .unwrap_or_else(|_| "unsloth/Qwen3.5-4B-MTP-GGUF".to_string());
    let audio_model = env::var("UNSLOTH_AUDIO_MODEL")
        .unwrap_or_else(|_| "LiquidAI/LFM3-Audio-2B-GGUF".to_string());

    let opts = parse_cli_args(env::args().skip(1).collect());
    let workspace_root = env::current_dir()?;
    let exec_mode = if opts.yolo {
        ExecutionMode::Yolo
    } else {
        ExecutionMode::Supervised
    };

    let policy = SecurityPolicy::new(workspace_root.clone(), exec_mode)?;
    let memory = AgentMemoryStore::new(policy.workspace_root());
    let mcp = McpManager::connect_from_workspace(policy.workspace_root()).await;

    let llm_client = LocalLlmClient::new(api_url.clone(), api_key.clone(), text_model.clone());
    let audio_proc = Arc::new(AudioProcessor::new(api_url.clone(), api_key, audio_model.clone()));
    let mut tool_mgr = ToolManager::new(audio_proc, policy, mcp);

    println!("{}", "\n🦀 ========================================================= 🦀".bright_yellow());
    println!("{}", "   RUST LOCAL AI AGENT (2026 SOTA Harness + Skill++ + MCP)   ".bold().bright_white());
    println!("{}", "🦀 ========================================================= 🦀\n".bright_yellow());
    println!("📡 API URL:     {}", api_url.cyan());
    println!("🧠 LLM Model:   {}", text_model.yellow());
    println!("🎙️ Audio Model: {}", audio_model.green());
    println!(
        "🛡️ Policy:      {}  |  {} {}",
        match exec_mode {
            ExecutionMode::Supervised => "Supervised (Workspace Guard)",
            ExecutionMode::Yolo => "YOLO (Autonomous Shell)",
        }
        .magenta(),
        "Tools:".white(),
        format!(
            "{} active ({} MCP servers)",
            tool_mgr.tool_count(),
            tool_mgr.mcp_server_count()
        )
        .cyan()
    );
    println!(
        "🔬 Harness:     {} + {} + {}\n",
        "Skill++".bright_magenta().bold(),
        "WikiTrace Memory".cyan(),
        "Failure Guardrails".green()
    );

    llm_client.ensure_model_loaded().await?;

    if opts.enable_skill_plus_plus {
        tool_mgr
            .optimize_with_skill_plus_plus(&llm_client, &memory, opts.force_refine)
            .await?;
    }

    let mut agent = ReactAgent::new(
        llm_client.clone(),
        tool_mgr,
        memory,
        opts.max_steps,
        opts.use_memory,
        opts.plain_react,
    );

    // One-shot CLI execution
    if let Some(task) = opts.task {
        agent.run(&task).await?;
        return Ok(());
    }

    // Interactive REPL Mode
    println!("{}", "💬 Interactive REPL Mode. Commands:".italic().bright_black());
    println!("{}", "   • /skill++  : Force-refine active tool boundaries (updates live agent)".italic().bright_black());
    println!("{}", "   • /tools    : List active tools and descriptions".italic().bright_black());
    println!("{}", "   • /memory   : Show WikiTrace & Failure Guardrail stats".italic().bright_black());
    println!("{}", "   • /skills   : Show compiled multi-step workflow skills".italic().bright_black());
    println!("{}", "   • q / exit  : Quit\n".italic().bright_black());

    loop {
        print!("{}", "Agent > ".bold().green());
        io::stdout().flush()?;

        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break;
        }

        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }

        match trimmed {
            "exit" | "q" => {
                println!("{}", "Goodbye! 👋".yellow());
                break;
            }
            "/skill++" | "/refine" => {
                println!("\n{}", "🔄 Triggering Live Skill++ Tool Optimization...".magenta().bold());
                let mem_clone = agent.memory().clone();
                if let Err(e) = agent
                    .tools_mut()
                    .optimize_with_skill_plus_plus(&llm_client, &mem_clone, true)
                    .await
                {
                    eprintln!("❌ Failed to optimize tools: {}", e);
                }
            }
            "/tools" => {
                println!("\n{}", "🛠️ Active Tool Library:".bold().cyan());
                for (name, desc, is_mcp) in agent.tools().list_tool_summaries() {
                    let tag = if is_mcp { "[MCP]".magenta() } else { "[BUILTIN]".green() };
                    println!("  {} {} -> {}", tag, name.yellow().bold(), desc.white());
                }
                println!();
            }
            "/memory" => {
                let (traces, memories, failures, skills) = agent.memory().stats();
                println!("\n{}", "🧬 .agent_state/ Summary:".bold().cyan());
                println!("  • Execution traces:        {}", traces);
                println!("  • WikiTrace memories:      {}", memories);
                println!("  • Failure guardrails:      {}", failures);
                println!("  • Compiled workflow skills:{}\n", skills);
            }
            "/skills" => {
                let skills = agent.memory().load_compiled_skills();
                println!("\n{}", "📚 Compiled Workflow Skills:".bold().cyan());
                if skills.is_empty() {
                    println!("  (none yet — complete a multi-step task to compile one)\n");
                } else {
                    for s in skills {
                        println!(
                            "  • {} ({}): {} -> {}",
                            s.name.yellow().bold(),
                            s.source_trace_id.bright_black(),
                            s.description.white(),
                            s.workflow_steps.join(" -> ").cyan()
                        );
                    }
                    println!();
                }
            }
            _ => {
                if let Err(e) = agent.run(trimmed).await {
                    eprintln!("{} {}", "❌ Error:".bold().red(), e);
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_flags_and_preserves_task_string() {
        let parsed = parse_cli_args(vec![
            "--skill++".to_string(),
            "--yolo".to_string(),
            "--max-steps".to_string(),
            "5".to_string(),
            "Inspect".to_string(),
            "Cargo.toml".to_string(),
        ]);

        assert!(parsed.enable_skill_plus_plus);
        assert!(!parsed.force_refine);
        assert!(parsed.yolo);
        assert_eq!(parsed.max_steps, 5);
        assert_eq!(parsed.task.as_deref(), Some("Inspect Cargo.toml"));
    }
}
