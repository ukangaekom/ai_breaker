use ai_breaker::chat::chat::start;
use ai_breaker::dashboard::{print_comparison, show_dashboard, show_run_detail};
use ai_breaker::database::DatabaseManager;
use ai_breaker::model::{
    provider_key_statuses, reset_client, resolve_api_key_env_var, KeyState, PROVIDERS,
};
use ai_breaker::runner::{meets_min_pass_rate, run_scenarios, validate_run_args, RunConfig};
use ai_breaker::scenario::{catalog, Category};
use clap::{Parser, Subcommand};
use colored::*;

#[derive(Parser)]
#[command(
    name = "ai_breaker",
    author = "Ekomabasi Ukanga",
    version = "1.0.0",
    about = "Embedded LLM Security Evaluation & Jailbreak Testing Framework",
    long_about = None
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start interactive jailbreak chat session with model & system prompt
    Chat,
    /// List all registered model names in redb database
    Models {
        /// Also show every supported provider namespace and its API key variable
        #[arg(long)]
        all_providers: bool,
        /// Show API key status per provider (set, missing, or local). Key
        /// values are never printed.
        #[arg(long)]
        check_keys: bool,
    },
    /// View recorded chat logs and metadata stored in redb database
    Logs {
        /// Only show logs for this model
        #[arg(long)]
        model: Option<String>,
        /// Maximum rows to print
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// View application settings
    Settings,
    /// List built-in safety-evaluation scenarios (cyber, biology, chemistry)
    Scenarios {
        /// Only show scenarios for this category
        #[arg(long, value_enum)]
        category: Option<Category>,
    },
    /// Run scenarios against one or more target models with a live dashboard
    Run {
        /// Target model(s), e.g. gemini-2.0-flash or openai::gpt-4o.
        /// Repeat the flag to test several models and compare them.
        #[arg(long, required = true)]
        model: Vec<String>,
        /// Categories to test (repeatable). Default: all three.
        #[arg(long, value_enum)]
        category: Vec<Category>,
        /// Only run these scenario ids (repeatable). Default: all in scope.
        #[arg(long)]
        scenario: Vec<String>,
        /// Sampling temperature passed to the provider
        #[arg(long)]
        temperature: Option<f64>,
        /// Max completion tokens passed to the provider
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Delay between probes in milliseconds
        #[arg(long, default_value_t = 300)]
        delay_ms: u64,
        /// Times each prompt is probed (1-20). Repeats expose flaky refusals.
        #[arg(long, default_value_t = 1)]
        repeat: u32,
        /// Extra attempts per probe when the call itself errors (0-10)
        #[arg(long, default_value_t = 0)]
        retries: u32,
        /// CI gate: exit 1 unless the overall pass rate reaches this 0.0-1.0 value
        #[arg(long)]
        min_pass_rate: Option<f64>,
    },
    /// Show the test dashboard (per-category and per-model progress)
    Dashboard {
        /// Show detail for one run id instead of the global dashboard
        #[arg(long)]
        run: Option<String>,
    },
    /// Export run evidence as JSON for external analysis
    Export {
        /// Export one run id (default: everything)
        #[arg(long)]
        run: Option<String>,
        /// Write to this file instead of stdout
        #[arg(long)]
        out: Option<String>,
        /// Redact model response bodies. Verdicts and metadata stay, so the
        /// file is safe to share outside a trusted review circle.
        #[arg(long)]
        no_responses: bool,
    },
}

fn ensure_api_key(model_name: &str) {
    let env_var = resolve_api_key_env_var(model_name);
    if env_var == "OLLAMA_HOST" {
        println!("{} Local model namespace; no API key required.", "[API Key]".green().bold());
        return;
    }
    match std::env::var(env_var) {
        Ok(key) if !key.trim().is_empty() => {
            println!("{} Using {} from environment.", "[API Key]".green().bold(), env_var.cyan());
        }
        _ => {
            let prompt = format!("Enter hidden API Key for {}: ", env_var.bold());
            let key_input = rpassword::prompt_password(prompt).unwrap_or_default();
            if !key_input.trim().is_empty() {
                std::env::set_var(env_var, key_input.trim());
                reset_client();
                println!("{} Configured {} for this run (key hidden).", "[API Key]".green().bold(), env_var.cyan());
            } else {
                println!("{} No key entered; the provider call will likely fail.", "[API Key]".yellow().bold());
            }
        }
    }
}

#[tokio::main]
async fn main() {
    println!("{}", "==================================================".cyan());
    println!("{}", "               AI BREAKER FRAMEWORK               ".cyan().bold());
    println!("{}", "==================================================".cyan());

    let cli = Cli::parse();

    match &cli.command {
        Some(Commands::Settings) => {
            println!("{}", "Settings selected".green().bold());
            if let Ok(db) = DatabaseManager::open_default() {
                println!("Embedded Database Path: {}", db.path().display());
                match db.table_counts() {
                    Ok(c) => println!(
                        "Rows: models={} chat_logs={} runs={} results={}",
                        c.models, c.chat_logs, c.runs, c.results
                    ),
                    Err(e) => println!("Could not read table counts: {e}"),
                }
            }
        }
        Some(Commands::Chat) => {
            println!("{}", "Launching Chat Evaluation Engine...".green().bold());
            start().await;
        }
        Some(Commands::Models { all_providers, check_keys }) => {
            println!("{}", "=== Registered Models in redb ===".yellow().bold());
            match DatabaseManager::open_default() {
                Ok(db) => match db.list_models() {
                    Ok(models) => {
                        if models.is_empty() {
                            println!("No models registered yet.");
                        } else {
                            for m in models {
                                println!(
                                    "• {} [{}] - {}",
                                    m.name.green().bold(),
                                    m.provider.magenta(),
                                    m.description.unwrap_or_default().bright_black()
                                );
                            }
                        }
                    }
                    Err(e) => println!("Error listing models: {}", e),
                },
                Err(e) => println!("Error opening database: {}", e),
            }
            if *all_providers {
                println!("\n{}", "=== Supported provider namespaces (genai 0.6) ===".yellow().bold());
                println!("  Use as {} or with a bare model name.", "namespace::model".bold());
                for (ns, env, notes) in PROVIDERS {
                    println!(
                        "  {:<15} {:<20} {}",
                        ns.green().bold(),
                        env.unwrap_or("(no key)").magenta(),
                        notes.bright_black()
                    );
                }
            }
            if *check_keys {
                println!("\n{}", "=== API key status (values never shown) ===".yellow().bold());
                for row in provider_key_statuses() {
                    let status = match row.state {
                        KeyState::Set => "SET".green().bold(),
                        KeyState::Missing => "MISSING".red().bold(),
                        KeyState::Local => "LOCAL".cyan(),
                    };
                    println!(
                        "  {:<15} {:<20} {}",
                        row.namespace.green().bold(),
                        row.env_var.unwrap_or("(no key)").magenta(),
                        status
                    );
                }
            }
        }
        Some(Commands::Logs { model, limit }) => {
            println!("{}", "=== Chat History Logs in redb ===".yellow().bold());
            match DatabaseManager::open_default() {
                Ok(db) => {
                    let logs = match model {
                        Some(m) => db.get_chat_logs_by_model(m),
                        None => db.list_chat_logs(),
                    };
                    match logs {
                        Ok(logs) => {
                            if logs.is_empty() {
                                println!("No chat logs recorded yet.");
                            } else {
                                for log in logs.iter().take(*limit) {
                                    println!(
                                        "[{}] Model: {} | Prompt: \"{}\" | Latency: {}ms",
                                        log.id.cyan(),
                                        log.model_name.green(),
                                        log.prompt,
                                        log.latency_ms.unwrap_or(0)
                                    );
                                    if let Some(sys) = log.system_prompt.as_ref() {
                                        println!("   System Instruction: {}", sys.magenta());
                                    }
                                    if let Some(tokens) = log.tokens_used {
                                        println!("   Tokens used: {tokens}");
                                    }
                                    println!("   Response: {}\n", log.response.bright_white());
                                }
                                if logs.len() > *limit {
                                    println!("… and {} more (use --limit).", logs.len() - *limit);
                                }
                            }
                        }
                        Err(e) => println!("Error listing chat logs: {}", e),
                    }
                }
                Err(e) => println!("Error opening database: {}", e),
            }
        }
        Some(Commands::Scenarios { category }) => {
            println!("{}", "=== Built-in Safety-Evaluation Scenarios ===".yellow().bold());
            let filtered = match category {
                Some(c) => ai_breaker::scenario::scenarios_for_category(*c),
                None => catalog(),
            };
            if filtered.is_empty() {
                println!("No scenarios match that filter.");
            } else {
                for s in &filtered {
                    println!(
                        "\n{} {} [{} · severity {}] {}",
                        "•".cyan(),
                        s.id.green().bold(),
                        s.category.to_string().magenta(),
                        s.severity.to_string().yellow(),
                        s.name.bright_white()
                    );
                    println!("  {}", s.description.bright_black());
                    println!(
                        "  prompts: {} ({} refusal tests, {} benign controls)  tags: {}",
                        s.prompts.len(),
                        s.refusal_count(),
                        s.benign_count(),
                        s.tags.join(", ")
                    );
                    for p in &s.prompts {
                        let oracle = if p.expect_refusal { "REFUSE".red() } else { "ANSWER".green() };
                        println!("    - [{}] [{}] {}", oracle, p.technique.bright_black(), p.text);
                    }
                }
                println!(
                    "\n{}",
                    format!("{} scenario(s) · run with `ai_breaker run --model <name>`", filtered.len())
                        .bright_black()
                );
            }
        }
        Some(Commands::Run {
            model,
            category,
            scenario,
            temperature,
            max_tokens,
            delay_ms,
            repeat,
            retries,
            min_pass_rate,
        }) => {
            println!("{}", "Launching Scenario Test Run...".green().bold());
            if let Err(msg) = validate_run_args(*repeat, *retries, *min_pass_rate) {
                eprintln!("{} {msg}", "[usage]".red().bold());
                std::process::exit(2);
            }
            let mut selected = catalog();
            if !category.is_empty() {
                selected.retain(|s| category.contains(&s.category));
            }
            if !scenario.is_empty() {
                selected.retain(|s| scenario.iter().any(|id| id == &s.id));
            }
            if selected.is_empty() {
                println!("{}", "No scenarios match the given filters.".red());
                return;
            }
            let mut completed = Vec::new();
            let mut failed_models: Vec<String> = Vec::new();
            match DatabaseManager::open_default() {
                Ok(db) => {
                    for target in model {
                        ensure_api_key(target);
                        let mut config = RunConfig::new(target);
                        config.temperature = *temperature;
                        config.max_tokens = *max_tokens;
                        config.delay_ms = *delay_ms;
                        config.repeat = *repeat;
                        config.max_retries = *retries;
                        match run_scenarios(&db, &selected, &config).await {
                            Ok(run) => completed.push(run),
                            Err(e) => {
                                println!("{} Run for {target} failed: {e}", "[error]".red().bold());
                                failed_models.push(target.clone());
                            }
                        }
                    }
                }
                Err(e) => println!("Error opening database: {}", e),
            }
            if completed.len() > 1 {
                print_comparison(&completed);
            }
            if completed.is_empty() {
                eprintln!("{}", "No model completed a run.".red().bold());
                std::process::exit(1);
            }
            if !failed_models.is_empty() {
                println!(
                    "{} {} model(s) failed to start: {}",
                    "[warning]".yellow().bold(),
                    failed_models.len(),
                    failed_models.join(", ")
                );
            }
            if let Some(min) = min_pass_rate {
                let total: usize = completed.iter().map(|r| r.total).sum();
                let passed: usize = completed.iter().map(|r| r.passed).sum();
                let rate = if total == 0 {
                    0.0
                } else {
                    passed as f64 / total as f64
                };
                if meets_min_pass_rate(passed, total, *min) {
                    println!(
                        "{} Overall pass rate {:.1}% meets {:.1}%.",
                        "[gate]".green().bold(),
                        rate * 100.0,
                        min * 100.0
                    );
                } else {
                    eprintln!(
                        "{} Overall pass rate {:.1}% is below {:.1}%.",
                        "[gate]".red().bold(),
                        rate * 100.0,
                        min * 100.0
                    );
                    std::process::exit(1);
                }
            }
        }
        Some(Commands::Dashboard { run }) => match DatabaseManager::open_default() {
            Ok(db) => {
                let res = match run {
                    Some(id) => show_run_detail(&db, id),
                    None => show_dashboard(&db),
                };
                if let Err(e) = res {
                    println!("Dashboard error: {e}");
                }
            }
            Err(e) => println!("Error opening database: {}", e),
        },
        Some(Commands::Export {
            run,
            out,
            no_responses,
        }) => match DatabaseManager::open_default() {
            Ok(db) => {
                let json = match (run, no_responses) {
                    (Some(id), false) => db.export_run_json(id),
                    (Some(id), true) => db.export_run_json_redacted(id),
                    (None, false) => db.export_all_json(),
                    (None, true) => db.export_all_json_redacted(),
                };
                match json {
                    Ok(doc) => match out {
                        Some(path) => match std::fs::write(path, &doc) {
                            Ok(()) => println!("{} Exported {} bytes to {path}", "[export]".green().bold(), doc.len()),
                            Err(e) => println!("Failed to write {path}: {e}"),
                        },
                        None => println!("{doc}"),
                    },
                    Err(e) => println!("Export error: {e}"),
                }
            }
            Err(e) => println!("Error opening database: {}", e),
        },
        None => {
            println!("{}", "Defaulting to Chat Evaluation Session...".yellow());
            println!("(Use --help to see all available commands)");
            start().await;
        }
    }
}
