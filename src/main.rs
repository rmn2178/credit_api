use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use neon_chat::auth;
use neon_chat::config::{generate_local_api_key, AppConfig, ConfigPaths, ThinkingLevel};
use neon_chat::server;
use neon_chat::storage::Storage;
use neon_chat::tui;
use neon_chat::usage;
use neon_chat::vertex::{
    self, validate_location, validate_model_id, validate_project_id, ChatMessage, VertexClient,
};
use std::io::{self, Write};

#[derive(Debug, Parser)]
#[command(
    name = "neon-chat",
    version,
    about = "Local Rust TUI and OpenAI-compatible API gateway for Google Vertex AI Gemini models"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Create or update local Google Cloud, model, and API server settings.
    Configure,
    /// Check gcloud ADC authentication and display constructed Vertex AI endpoints.
    Doctor,
    /// Send one small request to verify the configured model and permissions.
    Test {
        #[arg(long, default_value = "Reply with exactly: NEON_OK")]
        prompt: String,
    },
    /// Show locally recorded token usage and estimated spend.
    Usage,
    /// Run a local OpenAI-compatible HTTP API server for coding tools (Cline, Continue, Aider, SDKs).
    Serve {
        /// Override bind host (default: 127.0.0.1).
        #[arg(long)]
        host: Option<String>,
        /// Override bind port (default: 8787).
        #[arg(long)]
        port: Option<u16>,
    },
    /// Launch the interactive terminal chat (default command).
    Chat,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let paths = ConfigPaths::discover()?;
    let mut config = AppConfig::load_or_default(&paths)?;
    let storage = Storage::open(&paths.database)?;

    match cli.command.unwrap_or(Commands::Chat) {
        Commands::Configure => {
            configure_interactively(&mut config)?;
            config.save(&paths.config_file)?;
            println!("Configuration saved to {}", paths.config_file.display());
        }
        Commands::Doctor => {
            ensure_configured(&mut config, &paths)?;
            let native_endpoint = vertex::build_endpoint(&config.google)?;
            let openai_endpoint = vertex::build_openai_endpoint(&config.google)?;
            println!("Config:          {}", paths.config_file.display());
            println!("Project:         {}", config.google.project_id);
            println!("Location:        {}", config.google.location);
            println!(
                "Model ID:        {}",
                config.google.model_id.as_deref().unwrap_or("<not set>")
            );
            println!("Native Endpoint: {native_endpoint}");
            println!("OpenAI Endpoint: {openai_endpoint}");
            println!(
                "Local Gateway:   http://{}:{}/v1",
                config.server.host, config.server.port
            );
            let token = auth::get_access_token().await?;
            println!("ADC:             OK (access token acquired; token not displayed)");
            drop(token);
            println!("\nRun `neon-chat test` to verify model availability, or `neon-chat serve` to start your coding API endpoint.");
        }
        Commands::Test { prompt } => {
            ensure_configured(&mut config, &paths)?;
            let mut test_config = config.clone();
            test_config.generation.max_output_tokens = 32;
            let client = VertexClient::new(test_config)?;
            println!("Testing configured model with a small streaming request...\n");
            let history = vec![ChatMessage {
                role: "user".into(),
                text: prompt,
            }];
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let client_task = tokio::spawn(async move {
                client
                    .generate_stream(&history, ThinkingLevel::Off, tx)
                    .await
            });
            while let Some(delta) = rx.recv().await {
                print!("{delta}");
                io::stdout().flush().ok();
            }
            let result = client_task.await.context("test task failed")??;
            println!("\n\nModel request succeeded.");
            if let Some(usage_meta) = result.usage {
                let estimate = usage::estimate_cost(&usage_meta, &config.cost);
                println!("Prompt tokens:   {}", usage_meta.prompt_tokens.unwrap_or(0));
                println!("Output tokens:   {}", usage_meta.output_tokens.unwrap_or(0));
                println!(
                    "Thoughts tokens: {}",
                    usage_meta.thoughts_tokens.unwrap_or(0)
                );
                if let Some(cost) = estimate {
                    println!("Estimated cost:  ${:.8} / ₹{:.6}", cost.usd, cost.inr);
                } else {
                    println!("Estimated cost:  unavailable (pricing not configured)");
                }
                storage.add_usage(
                    config.google.model_id.as_deref().unwrap_or("unknown"),
                    "test",
                    &usage_meta,
                    estimate,
                )?;
            } else {
                println!("The model did not return usageMetadata in the response.");
            }
        }
        Commands::Usage => {
            let totals = storage.usage_totals()?;
            println!("NEON CHAT — local usage ledger\n");
            println!("Requests:             {}", totals.requests);
            println!("Prompt tokens:        {}", totals.prompt_tokens);
            println!("Output tokens:        {}", totals.output_tokens);
            println!("Thoughts tokens:      {}", totals.thoughts_tokens);
            println!("Cached tokens:        {}", totals.cached_content_tokens);
            println!("Estimated spend:      ${:.8}", totals.cost_usd.unwrap_or(0.0));
            println!("Estimated spend INR:  ₹{:.6}", totals.cost_inr.unwrap_or(0.0));
            if config.cost.starting_credit_inr > 0.0 {
                let remaining = config.cost.starting_credit_inr - totals.cost_inr.unwrap_or(0.0);
                println!("Estimated remainder:  ₹{:.6}", remaining.max(0.0));
            }
            println!("\nThis is a local estimate, not the live Google Cloud Billing balance.");
        }
        Commands::Serve { host, port } => {
            ensure_configured(&mut config, &paths)?;
            server::run_server(config, storage, host, port).await?;
        }
        Commands::Chat => {
            ensure_configured(&mut config, &paths)?;
            let client = VertexClient::new(config.clone())?;
            tui::run(client, config, storage).await?;
        }
    }
    Ok(())
}

fn ensure_configured(config: &mut AppConfig, paths: &ConfigPaths) -> Result<()> {
    let mut changed = false;

    if config.google.project_id.trim().is_empty() {
        println!("NEON CHAT first-run setup\n");
        let project_id = prompt_validated("Google Cloud project ID", validate_project_id)?;
        config.google.project_id = project_id;
        changed = true;
    }

    if config
        .google
        .model_id
        .as_deref()
        .unwrap_or("")
        .trim()
        .is_empty()
    {
        println!("Project ID: {}", config.google.project_id);
        println!("Location:   {}", config.google.location);
        println!("Enter the exact Vertex AI publisher model ID (e.g. gemini-2.5-flash).\n");
        let model_id = prompt_validated("Exact Vertex AI model ID", validate_model_id)?;
        config.google.model_id = Some(model_id);
        changed = true;
    }

    if config.server.api_key.trim().is_empty() {
        config.server.api_key = generate_local_api_key();
        changed = true;
    }

    if changed {
        config.save(&paths.config_file)?;
        println!(
            "Saved configuration to {}\n",
            paths.config_file.display()
        );
    }

    Ok(())
}

fn configure_interactively(config: &mut AppConfig) -> Result<()> {
    println!("NEON CHAT configuration\nPress Enter to keep each current value.\n");

    loop {
        let project_id = prompt_default("Google Cloud project ID", &config.google.project_id)?;
        match validate_project_id(&project_id) {
            Ok(()) => {
                config.google.project_id = project_id;
                break;
            }
            Err(err) => println!("{err}"),
        }
    }

    loop {
        let location = prompt_default("Vertex AI location", &config.google.location)?;
        match validate_location(&location) {
            Ok(()) => {
                config.google.location = location;
                break;
            }
            Err(err) => println!("{err}"),
        }
    }

    let current_model = config.google.model_id.clone().unwrap_or_default();
    loop {
        let model_id = prompt_default("Exact Vertex AI publisher model ID", &current_model)?;
        if model_id.trim().is_empty() {
            config.google.model_id = None;
            break;
        }
        match validate_model_id(model_id.trim()) {
            Ok(()) => {
                config.google.model_id = Some(model_id.trim().to_string());
                break;
            }
            Err(err) => println!("{err}"),
        }
    }

    config.server.host = prompt_default("Local API server host", &config.server.host)?;
    config.server.port = prompt_u16("Local API server port", config.server.port)?;
    if config.server.api_key.trim().is_empty() {
        config.server.api_key = generate_local_api_key();
    }
    config.server.api_key = prompt_default("Local API key", &config.server.api_key)?;

    config.cost.starting_credit_inr = prompt_f64(
        "Starting trial credit tracker (INR, 0 to hide)",
        config.cost.starting_credit_inr,
    )?;
    config.cost.input_per_million_usd = prompt_optional_f64(
        "Input price per 1M tokens (USD, blank to disable)",
        config.cost.input_per_million_usd,
    )?;
    config.cost.output_per_million_usd = prompt_optional_f64(
        "Output price per 1M tokens (USD, blank to disable)",
        config.cost.output_per_million_usd,
    )?;
    config.cost.usd_to_inr = prompt_f64("USD-to-INR conversion rate", config.cost.usd_to_inr)?;
    config.cost.pricing_verified = false;
    Ok(())
}

fn prompt_validated(label: &str, validator: fn(&str) -> Result<()>) -> Result<String> {
    loop {
        let value = prompt(label)?;
        match validator(&value) {
            Ok(()) => return Ok(value),
            Err(err) => println!("{err}"),
        }
    }
}

fn prompt(label: &str) -> Result<String> {
    print!("{label}: ");
    io::stdout().flush()?;
    let mut value = String::new();
    io::stdin().read_line(&mut value)?;
    Ok(value.trim().to_string())
}

fn prompt_default(label: &str, default: &str) -> Result<String> {
    print!("{label} [{default}]: ");
    io::stdout().flush()?;
    let mut value = String::new();
    io::stdin().read_line(&mut value)?;
    let value = value.trim();
    Ok(if value.is_empty() {
        default.to_string()
    } else {
        value.to_string()
    })
}

fn prompt_u16(label: &str, default: u16) -> Result<u16> {
    loop {
        let value = prompt_default(label, &default.to_string())?;
        match value.parse::<u16>() {
            Ok(port) if port > 0 => return Ok(port),
            _ => println!("Enter a valid port number (1-65535)."),
        }
    }
}

fn prompt_f64(label: &str, default: f64) -> Result<f64> {
    loop {
        let value = prompt_default(label, &format!("{default}"))?;
        match value.parse::<f64>() {
            Ok(number) if number.is_finite() && number >= 0.0 => return Ok(number),
            _ => println!("Enter a non-negative number."),
        }
    }
}

fn prompt_optional_f64(label: &str, default: Option<f64>) -> Result<Option<f64>> {
    let default_text = default.map(|v| v.to_string()).unwrap_or_default();
    loop {
        let value = prompt_default(label, &default_text)?;
        if value.trim().is_empty() {
            return Ok(None);
        }
        match value.parse::<f64>() {
            Ok(number) if number.is_finite() && number >= 0.0 => return Ok(Some(number)),
            _ => println!("Enter a non-negative number, or leave blank to disable."),
        }
    }
}
