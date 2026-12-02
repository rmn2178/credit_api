use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ConfigPaths {
    pub config_file: PathBuf,
    pub database: PathBuf,
}

impl ConfigPaths {
    pub fn discover() -> Result<Self> {
        let dirs = ProjectDirs::from("com", "neon-chat", "neon-chat")
            .context("Could not determine a user configuration directory")?;
        let config_dir = dirs.config_dir();
        let data_dir = dirs.data_dir();
        fs::create_dir_all(config_dir).context("Could not create config directory")?;
        fs::create_dir_all(data_dir).context("Could not create data directory")?;
        Ok(Self {
            config_file: config_dir.join("config.toml"),
            database: data_dir.join("neon-chat.sqlite3"),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    #[default]
    Off,
    Low,
    Medium,
    High,
}

impl ThinkingLevel {
    pub fn as_api_str(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Low => Some("LOW"),
            Self::Medium => Some("MEDIUM"),
            Self::High => Some("HIGH"),
        }
    }

    pub fn parse_level(input: &str) -> Option<Self> {
        match input.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub google: GoogleConfig,
    pub generation: GenerationConfig,
    pub server: ServerConfig,
    pub cost: CostConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GoogleConfig {
    pub project_id: String,
    pub location: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    pub allowed_models: Vec<String>,
}

impl Default for GoogleConfig {
    fn default() -> Self {
        Self {
            project_id: std::env::var("GOOGLE_CLOUD_PROJECT").unwrap_or_default(),
            location: "global".to_string(),
            model_id: None,
            allowed_models: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationConfig {
    pub max_output_tokens: u32,
    pub temperature: f32,
    pub thinking_level: ThinkingLevel,
    pub system_instruction: String,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_output_tokens: 4096,
            temperature: 0.7,
            thinking_level: ThinkingLevel::Off,
            system_instruction: "You are a helpful coding assistant. Be accurate and concise."
                .to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8787,
            api_key: generate_local_api_key(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CostConfig {
    pub starting_credit_inr: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_per_million_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_per_million_usd: Option<f64>,
    pub usd_to_inr: f64,
    pub pricing_verified: bool,
}

impl Default for CostConfig {
    fn default() -> Self {
        Self {
            starting_credit_inr: 0.0,
            input_per_million_usd: None,
            output_per_million_usd: None,
            usd_to_inr: 85.0,
            pricing_verified: false,
        }
    }
}

pub fn generate_local_api_key() -> String {
    format!("nk-{}", Uuid::new_v4().simple())
}

impl AppConfig {
    pub fn load_or_default(paths: &ConfigPaths) -> Result<Self> {
        if !paths.config_file.exists() {
            let config = Self::default();
            config.save(&paths.config_file)?;
            return Ok(config);
        }
        let content = fs::read_to_string(&paths.config_file)
            .with_context(|| format!("Could not read {}", paths.config_file.display()))?;
        let mut config: Self = toml::from_str(&content)
            .with_context(|| format!("Could not parse {}", paths.config_file.display()))?;
        if config.server.api_key.trim().is_empty() {
            config.server.api_key = generate_local_api_key();
            config.save(&paths.config_file)?;
        }
        Ok(config)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self).context("Could not serialize configuration")?;
        fs::write(path, text).with_context(|| format!("Could not write {}", path.display()))
    }
}
