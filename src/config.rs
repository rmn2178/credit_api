use crate::auth::detect_adc_project_id;
use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
        let dirs = ProjectDirs::from("com", "neon-gateway", "neon-gateway")
            .context("Could not determine a user configuration directory")?;
        let config_dir = dirs.config_dir();
        let data_dir = dirs.data_dir();
        fs::create_dir_all(config_dir).context("Could not create config directory")?;
        fs::create_dir_all(data_dir).context("Could not create data directory")?;
        Ok(Self {
            config_file: config_dir.join("config.toml"),
            database: data_dir.join("usage.sqlite3"),
        })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub google: GoogleConfig,
    pub server: ServerConfig,
    pub cost: CostConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GoogleConfig {
    pub project_id: String,
    pub location: String,
    pub default_model: String,
    pub fallback_model: String,
    pub extra_models: Vec<String>,
    pub max_retries: u32,
}

impl Default for GoogleConfig {
    fn default() -> Self {
        let detected_project = std::env::var("GOOGLE_CLOUD_PROJECT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(detect_adc_project_id)
            .unwrap_or_default();

        Self {
            project_id: detected_project,
            location: "global".to_string(),
            default_model: "gemini-2.5-flash".to_string(),
            fallback_model: String::new(),
            extra_models: vec!["gemini-2.5-pro".to_string()],
            max_retries: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: String,
    pub auto_start: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8787,
            api_key: generate_api_key(),
            auto_start: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelRate {
    pub input_per_million_usd: f64,
    pub output_per_million_usd: f64,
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_rates: BTreeMap<String, ModelRate>,
}

impl Default for CostConfig {
    fn default() -> Self {
        Self {
            starting_credit_inr: 0.0,
            input_per_million_usd: None,
            output_per_million_usd: None,
            usd_to_inr: 85.0,
            model_rates: BTreeMap::new(),
        }
    }
}

pub fn generate_api_key() -> String {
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

        let mut dirty = false;
        if config.server.api_key.trim().is_empty() {
            config.server.api_key = generate_api_key();
            dirty = true;
        }
        if config.google.project_id.trim().is_empty() {
            if let Some(detected) = detect_adc_project_id() {
                config.google.project_id = detected;
                dirty = true;
            }
        }
        if dirty {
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
