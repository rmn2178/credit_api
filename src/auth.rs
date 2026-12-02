use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde::Deserialize;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::{mpsc, RwLock};
use tokio::task::JoinHandle;

/// Google OAuth access tokens live for 60 minutes.
/// Proactive background refresh runs every 45 minutes so requests never wait on OAuth.
const TOKEN_TTL: Duration = Duration::from_secs(50 * 60);
const PROACTIVE_REFRESH_INTERVAL: Duration = Duration::from_secs(45 * 60);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Deserialize)]
struct AuthorizedUserAdc {
    #[serde(rename = "type")]
    cred_type: String,
    client_id: Option<String>,
    client_secret: Option<String>,
    refresh_token: Option<String>,
    quota_project_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    access_token: String,
}

#[derive(Debug, Clone)]
struct CachedToken {
    value: Arc<String>,
    fetched_at: Instant,
}

/// Zero-blocking OAuth token cache for Google Cloud ADC.
/// Pre-warms on startup and refreshes proactively in the background every 45 minutes
/// so IDE requests read an already-valid `Arc<String>` token in nanoseconds.
#[derive(Debug, Clone)]
pub struct TokenProvider {
    http: Client,
    cache: Arc<RwLock<Option<CachedToken>>>,
}

impl TokenProvider {
    pub fn new(http: Client) -> Self {
        Self {
            http,
            cache: Arc::new(RwLock::new(None)),
        }
    }

    /// Spawn a background task that pre-warms the token immediately and refreshes it every 45 minutes.
    pub fn spawn_background_refresher(
        &self,
        log_tx: Option<mpsc::UnboundedSender<String>>,
    ) -> JoinHandle<()> {
        let provider = self.clone();
        tokio::spawn(async move {
            match provider.refresh_token().await {
                Ok(_) => {
                    if let Some(tx) = &log_tx {
                        let _ = tx.send("OAuth token pre-warmed (0 ms auth overhead ready).".into());
                    }
                }
                Err(err) => {
                    if let Some(tx) = &log_tx {
                        let _ = tx.send(format!("Initial token pre-warm failed: {err:#}"));
                    }
                }
            }

            let mut interval = tokio::time::interval(PROACTIVE_REFRESH_INTERVAL);
            interval.tick().await;
            loop {
                interval.tick().await;
                if let Err(err) = provider.refresh_token().await {
                    if let Some(tx) = &log_tx {
                        let _ = tx.send(format!("Background token refresh failed: {err:#}"));
                    }
                }
            }
        })
    }

    pub async fn get_token(&self) -> Result<Arc<String>> {
        {
            let guard = self.cache.read().await;
            if let Some(cached) = guard.as_ref() {
                if cached.fetched_at.elapsed() < TOKEN_TTL {
                    return Ok(Arc::clone(&cached.value));
                }
            }
        }

        let mut guard = self.cache.write().await;
        if let Some(cached) = guard.as_ref() {
            if cached.fetched_at.elapsed() < TOKEN_TTL {
                return Ok(Arc::clone(&cached.value));
            }
        }

        let fresh = Arc::new(fetch_access_token(&self.http).await?);
        *guard = Some(CachedToken {
            value: Arc::clone(&fresh),
            fetched_at: Instant::now(),
        });
        Ok(fresh)
    }

    pub async fn refresh_token(&self) -> Result<Arc<String>> {
        let fresh = Arc::new(fetch_access_token(&self.http).await?);
        let mut guard = self.cache.write().await;
        *guard = Some(CachedToken {
            value: Arc::clone(&fresh),
            fetched_at: Instant::now(),
        });
        Ok(fresh)
    }
}

/// Locate the standard Google Cloud Application Default Credentials JSON file.
pub fn find_adc_file() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS") {
        let path = PathBuf::from(custom);
        if path.is_file() {
            return Some(path);
        }
    }

    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            let path = PathBuf::from(appdata)
                .join("gcloud")
                .join("application_default_credentials.json");
            if path.is_file() {
                return Some(path);
            }
        }
    }

    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let path = PathBuf::from(home)
                .join(".config")
                .join("gcloud")
                .join("application_default_credentials.json");
            if path.is_file() {
                return Some(path);
            }
        }
    }

    None
}

/// Auto-detect the linked `quota_project_id` from the local ADC file, if present.
pub fn detect_adc_project_id() -> Option<String> {
    let path = find_adc_file()?;
    let content = std::fs::read_to_string(path).ok()?;
    let adc: AuthorizedUserAdc = serde_json::from_str(&content).ok()?;
    adc.quota_project_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Run a `gcloud` command with live streaming stdout/stderr into the in-app terminal.
/// Never opens an external black console window on Windows (`CREATE_NO_WINDOW`).
pub async fn run_gcloud_streaming(
    args: Vec<String>,
    line_tx: mpsc::UnboundedSender<String>,
) -> Result<i32> {
    let mut cmd = {
        #[cfg(windows)]
        {
            let mut c = Command::new("cmd");
            c.arg("/C").arg("gcloud");
            for arg in &args {
                c.arg(arg);
            }
            c.creation_flags(CREATE_NO_WINDOW);
            c
        }
        #[cfg(not(windows))]
        {
            let mut c = Command::new("gcloud");
            for arg in &args {
                c.arg(arg);
            }
            c
        }
    };

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .context("Could not start gcloud. Install Google Cloud CLI and ensure it is on PATH.")?;

    let stdout_task = child.stdout.take().map(|out| {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(out).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx.send(line).is_err() {
                    break;
                }
            }
        })
    });

    let stderr_task = child.stderr.take().map(|err| {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(err).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx.send(line).is_err() {
                    break;
                }
            }
        })
    });

    let status = child
        .wait()
        .await
        .context("Failed waiting for gcloud process")?;

    if let Some(t) = stdout_task {
        let _ = t.await;
    }
    if let Some(t) = stderr_task {
        let _ = t.await;
    }

    Ok(status.code().unwrap_or(-1))
}

/// Fetch an access token using pure-Rust OAuth refresh when an `authorized_user` ADC file
/// is available, falling back to the `gcloud` CLI otherwise.
pub async fn fetch_access_token(http: &Client) -> Result<String> {
    if let Some(adc_path) = find_adc_file() {
        if let Ok(content) = std::fs::read_to_string(&adc_path) {
            if let Ok(adc) = serde_json::from_str::<AuthorizedUserAdc>(&content) {
                if adc.cred_type == "authorized_user" {
                    if let (Some(client_id), Some(client_secret), Some(refresh_token)) =
                        (adc.client_id, adc.client_secret, adc.refresh_token)
                    {
                        return exchange_refresh_token(
                            http,
                            &client_id,
                            &client_secret,
                            &refresh_token,
                        )
                        .await;
                    }
                }
            }
        }
    }

    fetch_access_token_via_gcloud().await
}

async fn exchange_refresh_token(
    http: &Client,
    client_id: &str,
    client_secret: &str,
    refresh_token: &str,
) -> Result<String> {
    let resp = http
        .post("https://oauth2.googleapis.com/token")
        .form(&[
            ("client_id", client_id),
            ("client_secret", client_secret),
            ("refresh_token", refresh_token),
            ("grant_type", "refresh_token"),
        ])
        .send()
        .await
        .context("Could not reach oauth2.googleapis.com to refresh ADC token")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!(
            "Google OAuth token refresh failed (HTTP {status}). Use the Auth & Terminal tab to sign in again. Details: {body}"
        );
    }

    let parsed: TokenResponse = resp
        .json()
        .await
        .context("Invalid JSON returned from Google OAuth token endpoint")?;
    if parsed.access_token.trim().is_empty() {
        bail!("Google OAuth returned an empty access token.");
    }
    Ok(parsed.access_token)
}

async fn fetch_access_token_via_gcloud() -> Result<String> {
    #[cfg(windows)]
    let output = Command::new("cmd")
        .args([
            "/C",
            "gcloud",
            "auth",
            "application-default",
            "print-access-token",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .await
        .context("Could not start gcloud. Install Google Cloud CLI and sign in via Auth & Terminal.")?;

    #[cfg(not(windows))]
    let output = Command::new("gcloud")
        .args(["auth", "application-default", "print-access-token"])
        .output()
        .await
        .context("Could not start gcloud. Install Google Cloud CLI and sign in via Auth & Terminal.")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "Google ADC token retrieval failed. Sign in via the Auth & Terminal tab. Details: {}",
            stderr.trim()
        );
    }

    let token = String::from_utf8(output.stdout)
        .context("gcloud returned a non-UTF-8 token response")?
        .lines()
        .last()
        .unwrap_or("")
        .trim()
        .to_string();

    if token.is_empty() {
        bail!("gcloud returned an empty access token.");
    }
    Ok(token)
}
