use anyhow::{bail, Context, Result};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::RwLock;

/// Access tokens from Google Cloud ADC are valid for 60 minutes.
/// Refresh proactively after 50 minutes to avoid mid-stream expirations.
const TOKEN_TTL: Duration = Duration::from_secs(50 * 60);

/// Windows process creation flag (`CREATE_NO_WINDOW`) to prevent flashing a console
/// window when invoking `gcloud` from the Windows GUI app.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone)]
struct CachedToken {
    value: String,
    fetched_at: Instant,
}

/// Thread-safe, in-memory cache for Google Cloud ADC OAuth access tokens.
/// Tokens are never logged or written to disk.
#[derive(Debug, Clone, Default)]
pub struct TokenProvider {
    cache: Arc<RwLock<Option<CachedToken>>>,
}

impl TokenProvider {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a cached token if still fresh, otherwise fetch a new one from gcloud ADC.
    pub async fn get_token(&self) -> Result<String> {
        {
            let guard = self.cache.read().await;
            if let Some(cached) = guard.as_ref() {
                if cached.fetched_at.elapsed() < TOKEN_TTL {
                    return Ok(cached.value.clone());
                }
            }
        }

        let mut guard = self.cache.write().await;
        if let Some(cached) = guard.as_ref() {
            if cached.fetched_at.elapsed() < TOKEN_TTL {
                return Ok(cached.value.clone());
            }
        }

        let fresh = get_access_token().await?;
        *guard = Some(CachedToken {
            value: fresh.clone(),
            fetched_at: Instant::now(),
        });
        Ok(fresh)
    }

    /// Invalidate any cached token and fetch a fresh one from gcloud ADC.
    pub async fn refresh_token(&self) -> Result<String> {
        let mut guard = self.cache.write().await;
        let fresh = get_access_token().await?;
        *guard = Some(CachedToken {
            value: fresh.clone(),
            fetched_at: Instant::now(),
        });
        Ok(fresh)
    }
}

/// Obtain a short-lived OAuth access token from local Google ADC via gcloud.
/// The token is returned only to the caller and must never be logged or persisted.
pub async fn get_access_token() -> Result<String> {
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
        .context("Could not start gcloud. Install Google Cloud CLI and ensure it is on PATH.")?;

    #[cfg(not(windows))]
    let output = Command::new("gcloud")
        .args(["auth", "application-default", "print-access-token"])
        .output()
        .await
        .context("Could not start gcloud. Install Google Cloud CLI and ensure it is on PATH.")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "Google ADC token retrieval failed. Run `gcloud auth application-default login`. Details: {}",
            stderr.trim()
        );
    }

    let token = String::from_utf8(output.stdout)
        .context("gcloud returned a non-UTF-8 token response")?
        .trim()
        .to_string();

    if token.is_empty() {
        bail!(
            "gcloud returned an empty access token. Run `gcloud auth application-default login`."
        );
    }

    Ok(token)
}
