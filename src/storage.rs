use crate::usage::{CostEstimate, UsageMetadata};
use anyhow::{anyhow, Context, Result};
use rusqlite::{params, Connection};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Default, Clone)]
pub struct UsageTotals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cached_content_tokens: u64,
    pub cost_usd: Option<f64>,
    pub cost_inr: Option<f64>,
}

#[derive(Clone)]
pub struct Storage {
    conn: Arc<Mutex<Connection>>,
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

impl Storage {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("Could not open database {}", path.display()))?;
        Self::init(conn)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("Could not open in-memory database")?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS usage_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                prompt_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                cached_content_tokens INTEGER,
                reasoning_tokens INTEGER,
                cost_usd REAL,
                cost_inr REAL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
             );
             CREATE TABLE IF NOT EXISTS thought_signatures (
                tool_call_id TEXT PRIMARY KEY,
                signature TEXT NOT NULL,
                created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_thought_signatures_created
                ON thought_signatures(created_at);",
        )
        .context("Could not initialize local database")?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn add_usage(
        &self,
        model_id: &str,
        usage: &UsageMetadata,
        cost: Option<CostEstimate>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        conn.execute(
            "INSERT INTO usage_records(
                model_id, prompt_tokens, output_tokens, total_tokens,
                cached_content_tokens, reasoning_tokens, cost_usd, cost_inr
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                model_id,
                usage.prompt_tokens.map(|v| v as i64),
                usage.output_tokens.map(|v| v as i64),
                usage.total_tokens.map(|v| v as i64),
                usage.cached_content_tokens.map(|v| v as i64),
                usage.reasoning_tokens.map(|v| v as i64),
                cost.map(|v| v.usd),
                cost.map(|v| v.inr),
            ],
        )?;
        Ok(())
    }

    pub fn usage_totals(&self) -> Result<UsageTotals> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT COUNT(*),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(output_tokens), 0),
                    COALESCE(SUM(reasoning_tokens), 0),
                    COALESCE(SUM(cached_content_tokens), 0),
                    SUM(cost_usd),
                    SUM(cost_inr)
             FROM usage_records",
        )?;
        let totals = stmt.query_row([], |row| {
            Ok(UsageTotals {
                requests: row.get::<_, i64>(0)? as u64,
                prompt_tokens: row.get::<_, i64>(1)? as u64,
                output_tokens: row.get::<_, i64>(2)? as u64,
                reasoning_tokens: row.get::<_, i64>(3)? as u64,
                cached_content_tokens: row.get::<_, i64>(4)? as u64,
                cost_usd: row.get(5)?,
                cost_inr: row.get(6)?,
            })
        })?;
        Ok(totals)
    }

    pub fn reset_usage(&self) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        conn.execute("DELETE FROM usage_records", [])?;
        Ok(())
    }

    pub fn upsert_thought_signature(&self, tool_call_id: &str, signature: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        conn.execute(
            "INSERT INTO thought_signatures(tool_call_id, signature, created_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(tool_call_id) DO UPDATE SET
                signature = excluded.signature,
                created_at = excluded.created_at",
            params![tool_call_id, signature, now_unix_secs()],
        )?;
        Ok(())
    }

    pub fn load_recent_thought_signatures(
        &self,
        max_age_secs: i64,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        let cutoff = now_unix_secs().saturating_sub(max_age_secs);
        let _ = conn.execute(
            "DELETE FROM thought_signatures WHERE created_at < ?1",
            params![cutoff],
        );
        let mut stmt = conn.prepare(
            "SELECT tool_call_id, signature FROM thought_signatures
             WHERE created_at >= ?1
             ORDER BY created_at DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![cutoff, limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}
