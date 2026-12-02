use crate::usage::{CostEstimate, UsageMetadata};
use anyhow::{anyhow, Context, Result};
use rusqlite::{params, Connection};
use std::path::Path;
use std::sync::{Arc, Mutex};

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
             );",
        )
        .context("Could not initialize local usage database")?;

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
}
