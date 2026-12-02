use crate::usage::{CostEstimate, UsageMetadata};
use anyhow::{anyhow, Context, Result};
use rusqlite::{params, Connection};
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Default, Clone)]
pub struct UsageTotals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub thoughts_tokens: u64,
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
             PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
             );
             CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL DEFAULT 1,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
             );
             CREATE TABLE IF NOT EXISTS usage_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'tui',
                prompt_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                cached_content_tokens INTEGER,
                thoughts_tokens INTEGER,
                cost_usd REAL,
                cost_inr REAL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
             );",
        )
        .context("Could not initialize local database")?;

        ensure_column(&conn, "messages", "session_id", "INTEGER NOT NULL DEFAULT 1")?;
        ensure_column(&conn, "usage_records", "source", "TEXT NOT NULL DEFAULT 'tui'")?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn latest_or_create_session(&self) -> Result<i64> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        let existing: Option<i64> = conn
            .query_row("SELECT MAX(id) FROM sessions", [], |row| row.get(0))
            .context("Could not query latest session")?;
        if let Some(id) = existing {
            return Ok(id);
        }
        conn.execute("INSERT INTO sessions(title) VALUES (?1)", params!["default"])?;
        Ok(conn.last_insert_rowid())
    }

    pub fn create_session(&self, title: &str) -> Result<i64> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        conn.execute("INSERT INTO sessions(title) VALUES (?1)", params![title])?;
        Ok(conn.last_insert_rowid())
    }

    pub fn add_message(&self, session_id: i64, role: &str, content: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        conn.execute(
            "INSERT INTO messages(session_id, role, content) VALUES (?1, ?2, ?3)",
            params![session_id, role, content],
        )?;
        Ok(())
    }

    pub fn recent_messages(&self, session_id: i64, limit: usize) -> Result<Vec<StoredMessage>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        let mut statement = conn.prepare(
            "SELECT role, content FROM (
                SELECT id, role, content FROM messages
                WHERE session_id = ?1
                ORDER BY id DESC LIMIT ?2
             ) ORDER BY id ASC",
        )?;
        let rows = statement.query_map(params![session_id, limit as i64], |row| {
            Ok(StoredMessage {
                role: row.get(0)?,
                content: row.get(1)?,
            })
        })?;
        let mut messages = Vec::new();
        for row in rows {
            messages.push(row?);
        }
        Ok(messages)
    }

    pub fn add_usage(
        &self,
        model_id: &str,
        source: &str,
        usage: &UsageMetadata,
        cost: Option<CostEstimate>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("database lock poisoned"))?;
        conn.execute(
            "INSERT INTO usage_records(
                model_id, source, prompt_tokens, output_tokens, total_tokens,
                cached_content_tokens, thoughts_tokens, cost_usd, cost_inr
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                model_id,
                source,
                usage.prompt_tokens.map(|v| v as i64),
                usage.output_tokens.map(|v| v as i64),
                usage.total_tokens.map(|v| v as i64),
                usage.cached_content_tokens.map(|v| v as i64),
                usage.thoughts_tokens.map(|v| v as i64),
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
                    COALESCE(SUM(thoughts_tokens), 0),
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
                thoughts_tokens: row.get::<_, i64>(3)? as u64,
                cached_content_tokens: row.get::<_, i64>(4)? as u64,
                cost_usd: row.get(5)?,
                cost_inr: row.get(6)?,
            })
        })?;
        Ok(totals)
    }
}

fn ensure_column(conn: &Connection, table: &str, column: &str, definition: &str) -> Result<()> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let existing = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if !existing.iter().any(|name| name == column) {
        conn.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {definition}"),
            [],
        )?;
    }
    Ok(())
}
