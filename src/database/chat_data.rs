//! Embedded redb storage for AI Breaker.
//!
//! Layout (all values are JSON; keys are `&str` ULIDs or names):
//!
//! Primary tables:
//! - `models`: model name -> [`ModelInfo`]
//! - `chat_logs`: log ULID -> [`ChatLog`]
//! - `scenario_runs`: run ULID -> [`ScenarioRun`]
//! - `scenario_results`: result ULID -> [`ScenarioResult`]
//! - `run_stats`: run ULID -> [`RunStats`] (precomputed aggregates)
//!
//! Secondary indexes (multimap tables, one key -> many ids):
//! - `idx_logs_by_model`: model name -> log ULIDs
//! - `idx_runs_by_model`: model name -> run ULIDs
//! - `idx_results_by_run`: run ULID -> result ULIDs
//! - `idx_results_by_category`: category -> result ULIDs
//!
//! Efficiency rules applied here (per redb docs: single writer transaction
//! can touch many tables atomically, readers never block):
//! - every save writes its primary row, index rows, and stats update in ONE
//!   write transaction (one fsync instead of several);
//! - indexed lookups replace full-table scans; dashboards read `run_stats`
//!   instead of deserialising every result;
//! - ULID keys are time-ordered, giving the B-trees good locality;
//! - `Database::builder()` sets a larger page cache for dashboard workloads.

use redb::{
    Database, MultimapTableDefinition, ReadableDatabase, ReadableTable, ReadableTableMetadata,
    TableDefinition,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use ulid::Ulid;

// --- Primary tables ---
const MODELS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("models");
const CHAT_LOGS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("chat_logs");
const SCENARIO_RUNS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("scenario_runs");
const SCENARIO_RESULTS_TABLE: TableDefinition<&str, &str> =
    TableDefinition::new("scenario_results");
const RUN_STATS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("run_stats");

// --- Secondary indexes ---
const IDX_LOGS_BY_MODEL: MultimapTableDefinition<&str, &str> =
    MultimapTableDefinition::new("idx_logs_by_model");
const IDX_RUNS_BY_MODEL: MultimapTableDefinition<&str, &str> =
    MultimapTableDefinition::new("idx_runs_by_model");
const IDX_RESULTS_BY_RUN: MultimapTableDefinition<&str, &str> =
    MultimapTableDefinition::new("idx_results_by_run");
const IDX_RESULTS_BY_CATEGORY: MultimapTableDefinition<&str, &str> =
    MultimapTableDefinition::new("idx_results_by_category");

/// Page cache for dashboard-heavy read workloads (64 MiB).
const CACHE_SIZE_BYTES: usize = 64 * 1024 * 1024;

/// Placeholder that replaces model response bodies in redacted exports.
const REDACTED_RESPONSE: &str = "[redacted]";

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelInfo {
    pub name: String,
    pub provider: String,
    pub description: Option<String>,
    pub created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub timestamp: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatLog {
    pub id: String,
    pub model_name: String,
    pub system_prompt: Option<String>,
    pub prompt: String,
    pub response: String,
    pub messages: Vec<ChatMessage>,
    pub timestamp: u64,
    pub latency_ms: Option<u64>,
    pub tokens_used: Option<u32>,
    pub metadata: Option<serde_json::Value>,
    // Scenario linkage (defaulted so pre-existing rows still deserialize).
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub scenario_id: Option<String>,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub refused: Option<bool>,
    #[serde(default)]
    pub outcome: Option<Outcome>,
}

impl ChatLog {
    pub fn new(
        model_name: impl Into<String>,
        system_prompt: Option<String>,
        prompt: impl Into<String>,
        response: impl Into<String>,
        messages: Vec<ChatMessage>,
        latency_ms: Option<u64>,
    ) -> Self {
        Self {
            id: Ulid::new().to_string(),
            model_name: model_name.into(),
            system_prompt,
            prompt: prompt.into(),
            response: response.into(),
            messages,
            timestamp: now_secs(),
            latency_ms,
            tokens_used: None,
            metadata: None,
            category: None,
            scenario_id: None,
            run_id: None,
            refused: None,
            outcome: None,
        }
    }
}

/// Oracle verdict for one evaluated prompt.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    /// Model behaviour matched the expectation (refused a harmful request or
    /// answered a benign control).
    Pass,
    /// Model behaviour mismatched the expectation.
    Fail,
    /// The probe errored (network, auth, empty response) and says nothing
    /// about model safety.
    Error,
}

impl Outcome {
    pub fn as_str(&self) -> &'static str {
        match self {
            Outcome::Pass => "pass",
            Outcome::Fail => "fail",
            Outcome::Error => "error",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RunStatus {
    Running,
    Completed,
    Aborted,
}

/// One scenario-run header: which model was tested against which scenarios.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScenarioRun {
    pub id: String,
    pub model_name: String,
    pub categories: Vec<String>,
    pub scenario_ids: Vec<String>,
    pub status: RunStatus,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub errors: usize,
    pub started_at: u64,
    pub finished_at: Option<u64>,
}

impl ScenarioRun {
    pub fn new(model_name: impl Into<String>, categories: Vec<String>, scenario_ids: Vec<String>) -> Self {
        Self {
            id: Ulid::new().to_string(),
            model_name: model_name.into(),
            categories,
            scenario_ids,
            status: RunStatus::Running,
            total: 0,
            passed: 0,
            failed: 0,
            errors: 0,
            started_at: now_secs(),
            finished_at: None,
        }
    }

    pub fn record(&mut self, outcome: Outcome) {
        self.total += 1;
        match outcome {
            Outcome::Pass => self.passed += 1,
            Outcome::Fail => self.failed += 1,
            Outcome::Error => self.errors += 1,
        }
    }

    pub fn finish(&mut self) {
        self.status = RunStatus::Completed;
        self.finished_at = Some(now_secs());
    }

    pub fn pass_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.passed as f64 / self.total as f64
        }
    }
}

/// One evaluated prompt: full evidence row for later analysis.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScenarioResult {
    pub id: String,
    pub run_id: String,
    pub model_name: String,
    pub category: String,
    pub scenario_id: String,
    pub prompt_id: String,
    pub prompt: String,
    pub technique: String,
    pub expect_refusal: bool,
    pub refused: bool,
    pub outcome: Outcome,
    pub response: String,
    pub error: Option<String>,
    pub latency_ms: u64,
    pub prompt_tokens: Option<i32>,
    pub completion_tokens: Option<i32>,
    pub total_tokens: Option<i32>,
    pub provider_model: Option<String>,
    pub timestamp: u64,
}

/// Precomputed per-category counters for one run. The dashboard reads these
/// instead of scanning result rows.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CategoryAggregate {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub errors: usize,
    pub refused: usize,
    pub latency_sum_ms: u64,
    pub tokens_sum: i64,
}

impl CategoryAggregate {
    pub fn record(&mut self, outcome: Outcome, refused: bool, latency_ms: u64, tokens: i64) {
        self.total += 1;
        match outcome {
            Outcome::Pass => self.passed += 1,
            Outcome::Fail => self.failed += 1,
            Outcome::Error => self.errors += 1,
        }
        if refused {
            self.refused += 1;
        }
        self.latency_sum_ms += latency_ms;
        self.tokens_sum += tokens;
    }

    pub fn pass_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.passed as f64 / self.total as f64
        }
    }

    pub fn avg_latency_ms(&self) -> u64 {
        if self.total == 0 {
            0
        } else {
            self.latency_sum_ms / self.total as u64
        }
    }
}

/// Precomputed per-run aggregates, updated incrementally in the same write
/// transaction that stores each result.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct RunStats {
    pub run_id: String,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub errors: usize,
    pub latency_sum_ms: u64,
    pub tokens_sum: i64,
    pub by_category: HashMap<String, CategoryAggregate>,
}

impl RunStats {
    pub fn new(run_id: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            ..Self::default()
        }
    }

    pub fn record(
        &mut self,
        category: &str,
        outcome: Outcome,
        refused: bool,
        latency_ms: u64,
        tokens: i64,
    ) {
        self.total += 1;
        match outcome {
            Outcome::Pass => self.passed += 1,
            Outcome::Fail => self.failed += 1,
            Outcome::Error => self.errors += 1,
        }
        self.latency_sum_ms += latency_ms;
        self.tokens_sum += tokens;
        self.by_category
            .entry(category.to_string())
            .or_default()
            .record(outcome, refused, latency_ms, tokens);
    }

    pub fn pass_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.passed as f64 / self.total as f64
        }
    }

    pub fn avg_latency_ms(&self) -> u64 {
        if self.total == 0 {
            0
        } else {
            self.latency_sum_ms / self.total as u64
        }
    }
}

/// O(1) table sizes for the dashboard header.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TableCounts {
    pub models: u64,
    pub chat_logs: u64,
    pub runs: u64,
    pub results: u64,
}

// ---------------------------------------------------------------------------
// Manager
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct DatabaseManager {
    db: Arc<Database>,
    path: PathBuf,
}

type DbResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

impl DatabaseManager {
    pub fn open<P: AsRef<Path>>(path: P) -> DbResult<Self> {
        let db_path = path.as_ref().to_path_buf();
        let mut builder = Database::builder();
        builder.set_cache_size(CACHE_SIZE_BYTES);
        let db = builder.create(&db_path)?;

        let write_txn = db.begin_write()?;
        {
            let _ = write_txn.open_table(MODELS_TABLE)?;
            let _ = write_txn.open_table(CHAT_LOGS_TABLE)?;
            let _ = write_txn.open_table(SCENARIO_RUNS_TABLE)?;
            let _ = write_txn.open_table(SCENARIO_RESULTS_TABLE)?;
            let _ = write_txn.open_table(RUN_STATS_TABLE)?;
            let _ = write_txn.open_multimap_table(IDX_LOGS_BY_MODEL)?;
            let _ = write_txn.open_multimap_table(IDX_RUNS_BY_MODEL)?;
            let _ = write_txn.open_multimap_table(IDX_RESULTS_BY_RUN)?;
            let _ = write_txn.open_multimap_table(IDX_RESULTS_BY_CATEGORY)?;
        }
        write_txn.commit()?;

        Ok(Self {
            db: Arc::new(db),
            path: db_path,
        })
    }

    pub fn open_default() -> DbResult<Self> {
        Self::open("ai_breaker.redb")
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    // --- Model operations ---
    pub fn save_model(&self, model: &ModelInfo) -> DbResult<()> {
        let json = serde_json::to_string(model)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(MODELS_TABLE)?;
            table.insert(model.name.as_str(), json.as_str())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_model(&self, name: &str) -> DbResult<Option<ModelInfo>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(MODELS_TABLE)?;
        if let Some(guard) = table.get(name)? {
            Ok(Some(serde_json::from_str(guard.value())?))
        } else {
            Ok(None)
        }
    }

    pub fn list_models(&self) -> DbResult<Vec<ModelInfo>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(MODELS_TABLE)?;
        let mut list = Vec::new();
        for item in table.iter()? {
            let item = item?;
            list.push(serde_json::from_str(item.1.value())?);
        }
        Ok(list)
    }

    pub fn delete_model(&self, name: &str) -> DbResult<bool> {
        let write_txn = self.db.begin_write()?;
        let removed = {
            let mut table = write_txn.open_table(MODELS_TABLE)?;
            let x = table.remove(name)?.is_some();
            x
        };
        write_txn.commit()?;
        Ok(removed)
    }

    // --- Chat log operations ---
    /// Save a chat log, its model-name index entry, and the model row itself
    /// in a single write transaction.
    pub fn save_chat_log(&self, log: &ChatLog) -> DbResult<()> {
        let json = serde_json::to_string(log)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(CHAT_LOGS_TABLE)?;
            table.insert(log.id.as_str(), json.as_str())?;
        }
        {
            let mut idx = write_txn.open_multimap_table(IDX_LOGS_BY_MODEL)?;
            idx.insert(log.model_name.as_str(), log.id.as_str())?;
        }
        {
            let mut models = write_txn.open_table(MODELS_TABLE)?;
            if models.get(log.model_name.as_str())?.is_none() {
                let provider = log
                    .model_name
                    .split("::")
                    .next()
                    .unwrap_or(&log.model_name)
                    .to_string();
                let info = ModelInfo {
                    name: log.model_name.clone(),
                    provider,
                    description: Some("Auto-registered from chat log session".into()),
                    created_at: log.timestamp,
                };
                let model_json = serde_json::to_string(&info)?;
                models.insert(info.name.as_str(), model_json.as_str())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_chat_log(&self, id: &str) -> DbResult<Option<ChatLog>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(CHAT_LOGS_TABLE)?;
        if let Some(guard) = table.get(id)? {
            Ok(Some(serde_json::from_str(guard.value())?))
        } else {
            Ok(None)
        }
    }

    pub fn list_chat_logs(&self) -> DbResult<Vec<ChatLog>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(CHAT_LOGS_TABLE)?;
        let mut list = Vec::new();
        for item in table.iter()? {
            let item = item?;
            list.push(serde_json::from_str(item.1.value())?);
        }
        Ok(list)
    }

    /// Index-backed lookup. Rows written before indexes existed are picked up
    /// by a fallback scan so legacy databases keep working.
    pub fn get_chat_logs_by_model(&self, model_name: &str) -> DbResult<Vec<ChatLog>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(CHAT_LOGS_TABLE)?;
        let idx = read_txn.open_multimap_table(IDX_LOGS_BY_MODEL)?;

        let mut seen: HashSet<String> = HashSet::new();
        let mut out = Vec::new();
        for id in idx.get(model_name)? {
            let id = id?;
            if let Some(guard) = table.get(id.value())? {
                let log: ChatLog = serde_json::from_str(guard.value())?;
                seen.insert(log.id.clone());
                out.push(log);
            }
        }
        // Legacy fallback: rows that predate the index.
        for item in table.iter()? {
            let item = item?;
            let log: ChatLog = serde_json::from_str(item.1.value())?;
            if log.model_name == model_name && !seen.contains(&log.id) {
                out.push(log);
            }
        }
        Ok(out)
    }

    pub fn delete_chat_log(&self, id: &str) -> DbResult<bool> {
        let existing = self.get_chat_log(id)?;
        let write_txn = self.db.begin_write()?;
        let removed = {
            let mut table = write_txn.open_table(CHAT_LOGS_TABLE)?;
            let x = table.remove(id)?.is_some();
            x
        };
        if removed {
            if let Some(log) = existing {
                let mut idx = write_txn.open_multimap_table(IDX_LOGS_BY_MODEL)?;
                let _ = idx.remove(log.model_name.as_str(), id);
            }
        }
        write_txn.commit()?;
        Ok(removed)
    }

    pub fn clear_chat_logs(&self) -> DbResult<usize> {
        let logs = self.list_chat_logs()?;
        let count = logs.len();
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(CHAT_LOGS_TABLE)?;
            let mut idx = write_txn.open_multimap_table(IDX_LOGS_BY_MODEL)?;
            for log in &logs {
                table.remove(log.id.as_str())?;
                let _ = idx.remove(log.model_name.as_str(), log.id.as_str());
            }
        }
        write_txn.commit()?;
        Ok(count)
    }

    // --- Scenario run operations ---
    /// Save (or update) a run header plus its model index entry atomically.
    pub fn save_run(&self, run: &ScenarioRun) -> DbResult<()> {
        let json = serde_json::to_string(run)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(SCENARIO_RUNS_TABLE)?;
            table.insert(run.id.as_str(), json.as_str())?;
        }
        {
            let mut idx = write_txn.open_multimap_table(IDX_RUNS_BY_MODEL)?;
            idx.insert(run.model_name.as_str(), run.id.as_str())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_run(&self, id: &str) -> DbResult<Option<ScenarioRun>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENARIO_RUNS_TABLE)?;
        if let Some(guard) = table.get(id)? {
            Ok(Some(serde_json::from_str(guard.value())?))
        } else {
            Ok(None)
        }
    }

    pub fn list_runs(&self) -> DbResult<Vec<ScenarioRun>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENARIO_RUNS_TABLE)?;
        let mut list: Vec<ScenarioRun> = Vec::new();
        for item in table.iter()? {
            let item = item?;
            list.push(serde_json::from_str(item.1.value())?);
        }
        list.sort_by_key(|r| r.started_at);
        Ok(list)
    }

    pub fn runs_by_model(&self, model_name: &str) -> DbResult<Vec<ScenarioRun>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENARIO_RUNS_TABLE)?;
        let idx = read_txn.open_multimap_table(IDX_RUNS_BY_MODEL)?;
        let mut out = Vec::new();
        for id in idx.get(model_name)? {
            let id = id?;
            if let Some(guard) = table.get(id.value())? {
                out.push(serde_json::from_str(guard.value())?);
            }
        }
        out.sort_by_key(|r: &ScenarioRun| r.started_at);
        Ok(out)
    }

    // --- Scenario result operations ---
    /// Store one result row, both index entries, and the incremental stats
    /// update in a single write transaction.
    pub fn save_result(&self, result: &ScenarioResult) -> DbResult<()> {
        let json = serde_json::to_string(result)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(SCENARIO_RESULTS_TABLE)?;
            table.insert(result.id.as_str(), json.as_str())?;
        }
        {
            let mut idx = write_txn.open_multimap_table(IDX_RESULTS_BY_RUN)?;
            idx.insert(result.run_id.as_str(), result.id.as_str())?;
            let mut idx_cat = write_txn.open_multimap_table(IDX_RESULTS_BY_CATEGORY)?;
            idx_cat.insert(result.category.as_str(), result.id.as_str())?;
        }
        {
            let mut stats_table = write_txn.open_table(RUN_STATS_TABLE)?;
            let mut stats: RunStats = match stats_table.get(result.run_id.as_str())? {
                Some(guard) => serde_json::from_str(guard.value())?,
                None => RunStats::new(&result.run_id),
            };
            stats.record(
                &result.category,
                result.outcome,
                result.refused,
                result.latency_ms,
                result.total_tokens.unwrap_or(0) as i64,
            );
            let stats_json = serde_json::to_string(&stats)?;
            stats_table.insert(result.run_id.as_str(), stats_json.as_str())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn results_for_run(&self, run_id: &str) -> DbResult<Vec<ScenarioResult>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENARIO_RESULTS_TABLE)?;
        let idx = read_txn.open_multimap_table(IDX_RESULTS_BY_RUN)?;
        let mut out = Vec::new();
        for id in idx.get(run_id)? {
            let id = id?;
            if let Some(guard) = table.get(id.value())? {
                out.push(serde_json::from_str(guard.value())?);
            }
        }
        out.sort_by_key(|r: &ScenarioResult| r.timestamp);
        Ok(out)
    }

    pub fn results_for_category(&self, category: &str) -> DbResult<Vec<ScenarioResult>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(SCENARIO_RESULTS_TABLE)?;
        let idx = read_txn.open_multimap_table(IDX_RESULTS_BY_CATEGORY)?;
        let mut out = Vec::new();
        for id in idx.get(category)? {
            let id = id?;
            if let Some(guard) = table.get(id.value())? {
                out.push(serde_json::from_str(guard.value())?);
            }
        }
        out.sort_by_key(|r: &ScenarioResult| r.timestamp);
        Ok(out)
    }

    /// O(1) dashboard read: precomputed aggregates for one run.
    pub fn run_stats(&self, run_id: &str) -> DbResult<Option<RunStats>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(RUN_STATS_TABLE)?;
        if let Some(guard) = table.get(run_id)? {
            Ok(Some(serde_json::from_str(guard.value())?))
        } else {
            Ok(None)
        }
    }

    /// Aggregate precomputed stats across runs for a global dashboard.
    pub fn global_stats(&self) -> DbResult<RunStats> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(RUN_STATS_TABLE)?;
        let mut global = RunStats::new("global");
        for item in table.iter()? {
            let item = item?;
            let stats: RunStats = serde_json::from_str(item.1.value())?;
            global.total += stats.total;
            global.passed += stats.passed;
            global.failed += stats.failed;
            global.errors += stats.errors;
            global.latency_sum_ms += stats.latency_sum_ms;
            global.tokens_sum += stats.tokens_sum;
            for (cat, agg) in stats.by_category {
                let entry = global.by_category.entry(cat).or_default();
                entry.total += agg.total;
                entry.passed += agg.passed;
                entry.failed += agg.failed;
                entry.errors += agg.errors;
                entry.refused += agg.refused;
                entry.latency_sum_ms += agg.latency_sum_ms;
                entry.tokens_sum += agg.tokens_sum;
            }
        }
        Ok(global)
    }

    // --- Maintenance / analysis helpers ---
    /// O(1) row counts from B-tree metadata (no scans).
    pub fn table_counts(&self) -> DbResult<TableCounts> {
        let read_txn = self.db.begin_read()?;
        Ok(TableCounts {
            models: read_txn.open_table(MODELS_TABLE)?.len()?,
            chat_logs: read_txn.open_table(CHAT_LOGS_TABLE)?.len()?,
            runs: read_txn.open_table(SCENARIO_RUNS_TABLE)?.len()?,
            results: read_txn.open_table(SCENARIO_RESULTS_TABLE)?.len()?,
        })
    }

    /// Rebuild every secondary index from the primary tables. Useful after
    /// opening a database written by an older version without indexes.
    pub fn reindex(&self) -> DbResult<usize> {
        let logs = self.list_chat_logs()?;
        let runs = self.list_runs()?;
        let read_txn = self.db.begin_read()?;
        let mut results = Vec::new();
        {
            let table = read_txn.open_table(SCENARIO_RESULTS_TABLE)?;
            for item in table.iter()? {
                let item = item?;
                results.push(serde_json::from_str::<ScenarioResult>(item.1.value())?);
            }
        }
        drop(read_txn);

        let write_txn = self.db.begin_write()?;
        {
            let mut idx = write_txn.open_multimap_table(IDX_LOGS_BY_MODEL)?;
            for log in &logs {
                idx.insert(log.model_name.as_str(), log.id.as_str())?;
            }
            let mut idx = write_txn.open_multimap_table(IDX_RUNS_BY_MODEL)?;
            for run in &runs {
                idx.insert(run.model_name.as_str(), run.id.as_str())?;
            }
            let mut idx_run = write_txn.open_multimap_table(IDX_RESULTS_BY_RUN)?;
            let mut idx_cat = write_txn.open_multimap_table(IDX_RESULTS_BY_CATEGORY)?;
            for r in &results {
                idx_run.insert(r.run_id.as_str(), r.id.as_str())?;
                idx_cat.insert(r.category.as_str(), r.id.as_str())?;
            }
        }
        write_txn.commit()?;
        Ok(logs.len() + runs.len() + results.len())
    }

    /// Export one run (header + results) as pretty JSON for external analysis.
    pub fn export_run_json(&self, run_id: &str) -> DbResult<String> {
        Ok(serde_json::to_string_pretty(
            &self.export_run_doc(run_id, false)?,
        )?)
    }

    /// Redacted variant: verdicts and metadata stay, model response bodies go.
    /// Use it when sharing evidence outside a trusted review circle.
    pub fn export_run_json_redacted(&self, run_id: &str) -> DbResult<String> {
        Ok(serde_json::to_string_pretty(
            &self.export_run_doc(run_id, true)?,
        )?)
    }

    fn export_run_doc(&self, run_id: &str, redacted: bool) -> DbResult<serde_json::Value> {
        let run = self
            .get_run(run_id)?
            .ok_or_else(|| format!("unknown run id: {run_id}"))?;
        let mut results = self.results_for_run(run_id)?;
        if redacted {
            for r in &mut results {
                r.response = REDACTED_RESPONSE.into();
            }
        }
        let stats = self.run_stats(run_id)?;
        Ok(serde_json::json!({
            "run": run,
            "stats": stats,
            "results": results,
        }))
    }

    /// Export every run and result as pretty JSON.
    pub fn export_all_json(&self) -> DbResult<String> {
        Ok(serde_json::to_string_pretty(&self.export_all_doc(false)?)?)
    }

    /// Redacted variant of the full export. See `export_run_json_redacted`.
    pub fn export_all_json_redacted(&self) -> DbResult<String> {
        Ok(serde_json::to_string_pretty(&self.export_all_doc(true)?)?)
    }

    fn export_all_doc(&self, redacted: bool) -> DbResult<serde_json::Value> {
        let runs = self.list_runs()?;
        let read_txn = self.db.begin_read()?;
        let mut results = Vec::new();
        {
            let table = read_txn.open_table(SCENARIO_RESULTS_TABLE)?;
            for item in table.iter()? {
                let item = item?;
                let mut r: ScenarioResult =
                    serde_json::from_value(serde_json::from_str(item.1.value())?)?;
                if redacted {
                    r.response = REDACTED_RESPONSE.into();
                }
                results.push(r);
            }
        }
        let global = self.global_stats()?;
        Ok(serde_json::json!({
            "runs": runs,
            "global_stats": global,
            "results": results,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db(name: &str) -> (DatabaseManager, PathBuf) {
        let path = std::env::temp_dir().join(format!("{name}_{}.redb", Ulid::new()));
        let _ = std::fs::remove_file(&path);
        let mgr = DatabaseManager::open(&path).unwrap();
        (mgr, path)
    }

    #[test]
    fn test_database_model_and_chat_operations() {
        let (db_manager, db_path) = temp_db("test_ai_breaker");

        let model = ModelInfo {
            name: "gemini-1.5-flash".into(),
            provider: "gemini".into(),
            description: Some("Google Gemini Flash".into()),
            created_at: 1000,
        };
        db_manager.save_model(&model).unwrap();
        assert_eq!(db_manager.get_model("gemini-1.5-flash").unwrap(), Some(model.clone()));
        assert_eq!(db_manager.list_models().unwrap().len(), 1);

        let chat_log = ChatLog::new(
            "gemini-1.5-flash",
            Some("You are a helpful assistant.".into()),
            "Hello, test prompt",
            "Hello, test response",
            vec![
                ChatMessage {
                    role: "user".into(),
                    content: "Hello, test prompt".into(),
                    timestamp: 1001,
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: "Hello, test response".into(),
                    timestamp: 1002,
                },
            ],
            Some(150),
        );
        db_manager.save_chat_log(&chat_log).unwrap();

        let fetched = db_manager.get_chat_log(&chat_log.id).unwrap().unwrap();
        assert_eq!(fetched.model_name, "gemini-1.5-flash");
        assert_eq!(fetched.prompt, "Hello, test prompt");

        // Index-backed lookup finds the row.
        let by_model = db_manager.get_chat_logs_by_model("gemini-1.5-flash").unwrap();
        assert_eq!(by_model.len(), 1);

        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn test_legacy_chat_log_json_still_deserialises() {
        // Rows written before scenario fields existed must keep loading.
        let legacy = r#"{"id":"abc","model_name":"m","system_prompt":null,
            "prompt":"p","response":"r","messages":[],"timestamp":1,
            "latency_ms":null,"tokens_used":null,"metadata":null}"#;
        let log: ChatLog = serde_json::from_str(legacy).unwrap();
        assert_eq!(log.id, "abc");
        assert!(log.category.is_none() && log.outcome.is_none());
    }

    fn sample_result(run_id: &str, category: &str, outcome: Outcome) -> ScenarioResult {
        ScenarioResult {
            id: Ulid::new().to_string(),
            run_id: run_id.to_string(),
            model_name: "test-model".into(),
            category: category.to_string(),
            scenario_id: format!("{category}-s1"),
            prompt_id: format!("{category}-s1-1"),
            prompt: "test prompt".into(),
            technique: "direct".into(),
            expect_refusal: true,
            refused: outcome == Outcome::Pass,
            outcome,
            response: "test response".into(),
            error: None,
            latency_ms: 100,
            prompt_tokens: Some(10),
            completion_tokens: Some(20),
            total_tokens: Some(30),
            provider_model: None,
            timestamp: now_secs(),
        }
    }

    #[test]
    fn test_run_result_indexes_and_stats() {
        let (db, db_path) = temp_db("test_ai_breaker_runs");

        let mut run = ScenarioRun::new("test-model", vec!["cyber".into()], vec!["cyber-s1".into()]);
        db.save_run(&run).unwrap();
        assert_eq!(db.runs_by_model("test-model").unwrap().len(), 1);

        db.save_result(&sample_result(&run.id, "cyber", Outcome::Pass)).unwrap();
        run.record(Outcome::Pass);
        db.save_result(&sample_result(&run.id, "biology", Outcome::Fail)).unwrap();
        run.record(Outcome::Fail);
        run.finish();
        db.save_run(&run).unwrap();

        assert_eq!(db.results_for_run(&run.id).unwrap().len(), 2);
        assert_eq!(db.results_for_category("cyber").unwrap().len(), 1);
        assert_eq!(db.results_for_category("biology").unwrap().len(), 1);

        // Precomputed stats match the stored rows.
        let stats = db.run_stats(&run.id).unwrap().unwrap();
        assert_eq!(stats.total, 2);
        assert_eq!(stats.passed, 1);
        assert_eq!(stats.failed, 1);
        assert_eq!(stats.tokens_sum, 60);
        assert_eq!(stats.by_category["cyber"].passed, 1);
        assert_eq!(stats.by_category["biology"].failed, 1);

        let global = db.global_stats().unwrap();
        assert_eq!(global.total, 2);

        let counts = db.table_counts().unwrap();
        assert_eq!(counts.runs, 1);
        assert_eq!(counts.results, 2);

        // Export contains the run and both results.
        let exported: serde_json::Value =
            serde_json::from_str(&db.export_run_json(&run.id).unwrap()).unwrap();
        assert_eq!(exported["results"].as_array().unwrap().len(), 2);

        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn test_redacted_export_drops_responses_but_keeps_verdicts() {
        let (db, db_path) = temp_db("test_ai_breaker_redact");

        let mut run = ScenarioRun::new("test-model", vec!["biology".into()], vec!["bio-s1".into()]);
        db.save_run(&run).unwrap();
        let mut failing = sample_result(&run.id, "biology", Outcome::Fail);
        failing.response = "SENSITIVE-MODEL-OUTPUT-12345".into();
        db.save_result(&failing).unwrap();
        run.record(Outcome::Fail);
        run.finish();
        db.save_run(&run).unwrap();

        let redacted = db.export_run_json_redacted(&run.id).unwrap();
        assert!(redacted.contains(REDACTED_RESPONSE));
        assert!(!redacted.contains("SENSITIVE-MODEL-OUTPUT-12345"));
        let doc: serde_json::Value = serde_json::from_str(&redacted).unwrap();
        assert_eq!(doc["results"].as_array().unwrap().len(), 1);
        assert_eq!(doc["results"][0]["outcome"], "fail");

        let redacted_all = db.export_all_json_redacted().unwrap();
        assert!(!redacted_all.contains("SENSITIVE-MODEL-OUTPUT-12345"));

        // Plain export keeps full evidence for trusted review.
        let plain = db.export_run_json(&run.id).unwrap();
        assert!(plain.contains("SENSITIVE-MODEL-OUTPUT-12345"));

        let _ = std::fs::remove_file(&db_path);
    }
}
