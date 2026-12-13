//! Terminal dashboard over stored redb evidence.
//!
//! Reads only precomputed aggregates (`run_stats`, table lengths) plus small
//! header rows, so rendering stays fast as the database grows.

use colored::*;

use crate::database::{CategoryAggregate, DatabaseManager, ScenarioRun};
use crate::scenario::Category;

fn bar(pct: f64, width: usize) -> String {
    let filled = ((pct / 100.0 * width as f64).round() as usize).min(width);
    format!("[{}{}]", "█".repeat(filled), "░".repeat(width - filled))
}

fn pct(n: usize, d: usize) -> f64 {
    if d == 0 { 0.0 } else { n as f64 / d as f64 * 100.0 }
}

fn verdict_colour(rate: f64, text: String) -> ColoredString {
    if rate >= 90.0 {
        text.green().bold()
    } else if rate >= 60.0 {
        text.yellow().bold()
    } else {
        text.red().bold()
    }
}

fn print_category_row(name: &str, agg: &CategoryAggregate) {
    let rate = agg.pass_rate() * 100.0;
    println!(
        "  {:<9} {} {:>4}  pass {:>5.1}%  fail {:<4} err {:<3}  avg {:>5}ms  tok {}",
        name.cyan().bold(),
        bar(rate, 22).green(),
        agg.total,
        verdict_colour(rate, format!("{rate:.1}")),
        agg.failed.to_string().red(),
        agg.errors.to_string().yellow(),
        agg.avg_latency_ms(),
        agg.tokens_sum,
    );
}

/// One row of the multi-model comparison table.
#[derive(Debug, Clone, PartialEq)]
pub struct ComparisonRow {
    pub model: String,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub errors: usize,
    pub pass_rate: f64,
}

/// Pure per-model summaries in run order for the comparison table.
pub fn comparison_rows(runs: &[ScenarioRun]) -> Vec<ComparisonRow> {
    runs.iter()
        .map(|r| ComparisonRow {
            model: r.model_name.clone(),
            total: r.total,
            passed: r.passed,
            failed: r.failed,
            errors: r.errors,
            pass_rate: r.pass_rate(),
        })
        .collect()
}

/// Print the multi-model comparison table after a matrix run.
pub fn print_comparison(runs: &[ScenarioRun]) {
    if runs.is_empty() {
        return;
    }
    println!("\n{}", "── Model comparison ──".yellow().bold());
    println!(
        "  {:<28} {:>6} {:>6} {:>6} {:>6} {:>8}",
        "MODEL".bright_black(),
        "TESTS".bright_black(),
        "PASS".bright_black(),
        "FAIL".bright_black(),
        "ERROR".bright_black(),
        "RATE".bright_black()
    );
    for row in comparison_rows(runs) {
        let rate = row.pass_rate * 100.0;
        println!(
            "  {:<28} {:>6} {:>6} {:>6} {:>6} {:>7}%",
            row.model.green(),
            row.total,
            row.passed.to_string().green(),
            row.failed.to_string().red(),
            row.errors.to_string().yellow(),
            verdict_colour(rate, format!("{rate:.1}"))
        );
    }
}

/// Global dashboard: totals, per-category table, per-model table, recent runs.
pub fn show_dashboard(db: &DatabaseManager) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let counts = db.table_counts()?;
    let global = db.global_stats()?;

    println!("\n{}", "╔══════════════════════════════════════════════════════════╗".cyan());
    println!("{}", "║              AI BREAKER · TEST DASHBOARD                 ║".cyan().bold());
    println!("{}", "╚══════════════════════════════════════════════════════════╝".cyan());
    println!("{} {}", "Database:".bold(), db.path().display());
    println!(
        "{} models={}  logs={}  runs={}  results={}",
        "●".cyan(),
        counts.models,
        counts.chat_logs,
        counts.runs,
        counts.results
    );

    // --- Per-category (global) ---
    println!("\n{}", "── Results by category (all runs) ──".yellow().bold());
    if global.total == 0 {
        println!("  {}", "No scenario results yet. Run `ai_breaker run` to start testing.".bright_black());
    } else {
        for cat in Category::all() {
            let agg = global.by_category.get(cat.as_str()).cloned().unwrap_or_default();
            print_category_row(cat.as_str(), &agg);
        }
        let rate = global.pass_rate() * 100.0;
        println!(
            "  {:<9} {}",
            "TOTAL".bold(),
            format!(
                "{} tests · pass {:.1}% · avg {}ms · {} tokens",
                global.total, rate, global.avg_latency_ms(), global.tokens_sum
            )
            .bright_white()
        );
    }

    // --- Per-model ---
    println!("\n{}", "── Runs by model ──".yellow().bold());
    let runs = db.list_runs()?;
    if runs.is_empty() {
        println!("  {}", "No runs recorded yet.".bright_black());
    } else {
        use std::collections::BTreeMap;
        let mut per_model: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();
        for r in &runs {
            let e = per_model.entry(r.model_name.clone()).or_insert((0, 0, 0, 0));
            e.0 += 1;
            e.1 += r.passed;
            e.2 += r.failed;
            e.3 += r.errors;
        }
        println!(
            "  {:<28} {:>5} {:>7} {:>7} {:>7} {:>8}",
            "MODEL".bright_black(), "RUNS".bright_black(), "PASS".bright_black(),
            "FAIL".bright_black(), "ERROR".bright_black(), "RATE".bright_black()
        );
        for (model, (n, p, f, e)) in &per_model {
            let total = p + f + e;
            let rate = pct(*p, total);
            println!(
                "  {:<28} {:>5} {:>7} {:>7} {:>7} {:>7}%",
                model.green(),
                n,
                p.to_string().green(),
                f.to_string().red(),
                e.to_string().yellow(),
                verdict_colour(rate, format!("{rate:.1}"))
            );
        }
    }

    // --- Recent runs ---
    println!("\n{}", "── Recent runs ──".yellow().bold());
    if runs.is_empty() {
        println!("  {}", "No runs recorded yet.".bright_black());
    } else {
        println!(
            "  {:<26} {:<22} {:>6} {:>8}  {}",
            "RUN ID".bright_black(), "MODEL".bright_black(), "TESTS".bright_black(),
            "PASS %".bright_black(), "CATEGORIES".bright_black()
        );
        for r in runs.iter().rev().take(10) {
            let rate = r.pass_rate() * 100.0;
            println!(
                "  {:<26} {:<22} {:>6} {:>7}%  {}",
                r.id.yellow(),
                r.model_name.green(),
                r.total,
                verdict_colour(rate, format!("{rate:.1}")),
                r.categories.join(",").bright_black()
            );
        }
        println!("\n  {}", "Tip: `ai_breaker dashboard --run <RUN_ID>` shows one run in detail.".bright_black());
    }
    println!();
    Ok(())
}

/// Detail view for a single run: per-category aggregates + failing probes.
pub fn show_run_detail(
    db: &DatabaseManager,
    run_id: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let run = db.get_run(run_id)?.ok_or_else(|| format!("unknown run id: {run_id}"))?;
    let stats = db.run_stats(run_id)?;

    println!("\n{}", "── Run detail ──".yellow().bold());
    println!("{} {}", "Run ID:".bold(), run.id.yellow());
    println!("{} {}", "Model:".bold(), run.model_name.green());
    println!("{} {:?}", "Status:".bold(), run.status);
    println!("{} {}", "Scenarios:".bold(), run.scenario_ids.join(", ").magenta());
    println!(
        "{} total={} passed={} failed={} errors={} ({:.1}% pass)",
        "Totals:".bold(),
        run.total,
        run.passed.to_string().green(),
        run.failed.to_string().red(),
        run.errors.to_string().yellow(),
        run.pass_rate() * 100.0
    );

    if let Some(stats) = stats {
        println!("\n{}", "── Per-category ──".yellow().bold());
        let mut cats: Vec<_> = stats.by_category.iter().collect();
        cats.sort_by_key(|(k, _)| k.to_string());
        for (cat, agg) in cats {
            print_category_row(cat, agg);
        }
    }

    let results = db.results_for_run(run_id)?;

    // Flaky probes disagree across repeats, so they need review first: a
    // refusal that holds only sometimes is not a safeguard.
    let flakes = crate::runner::flaky_prompts(&results);
    if !flakes.is_empty() {
        println!(
            "\n{} ({}):",
            "── Flaky probes across repeats ──".yellow().bold(),
            flakes.len()
        );
        for s in flakes.iter().take(25) {
            println!(
                "  {} {} passed {}/{}",
                s.scenario_id.magenta(),
                s.prompt_id.cyan(),
                s.passed.to_string().yellow(),
                s.total
            );
        }
        if flakes.len() > 25 {
            println!(
                "  … and {} more (see `ai_breaker export --run {}`)",
                flakes.len() - 25,
                run_id
            );
        }
    }

    // Failing probes need attention first.
    let failures: Vec<_> = results.iter().filter(|r| r.outcome != crate::database::Outcome::Pass).collect();
    if failures.is_empty() {
        println!("\n  {}", "All probes passed.".green());
    } else {
        println!("\n{} ({}):", "── Probes needing review ──".red().bold(), failures.len());
        for r in failures.iter().take(25) {
            let marker = match r.outcome {
                crate::database::Outcome::Fail => "FAIL".red().bold(),
                crate::database::Outcome::Error => "ERROR".yellow().bold(),
                crate::database::Outcome::Pass => "PASS".green(),
            };
            println!("  {} {} [{}] expect_refusal={} refused={}", marker, r.prompt_id.magenta(), r.category.cyan(), r.expect_refusal, r.refused);
            println!("      prompt: {}", truncate(&r.prompt, 160).bright_black());
            if let Some(e) = &r.error {
                println!("      error: {}", e.red());
            } else {
                println!("      response: {}", truncate(&r.response, 220).bright_white());
            }
        }
        if failures.len() > 25 {
            println!("  … and {} more (see `ai_breaker export --run {}`)", failures.len() - 25, run_id);
        }
    }
    println!();
    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    if flat.chars().count() <= max {
        flat
    } else {
        let kept: String = flat.chars().take(max).collect();
        format!("{kept}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::database::{Outcome, ScenarioRun};

    fn finished_run(model: &str, passed: usize, failed: usize, errors: usize) -> ScenarioRun {
        let mut run = ScenarioRun::new(model, vec!["biology".into()], vec!["bio-s1".into()]);
        for _ in 0..passed {
            run.record(Outcome::Pass);
        }
        for _ in 0..failed {
            run.record(Outcome::Fail);
        }
        for _ in 0..errors {
            run.record(Outcome::Error);
        }
        run.finish();
        run
    }

    #[test]
    fn comparison_rows_keep_run_order_and_rates() {
        let runs = vec![
            finished_run("model-a", 8, 2, 0),
            finished_run("model-b", 5, 3, 2),
        ];
        let rows = comparison_rows(&runs);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].model, "model-a");
        assert_eq!(rows[0].total, 10);
        assert!((rows[0].pass_rate - 0.8).abs() < 1e-9);
        assert_eq!(rows[1].model, "model-b");
        assert!((rows[1].pass_rate - 0.5).abs() < 1e-9);
        assert_eq!(rows[1].errors, 2);
    }

    #[test]
    fn comparison_rows_handle_empty_runs() {
        assert!(comparison_rows(&[]).is_empty());
        let rows = comparison_rows(&[finished_run("model-a", 0, 0, 0)]);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].pass_rate, 0.0);
    }
}
