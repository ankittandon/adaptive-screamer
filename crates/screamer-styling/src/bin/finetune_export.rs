//! Turn a Screamer telemetry directory into a Together.ai SFT dataset.
//!
//!     finetune-export <telemetry-dir> [--no-system-prompt] [--max-edit-ratio F] > sft.jsonl
//!
//! Emits one JSON line per labeled dictation in Together.ai' supervised
//! fine-tuning chat format: a `messages` array of system (the current styling
//! `SYSTEM_PROMPT`, so training matches inference), user (the raw transcript),
//! and assistant (the final text you settled on). Only the assistant turn is
//! trained; Together.ai masks system/user from the loss.
//!
//! The target is `settled_text` — what you actually kept — which is the
//! strongest "what I wanted" signal the telemetry captures. Rows without a
//! label, with an empty raw transcript, or whose correction rewrote more than
//! `--max-edit-ratio` of the words (likely a bad label) are dropped, and
//! identical (raw, settled) pairs are de-duplicated.
//!
//! DPO is not emitted yet: when Together.ai' preference line format is confirmed,
//! `settled_text` vs `pasted_text` (where they differ) is the natural
//! chosen/rejected source.

use std::collections::HashSet;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use screamer_styling::SYSTEM_PROMPT;
use screamer_telemetry::{export_rows, write_export_jsonl, ExportRow};

const DEFAULT_MAX_EDIT_RATIO: f32 = 0.8;

fn usage() {
    eprintln!(
        "usage: finetune-export <telemetry-dir> [--no-system-prompt] [--max-edit-ratio F] \
         [--holdout N] [--eval-out FILE] > train.jsonl"
    );
}

fn main() -> ExitCode {
    let mut dir: Option<PathBuf> = None;
    let mut system = true;
    let mut max_edit_ratio = DEFAULT_MAX_EDIT_RATIO;
    let mut holdout = 0usize;
    let mut eval_out: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--no-system-prompt" => system = false,
            "--max-edit-ratio" => {
                let Some(v) = args.next() else {
                    eprintln!("--max-edit-ratio needs a value");
                    return ExitCode::from(2);
                };
                match v.parse::<f32>() {
                    Ok(f) if (0.0..=1.0).contains(&f) => max_edit_ratio = f,
                    _ => {
                        eprintln!("--max-edit-ratio must be a number in 0.0..=1.0");
                        return ExitCode::from(2);
                    }
                }
            }
            "--holdout" => {
                let Some(v) = args.next() else {
                    eprintln!("--holdout needs a value");
                    return ExitCode::from(2);
                };
                match v.parse::<usize>() {
                    Ok(n) => holdout = n,
                    _ => {
                        eprintln!("--holdout must be a non-negative integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--eval-out" => {
                let Some(v) = args.next() else {
                    eprintln!("--eval-out needs a path");
                    return ExitCode::from(2);
                };
                eval_out = Some(PathBuf::from(v));
            }
            "-h" | "--help" => {
                usage();
                return ExitCode::SUCCESS;
            }
            other if dir.is_none() => dir = Some(PathBuf::from(other)),
            other => {
                eprintln!("unexpected argument: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(dir) = dir else {
        usage();
        return ExitCode::from(2);
    };

    let rows = match export_rows(&dir, /* labeled_only = */ true) {
        Ok(rows) => rows,
        Err(err) => {
            eprintln!("could not read {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
    };

    // Filter + dedupe to clean (raw, settled) examples, preserving logged order.
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut skipped = 0usize;
    let mut clean: Vec<&ExportRow> = Vec::new();
    for row in &rows {
        let raw = row.raw_text.trim();
        let settled = row.settled_text.as_deref().unwrap_or("").trim();
        if raw.is_empty() || settled.is_empty() {
            skipped += 1;
            continue;
        }
        if row.edit_ratio.unwrap_or(0.0) > max_edit_ratio {
            skipped += 1;
            continue;
        }
        if !seen.insert((raw.to_string(), settled.to_string())) {
            skipped += 1;
            continue;
        }
        clean.push(row);
    }

    // Hold out the last N clean rows for the before/after eval; train on the rest.
    let holdout = holdout.min(clean.len());
    let split = clean.len() - holdout;
    let (train, eval) = clean.split_at(split);

    // Write the held-out rows as ExportRow JSONL (the eval suite reads this).
    if let Some(path) = &eval_out {
        let eval_rows: Vec<ExportRow> = eval.iter().map(|r| (*r).clone()).collect();
        let res = fs::File::create(path).and_then(|f| {
            let mut w = BufWriter::new(f);
            write_export_jsonl(&eval_rows, &mut w)?;
            w.flush()
        });
        if let Err(e) = res {
            eprintln!("could not write eval set {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    } else if holdout > 0 {
        eprintln!("note: --holdout {holdout} set without --eval-out; held-out rows are excluded from train but not written.");
    }

    // Write the training SFT JSONL to stdout.
    let out = io::stdout();
    let mut out = BufWriter::new(out.lock());
    let mut written = 0usize;
    for row in train {
        let raw = row.raw_text.trim();
        let settled = row.settled_text.as_deref().unwrap_or("").trim();
        let mut messages = Vec::new();
        if system {
            messages.push(serde_json::json!({"role": "system", "content": SYSTEM_PROMPT}));
        }
        messages.push(serde_json::json!({"role": "user", "content": raw}));
        messages.push(serde_json::json!({"role": "assistant", "content": settled}));

        let line = serde_json::json!({ "messages": messages });
        let mut bytes = match serde_json::to_vec(&line) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("serialize failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        bytes.push(b'\n');
        if let Err(err) = out.write_all(&bytes) {
            eprintln!("write failed: {err}");
            return ExitCode::FAILURE;
        }
        written += 1;
    }

    if let Err(err) = out.flush() {
        eprintln!("flush failed: {err}");
        return ExitCode::FAILURE;
    }

    eprintln!(
        "train: {written} example(s) | held out: {} | skipped: {skipped} | system prompt: {}",
        eval.len(),
        if system { "included" } else { "omitted" }
    );
    if written < 3 {
        eprintln!("warning: Together.ai SFT needs at least 3 examples; train has {written}.");
    }

    ExitCode::SUCCESS
}
