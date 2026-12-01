//! Project-level completion gate.
//!
//! A project can declare a goal and a verify command in `.harness/goal.json`
//! (written by the `jcode-harness goal` command, protected from the agent by
//! the lock guard). While that goal is `active`, the server calls
//! [`evaluate`] whenever a turn is about to end for good. The verify command's
//! exit code, not the model's own report, decides whether the work is done:
//!
//! * exit 0: the goal is marked `done` and the turn ends.
//! * anything else: [`GateOutcome::Failed`] carries a message for the model and
//!   the session keeps working.
//! * the same failure [`MAX_SAME_FAILURES`] times in a row, or
//!   [`MAX_TOTAL_FAILURES`] failures since the user last spoke:
//!   [`GateOutcome::Stalled`], so a stuck session stops and asks for help
//!   instead of looping forever.
//!
//! This crate depends on no other Jcode crate. Everything is plain files under
//! the project's `.harness/` directory so the user can read what happened.

use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// First words of the message sent back to the model when verification fails.
pub const VERIFY_FAILED_PREFIX: &str = "VERIFY FAILED";
/// Identical failures in a row before the gate stops pushing.
pub const MAX_SAME_FAILURES: u32 = 5;
/// Failures of any kind, since the user's last message, before the gate stops.
pub const MAX_TOTAL_FAILURES: u32 = 30;

const HARNESS_DIR: &str = ".harness";
const GOAL_FILE: &str = "goal.json";
const LOG_FILE: &str = "verify-log.jsonl";
const STATE_FILE: &str = "gate-state.json";
const OUTPUT_FILE: &str = "verify-output.log";
const DEFAULT_TIMEOUT_SECS: u64 = 900;
const TAIL_LINES: usize = 60;
const TAIL_BYTES: usize = 4000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateOutcome {
    /// No active goal applies to this session. Behave exactly as without the gate.
    NotApplicable,
    /// The verify command passed. The goal is now `done`.
    Passed { notice: String },
    /// The verify command failed. Send `message` to the model and keep working.
    Failed { message: String, notice: String },
    /// Verification keeps failing without progress. Stop and tell the user.
    Stalled { notice: String },
}

/// An active goal found for a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Goal {
    /// Project root: the directory that contains `.harness/`.
    pub root: PathBuf,
    pub text: String,
    pub verify: String,
    pub timeout_secs: u64,
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

fn goal_at(root: &Path) -> Option<(Value, Goal)> {
    let value = read_json(&root.join(HARNESS_DIR).join(GOAL_FILE))?;
    if value.get("status")?.as_str()? != "active" {
        return None;
    }
    let verify = value.get("verify")?.as_str()?.trim().to_string();
    if verify.is_empty() {
        return None;
    }
    let goal = Goal {
        root: root.to_path_buf(),
        text: value
            .get("goal")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string(),
        verify,
        timeout_secs: value
            .get("verify_timeout_seconds")
            .and_then(Value::as_u64)
            .filter(|secs| *secs > 0)
            .unwrap_or(DEFAULT_TIMEOUT_SECS),
    };
    Some((value, goal))
}

fn registry_file() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("JCODE_HARNESS_STATE_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir).join("roots"));
    }
    let base = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/state"))
        })?;
    Some(base.join("jcode-harness").join("roots"))
}

/// The active goal that applies to a session, if any.
///
/// 1. Walk up from the session's working directory looking for
///    `.harness/goal.json`. The nearest one decides, active or not.
/// 2. Otherwise, a goal this very session set in another project (the agent ran
///    `jcode-harness goal set` after `cd`) is found through the per-machine list
///    of harness projects that `jcode-harness` maintains.
pub fn active_goal(cwd: &Path, session: &str) -> Option<Goal> {
    find_goal(cwd, session, registry_file().as_deref()).map(|(_, goal)| goal)
}

fn find_goal(cwd: &Path, session: &str, registry: Option<&Path>) -> Option<(Value, Goal)> {
    for dir in cwd.ancestors() {
        if dir.join(HARNESS_DIR).join(GOAL_FILE).is_file() {
            return goal_at(dir);
        }
    }
    if session.is_empty() {
        return None;
    }
    let owner = format!("agent session={session}");
    fs::read_to_string(registry?)
        .ok()?
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .filter_map(|line| goal_at(Path::new(line)))
        .find(|(value, _)| value.get("set_by").and_then(Value::as_str) == Some(owner.as_str()))
}

/// Run the gate for a session whose turn is about to end. Blocks until the
/// verify command finishes or times out, so call it off the async runtime.
pub fn evaluate(cwd: &Path, session: &str) -> GateOutcome {
    evaluate_with_cancel(cwd, session, &AtomicBool::new(false))
}

/// [`evaluate`], abandoning the verify command (and changing nothing) as soon
/// as `cancel` becomes true.
pub fn evaluate_with_cancel(cwd: &Path, session: &str, cancel: &AtomicBool) -> GateOutcome {
    evaluate_in(cwd, session, cancel, registry_file().as_deref())
}

fn evaluate_in(
    cwd: &Path,
    session: &str,
    cancel: &AtomicBool,
    registry: Option<&Path>,
) -> GateOutcome {
    let Some((_, found)) = find_goal(cwd, session, registry) else {
        return GateOutcome::NotApplicable;
    };
    // One verify run per project at a time: two sessions must not interleave
    // their output file, failure counts or the final status change.
    let lock = project_lock(&found.root);
    let _guard = lock.lock().unwrap_or_else(|p| p.into_inner());
    // Reread under the lock: another session may just have finished the goal,
    // or the user may have paused it while we waited.
    let Some((mut goal_value, goal)) = goal_at(&found.root) else {
        return GateOutcome::NotApplicable;
    };
    let harness = goal.root.join(HARNESS_DIR);
    let Some(run) = run_verify(&goal, &harness.join(OUTPUT_FILE), cancel) else {
        return GateOutcome::NotApplicable;
    };
    let state_path = harness.join(STATE_FILE);
    let now = format_utc(now_secs());

    if run.exit_code == Some(0) && !run.timed_out {
        goal_value["status"] = json!("done");
        goal_value["done_at"] = json!(now);
        let saved = write_atomic(
            &harness.join(GOAL_FILE),
            &format!(
                "{}\n",
                serde_json::to_string_pretty(&goal_value).unwrap_or_default()
            ),
        );
        let _ = fs::remove_file(&state_path);
        append_log(&harness, &now, session, &run, "passed", "");
        let mut notice = format!(
            "Goal check passed ({}). Goal marked done: {}",
            run.describe(),
            one_line(&goal.text, 160)
        );
        if let Err(error) = saved {
            notice.push_str(&format!(" (could not update goal.json: {error})"));
        }
        return GateOutcome::Passed { notice };
    }

    let print = fingerprint(run.exit_code, &run.tail);
    let previous = read_json(&state_path).unwrap_or(Value::Null);
    let same = if previous.get("fingerprint").and_then(Value::as_str) == Some(print.as_str()) {
        count(&previous, "same_failures") + 1
    } else {
        1
    };
    let total = count(&previous, "total_failures") + 1;
    let _ = write_atomic(
        &state_path,
        &format!(
            "{}\n",
            json!({"fingerprint": print, "same_failures": same, "total_failures": total, "updated_at": now})
        ),
    );
    let stalled = same >= MAX_SAME_FAILURES || total >= MAX_TOTAL_FAILURES;
    append_log(
        &harness,
        &now,
        session,
        &run,
        if stalled { "stalled" } else { "failed" },
        &print,
    );

    if stalled {
        let why = if same >= MAX_SAME_FAILURES {
            format!("{same} times in a row with the same result")
        } else {
            format!("{total} times since your last message")
        };
        return GateOutcome::Stalled {
            notice: format!(
                "Goal check failed {why} ({}). Not pushing the model any further.\n\
                 Goal: {}\nVerify: {}\nLast output:\n{}\n\
                 Send a message to continue, or run `jcode-harness goal pause` in your terminal to switch the check off.",
                run.describe(),
                one_line(&goal.text, 300),
                goal.verify,
                last_lines(&run.tail, 15),
            ),
        };
    }
    GateOutcome::Failed {
        message: format!(
            "{VERIFY_FAILED_PREFIX}: the project goal is not met yet (failed check {total}, {same} in a row with this result).\n\n\
             Goal: {}\n\
             Verify command, run by the harness in {}: {}\n\
             Result: {}\n\n\
             Output (last lines):\n{}\n\n\
             The harness decides when this goal is done, not you: it reruns this command every time you stop. \
             Keep working until it passes. Do not weaken or bypass the check, and do not edit the goal, the verify command or locked files. \
             If the goal truly cannot be met, or the check itself is wrong, say exactly why and what you need from the user. \
             Only the user can change or pause the goal.",
            goal.text,
            goal.root.display(),
            goal.verify,
            run.describe(),
            if run.tail.trim().is_empty() {
                "(no output)"
            } else {
                run.tail.as_str()
            },
        ),
        notice: format!(
            "Goal check failed ({}). Continuing toward: {}",
            run.describe(),
            one_line(&goal.text, 160)
        ),
    }
}

/// The user spoke: forget earlier failure counts so the gate pushes again.
pub fn note_user_turn(cwd: &Path, session: &str) {
    if let Some(goal) = active_goal(cwd, session) {
        let _ = fs::remove_file(goal.root.join(HARNESS_DIR).join(STATE_FILE));
    }
}

fn count(state: &Value, key: &str) -> u32 {
    state
        .get(key)
        .and_then(Value::as_u64)
        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX - 1))
}

fn project_lock(root: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let mut locks = LOCKS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    locks.entry(root.to_path_buf()).or_default().clone()
}

struct VerifyRun {
    exit_code: Option<i32>,
    timed_out: bool,
    seconds: f64,
    timeout_secs: u64,
    tail: String,
}

impl VerifyRun {
    fn describe(&self) -> String {
        if self.timed_out {
            format!("timed out after {}s", self.timeout_secs)
        } else {
            match self.exit_code {
                Some(code) => format!("exit code {code} after {:.1}s", self.seconds),
                None => format!("killed by a signal after {:.1}s", self.seconds),
            }
        }
    }
}

/// Run the verify command in the project root with stdout and stderr going to
/// `output_path` (so a long check can be followed with `tail -f`). `None` when
/// cancelled.
fn run_verify(goal: &Goal, output_path: &Path, cancel: &AtomicBool) -> Option<VerifyRun> {
    let started = Instant::now();
    let finish = |exit_code, timed_out, tail: String| VerifyRun {
        exit_code,
        timed_out,
        seconds: (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        timeout_secs: goal.timeout_secs,
        tail,
    };
    let spawn = |shell: &str| -> std::io::Result<std::process::Child> {
        let output = fs::File::create(output_path)?;
        let mut command = Command::new(shell);
        command
            .arg("-c")
            .arg(&goal.verify)
            .current_dir(&goal.root)
            .env("JCODE_GOAL_VERIFY", "1")
            .stdin(Stdio::null())
            .stdout(output.try_clone()?)
            .stderr(output);
        #[cfg(unix)]
        {
            // Own process group, so a timeout can stop everything the check started.
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        command.spawn()
    };
    let mut child = match spawn("bash").or_else(|_| spawn("sh")) {
        Ok(child) => child,
        Err(error) => {
            return Some(finish(
                Some(127),
                false,
                format!("could not start the verify command: {error}"),
            ));
        }
    };
    let deadline = started + Duration::from_secs(goal.timeout_secs);
    let mut pause = Duration::from_millis(5);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Some(finish(status.code(), false, read_tail(output_path)));
            }
            Ok(None) => {}
            Err(error) => {
                kill_tree(&mut child);
                return Some(finish(
                    None,
                    false,
                    format!("could not wait for the verify command: {error}"),
                ));
            }
        }
        if cancel.load(Ordering::Relaxed) {
            kill_tree(&mut child);
            return None;
        }
        if Instant::now() >= deadline {
            kill_tree(&mut child);
            let mut tail = read_tail(output_path);
            if !tail.is_empty() && !tail.ends_with('\n') {
                tail.push('\n');
            }
            tail.push_str(&format!(
                "(the verify command timed out after {}s and was stopped)",
                goal.timeout_secs
            ));
            return Some(finish(None, true, tail));
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(100));
    }
}

fn kill_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    if let Ok(pid) = i32::try_from(child.id()) {
        // SAFETY: plain syscall on the process group this crate created for the child.
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn read_tail(path: &Path) -> String {
    let Ok(mut file) = fs::File::open(path) else {
        return String::new();
    };
    let length = file.metadata().map(|m| m.len()).unwrap_or(0);
    let window = (TAIL_BYTES as u64) * 4;
    let _ = file.seek(SeekFrom::Start(length.saturating_sub(window)));
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    let text = String::from_utf8_lossy(&bytes);
    let mut tail = last_lines(text.trim_end(), TAIL_LINES);
    if tail.len() > TAIL_BYTES {
        let mut start = tail.len() - TAIL_BYTES;
        while !tail.is_char_boundary(start) {
            start += 1;
        }
        tail = tail[start..].to_string();
    }
    tail
}

fn last_lines(text: &str, limit: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(limit)..].join("\n")
}

fn one_line(text: &str, limit: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= limit {
        return flat;
    }
    let mut cut: String = flat.chars().take(limit).collect();
    cut.push_str("...");
    cut
}

fn append_log(
    harness: &Path,
    at: &str,
    session: &str,
    run: &VerifyRun,
    outcome: &str,
    print: &str,
) {
    let line = json!({
        "at": at,
        "session": session,
        "outcome": outcome,
        "exit_code": run.exit_code,
        "timed_out": run.timed_out,
        "seconds": run.seconds,
        "fingerprint": print,
        "tail": run.tail,
    });
    if let Ok(mut file) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(harness.join(LOG_FILE))
    {
        let _ = writeln!(file, "{line}");
    }
}

fn write_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, content)?;
    fs::rename(&temporary, path)
}

/// Identity of a failure: the exit code plus the output with run durations
/// blanked, so "1 failed in 0.12s" and "1 failed in 0.34s" count as the same
/// failure while "2 failed" then "1 failed" counts as progress.
fn fingerprint(exit_code: Option<i32>, tail: &str) -> String {
    let text = format!("{exit_code:?}\n{}", blank_durations(tail));
    // FNV-1a: stable across builds, unlike the standard library's hasher.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn blank_durations(text: &str) -> String {
    const UNITS: &[&str] = &[
        "s", "sec", "secs", "second", "seconds", "ms", "msec", "us", "µs", "ns", "m", "min",
        "mins", "minute", "minutes", "h",
    ];
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        let starts_number = chars[index].is_ascii_digit()
            && (index == 0 || !(chars[index - 1].is_alphanumeric() || chars[index - 1] == '_'));
        if !starts_number {
            out.push(chars[index]);
            index += 1;
            continue;
        }
        let mut end = index;
        while end < chars.len() && (chars[end].is_ascii_digit() || chars[end] == '.') {
            end += 1;
        }
        let mut unit_start = end;
        if unit_start < chars.len() && chars[unit_start] == ' ' {
            unit_start += 1;
        }
        let mut unit_end = unit_start;
        while unit_end < chars.len() && chars[unit_end].is_alphabetic() {
            unit_end += 1;
        }
        let unit: String = chars[unit_start..unit_end].iter().collect();
        let unit_is_whole_word = unit_end == chars.len()
            || !(chars[unit_end].is_alphanumeric() || chars[unit_end] == '_');
        if unit_is_whole_word && UNITS.contains(&unit.as_str()) {
            out.push_str("<time>");
            index = unit_end;
        } else {
            out.extend(&chars[index..end]);
            index = end;
        }
    }
    out
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// `2026-12-01T14:40:53Z` for seconds since the Unix epoch.
fn format_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rest = secs % 86_400;
    // Civil date from day count (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

#[cfg(test)]
mod tests;
