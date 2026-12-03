//! Project-level completion gate.
//!
//! A project can declare a goal and a verify command in `.harness/goal.json`
//! (written by the `jcode-harness goal` command, protected from the agent by
//! the lock guard). While that goal is `active`, the server calls
//! [`evaluate`] whenever a turn is about to end for good. The verify command's
//! exit code, not the model's own report, decides whether the work is done:
//!
//! * exit 0: the goal is marked `done` and the turn ends. When the goal names
//!   an `evaluate` command, that command runs first (an independent evaluator,
//!   see [`EVALUATION_FAILED_PREFIX`]) and has to accept the result as well.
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
    ffi::OsString,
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
/// First words of the message sent back to the model when the verify command
/// passed but the independent evaluation rejected the result.
pub const EVALUATION_FAILED_PREFIX: &str = "EVALUATION FAILED";
/// Identical failures in a row before the gate stops pushing.
pub const MAX_SAME_FAILURES: u32 = 5;
/// Identical failures in a row before the model is told to change its approach.
pub const CHANGE_APPROACH_AFTER: u32 = 3;
/// Rejections by the evaluator, since the user's last message, before the gate
/// stops. An evaluator can be wrong, so the user looks at it sooner than at a
/// failing command.
pub const MAX_EVALUATION_REJECTIONS: u32 = 3;
/// Failures of any kind, since the user's last message, before the gate stops.
pub const MAX_TOTAL_FAILURES: u32 = 30;

const HARNESS_DIR: &str = ".harness";
const GOAL_FILE: &str = "goal.json";
const LOG_FILE: &str = "verify-log.jsonl";
const STATE_FILE: &str = "gate-state.json";
const WAITING_FILE: &str = "gate-waiting.json";
const OUTPUT_FILE: &str = "verify-output.log";
const EVALUATE_OUTPUT_FILE: &str = "evaluate-output.log";
const DEFAULT_TIMEOUT_SECS: u64 = 900;
const DEFAULT_EVALUATE_TIMEOUT_SECS: u64 = 900;
/// Exit code of the evaluate command that means "the result is rejected". Zero
/// accepts. Anything else means the evaluation itself could not be carried out.
const EVALUATE_REJECTED: i32 = 1;
/// Exit code of the evaluate command that means "rejected, and the verify
/// command itself does not test the goal". Only the user can change that
/// command, so the user is told at once (not after the rejection limit).
const EVALUATE_VERIFY_INADEQUATE: i32 = 3;
/// Exit code of the verify command that means "an outside cause stops the
/// check" (a login the user has to do, a service down for maintenance): the
/// model cannot fix it, so the result goes to the user instead (EX_TEMPFAIL).
pub const VERIFY_OUTSIDE_CAUSE: i32 = 75;
/// What the user was already told, so the same thing is not sent twice. Kept
/// when the user speaks (unlike the failure counts in `gate-state.json`).
const ALERTS_FILE: &str = "gate-alerts.json";
/// Last line of a notice that hands the problem to the user.
const CONTINUE_OR_PAUSE: &str = "Send a message to continue, or run `jcode-harness goal pause` in your terminal to switch the check off.";
/// Last line of the notice when the evaluator itself could not run.
const RETRY_OR_SKIP_EVALUATION: &str = "Send a message to try again once the evaluator works (`jcode-harness goal status` shows its last error). \
     To finish on the verify command alone, set the goal again in your terminal with `--no-evaluate`.";
const TAIL_LINES: usize = 60;
const TAIL_BYTES: usize = 4000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateOutcome {
    /// No active goal applies to this session. Behave exactly as without the gate.
    NotApplicable,
    /// The verify command passed, and so did the evaluation when the goal has
    /// one. The goal is now `done`.
    Passed { notice: String },
    /// The verify command failed, or the evaluator rejected the result. Send
    /// `message` to the model and keep working. `alert`, when present, also
    /// goes to the user (a part only the user can fix).
    Failed {
        message: String,
        notice: String,
        alert: Option<String>,
    },
    /// An outside cause the model cannot fix (verify exit
    /// [`VERIFY_OUTSIDE_CAUSE`]). Nothing goes to the model. Show `notice`, and
    /// send it to the user's channels when `alert` (not sent before).
    NeedsUser { notice: String, alert: bool },
    /// No progress (the same failure over and over, repeated rejections), or
    /// the evaluation could not run. Stop and tell the user.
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
    /// Command that judges the result once `verify` passes: exit 0 accepts,
    /// exit 1 rejects (its output goes to the model), anything else means it
    /// could not judge.
    pub evaluate: Option<String>,
    pub evaluate_timeout_secs: u64,
    /// The user's instructions, one per line as `R1: text`.
    pub requirements: Vec<String>,
}

impl Goal {
    /// The requirement list as a paragraph for a message to the model.
    fn requirements_paragraph(&self) -> String {
        if self.requirements.is_empty() {
            return String::new();
        }
        format!(
            "Requirements (the user's instructions, each one must be met):\n{}\n\n",
            self.requirements.join("\n")
        )
    }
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
        evaluate: value
            .get("evaluate")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|command| !command.is_empty())
            .map(str::to_string),
        evaluate_timeout_secs: value
            .get("evaluate_timeout_seconds")
            .and_then(Value::as_u64)
            .filter(|secs| *secs > 0)
            .unwrap_or(DEFAULT_EVALUATE_TIMEOUT_SECS),
        requirements: value
            .get("requirements")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        let id = item.get("id")?.as_str()?.trim();
                        let text = item.get("text")?.as_str()?.trim();
                        (!id.is_empty() && !text.is_empty()).then(|| format!("{id}: {text}"))
                    })
                    .collect()
            })
            .unwrap_or_default(),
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
    evaluate_with_progress(cwd, session, cancel, &|_| {})
}

/// [`evaluate_with_cancel`], calling `progress` with a line for the user when
/// the gate moves on to a second long step (the independent evaluation).
pub fn evaluate_with_progress(
    cwd: &Path,
    session: &str,
    cancel: &AtomicBool,
    progress: &dyn Fn(String),
) -> GateOutcome {
    evaluate_in(cwd, session, cancel, registry_file().as_deref(), progress)
}

/// How long to wait before retrying a turn that ended in an error (a usage
/// limit, a provider outage) while a goal is active. `attempt` counts from 0.
/// `None` once the waits add up to about six hours: stop and tell the user.
pub fn error_retry_delay(attempt: u32) -> Option<Duration> {
    const MINUTES: [u64; 6] = [1, 2, 5, 10, 20, 30];
    const ATTEMPTS: u32 = 15;
    (attempt < ATTEMPTS).then(|| {
        let minutes = MINUTES
            .get(attempt as usize)
            .copied()
            .unwrap_or(MINUTES[MINUTES.len() - 1]);
        Duration::from_secs(minutes * 60)
    })
}

/// Identity of a git work tree's content: HEAD, the status, the diff against
/// HEAD, and size and modification time of untracked files. The harness's own
/// `.harness/` files are left out (the gate writes its logs there). `None`
/// outside a git work tree, so callers fall back to their old behaviour.
pub fn worktree_fingerprint(dir: &Path) -> Option<String> {
    let git = |args: &[&str]| -> Option<Vec<u8>> {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        output.status.success().then_some(output.stdout)
    };
    let top = String::from_utf8(git(&["rev-parse", "--show-toplevel"])?).ok()?;
    let top = PathBuf::from(top.trim());
    const SCOPE: [&str; 3] = ["--", ":(top)", ":(top,exclude,glob)**/.harness/**"];
    let head = git(&["rev-parse", "-q", "--verify", "HEAD"]).unwrap_or_default();
    let mut status_args = vec!["status", "--porcelain=v1", "-z", "--untracked-files=all"];
    status_args.extend(SCOPE);
    let status = git(&status_args)?;
    let mut diff_args = vec!["diff", "--no-ext-diff", "--binary"];
    if !head.is_empty() {
        diff_args.push("HEAD");
    }
    diff_args.extend(SCOPE);
    let diff = git(&diff_args).unwrap_or_default();
    let mut hash = Fnv::new();
    hash.add(&head);
    hash.add(&status);
    hash.add(&diff);
    for entry in status.split(|byte| *byte == 0) {
        let Some(path) = entry.strip_prefix(b"?? ") else {
            continue;
        };
        let path = top.join(String::from_utf8_lossy(path).as_ref());
        if let Ok(meta) = fs::metadata(&path) {
            let modified = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            hash.add(format!("{}:{modified}", meta.len()).as_bytes());
        }
    }
    Some(hash.hex())
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // Separator, so ("ab", "c") and ("a", "bc") differ.
        self.0 ^= 0xff;
        self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
    }
    fn hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

fn evaluate_in(
    cwd: &Path,
    session: &str,
    cancel: &AtomicBool,
    registry: Option<&Path>,
    progress: &dyn Fn(String),
) -> GateOutcome {
    let Some((_, found)) = find_goal(cwd, session, registry) else {
        return GateOutcome::NotApplicable;
    };
    // Running the check again on the same files gives the same answer, so a
    // check that did not pass is not repeated until something changed. The
    // user speaking clears the record (`note_user_turn`): they may have fixed
    // an outside cause, so the check runs once more then.
    let tree = worktree_fingerprint(&found.root);
    let state_path = found.root.join(HARNESS_DIR).join(STATE_FILE);
    if let Some(tree) = &tree
        && read_json(&state_path).and_then(|state| state.get("tree").cloned()) == Some(json!(tree))
    {
        return GateOutcome::NotApplicable;
    }
    let outcome = run_gate(&found, session, cancel, progress);
    // A goal that passed has no state file any more: nothing to remember.
    if let Some(tree) = tree
        && !matches!(
            outcome,
            GateOutcome::Passed { .. } | GateOutcome::NotApplicable
        )
        && let Some(mut state) = read_json(&state_path)
    {
        state["tree"] = json!(tree);
        let _ = write_atomic(&state_path, &format!("{state}\n"));
    }
    outcome
}

fn run_gate(
    found: &Goal,
    session: &str,
    cancel: &AtomicBool,
    progress: &dyn Fn(String),
) -> GateOutcome {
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
    // A real check is about to run: an earlier postponement is over.
    let _ = fs::remove_file(harness.join(WAITING_FILE));
    progress(format!(
        "Checking the project goal before stopping: running `{}` in {} (live output: .harness/{OUTPUT_FILE})",
        goal.verify,
        goal.root.display()
    ));
    let verify = CommandSpec {
        command: &goal.verify,
        what: "verify command",
        marker: "JCODE_GOAL_VERIFY",
        timeout_secs: goal.timeout_secs,
    };
    let Some(run) = run_command(&goal.root, &verify, &harness.join(OUTPUT_FILE), cancel) else {
        return GateOutcome::NotApplicable;
    };
    let state_path = harness.join(STATE_FILE);
    let now = format_utc(now_secs());
    let previous = read_json(&state_path).unwrap_or(Value::Null);

    if run.passed() {
        append_log(&harness, &now, session, "verify", &run, "passed", "");
        let Some(command) = goal.evaluate.as_deref() else {
            let saved = mark_done(&harness, &mut goal_value, &now);
            let mut notice = format!(
                "Goal check passed ({}). Goal marked done: {}",
                run.describe(),
                one_line(&goal.text, 160)
            );
            if let Err(error) = saved {
                notice.push_str(&format!(" (could not update goal.json: {error})"));
            }
            return GateOutcome::Passed { notice };
        };
        progress(format!(
            "Goal check passed ({}). Now running the independent evaluation: `{command}` (live output: .harness/{EVALUATE_OUTPUT_FILE})",
            run.describe()
        ));
        let evaluate = CommandSpec {
            command,
            what: "evaluate command",
            marker: "JCODE_GOAL_EVALUATE",
            timeout_secs: goal.evaluate_timeout_secs,
        };
        let Some(judged) = run_command(
            &goal.root,
            &evaluate,
            &harness.join(EVALUATE_OUTPUT_FILE),
            cancel,
        ) else {
            return GateOutcome::NotApplicable;
        };
        let now = format_utc(now_secs());
        return evaluation_outcome(
            &harness,
            &goal,
            &mut goal_value,
            &previous,
            session,
            &now,
            &run,
            &judged,
        );
    }

    let print = fingerprint(run.exit_code, &run.tail);
    if run.exit_code == Some(VERIFY_OUTSIDE_CAUSE) && !run.timed_out {
        return outside_cause(&harness, &goal, &previous, session, &now, &run, &print);
    }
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
            json!({
                "fingerprint": print,
                "same_failures": same,
                "total_failures": total,
                "evaluation_rejections": count(&previous, "evaluation_rejections"),
                "stopped": same >= MAX_SAME_FAILURES || total >= MAX_TOTAL_FAILURES,
                "updated_at": now,
            })
        ),
    );
    let stalled = same >= MAX_SAME_FAILURES || total >= MAX_TOTAL_FAILURES;
    append_log(
        &harness,
        &now,
        session,
        "verify",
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
                 Goal: {}\nVerify: {}\nLast output:\n{}\n{CONTINUE_OR_PAUSE}",
                run.describe(),
                one_line(&goal.text, 300),
                goal.verify,
                last_lines(&run.tail, 15),
            ),
        };
    }
    let change_approach = if same >= CHANGE_APPROACH_AFTER {
        format!(
            "\n\nThis is the same failure {same} times in a row, so repeating what you did will not work. \
             Before you change anything else: write down what you tried and why each attempt failed, find the actual cause \
             (read the failing output and the code it points at, check the documentation, run a smaller experiment), \
             then take a different approach. After {MAX_SAME_FAILURES} identical failures the harness stops and hands the problem to the user."
        )
    } else {
        String::new()
    };
    GateOutcome::Failed {
        alert: None,
        message: format!(
            "{VERIFY_FAILED_PREFIX}: the project goal is not met yet (failed check {total}, {same} in a row with this result).\n\n\
             Goal: {}\n\
             {}\
             Verify command, run by the harness in {}: {}\n\
             Result: {}\n\n\
             Output (last lines):\n{}\n\n\
             The harness decides when this goal is done, not you: it reruns this command every time you stop. \
             Keep working until it passes. Do not weaken or bypass the check, and do not edit the goal, the verify command or locked files. \
             If the goal truly cannot be met, or the check itself is wrong, say exactly why and what you need from the user. \
             Only the user can change or pause the goal.{change_approach}",
            goal.text,
            goal.requirements_paragraph(),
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

/// Decide what the evaluator's exit code means for a goal whose verify
/// command just passed.
#[allow(clippy::too_many_arguments)]
fn evaluation_outcome(
    harness: &Path,
    goal: &Goal,
    goal_value: &mut Value,
    previous: &Value,
    session: &str,
    now: &str,
    verified: &CommandRun,
    judged: &CommandRun,
) -> GateOutcome {
    let report = if judged.tail.trim().is_empty() {
        "(no output)"
    } else {
        judged.tail.as_str()
    };
    if judged.passed() {
        append_log(harness, now, session, "evaluate", judged, "accepted", "");
        let saved = mark_done(harness, goal_value, now);
        let mut notice = format!(
            "Goal check passed ({}) and the independent evaluation accepted the result ({}). Goal marked done: {}",
            verified.describe(),
            judged.describe(),
            one_line(&goal.text, 160)
        );
        if let Err(error) = saved {
            notice.push_str(&format!(" (could not update goal.json: {error})"));
        }
        return GateOutcome::Passed { notice };
    }
    let inadequate = judged.exit_code == Some(EVALUATE_VERIFY_INADEQUATE) && !judged.timed_out;
    if (judged.exit_code != Some(EVALUATE_REJECTED) && !inadequate) || judged.timed_out {
        append_log(harness, now, session, "evaluate", judged, "unavailable", "");
        let _ = write_atomic(
            &harness.join(STATE_FILE),
            &format!(
                "{}\n",
                json!({
                    "fingerprint": "",
                    "same_failures": 0,
                    "total_failures": count(previous, "total_failures"),
                    "evaluation_rejections": count(previous, "evaluation_rejections"),
                    "stopped": true,
                    "updated_at": now,
                })
            ),
        );
        return GateOutcome::Stalled {
            notice: format!(
                "The goal check passed, but the independent evaluation could not run ({}). \
                 The goal stays open: it is not marked done without an evaluation.\n\
                 Goal: {}\nEvaluate: {}\nOutput:\n{}\n{RETRY_OR_SKIP_EVALUATION}",
                judged.describe(),
                one_line(&goal.text, 300),
                goal.evaluate.as_deref().unwrap_or(""),
                last_lines(report, 15),
            ),
        };
    }

    let rejections = count(previous, "evaluation_rejections") + 1;
    let total = count(previous, "total_failures") + 1;
    let _ = write_atomic(
        &harness.join(STATE_FILE),
        &format!(
            "{}\n",
            json!({
                "fingerprint": "",
                "same_failures": 0,
                "total_failures": total,
                "evaluation_rejections": rejections,
                "stopped": rejections >= MAX_EVALUATION_REJECTIONS || total >= MAX_TOTAL_FAILURES,
                "updated_at": now,
            })
        ),
    );
    let stalled = rejections >= MAX_EVALUATION_REJECTIONS || total >= MAX_TOTAL_FAILURES;
    append_log(
        harness,
        now,
        session,
        "evaluate",
        judged,
        if stalled {
            "stalled"
        } else if inadequate {
            "verify_inadequate"
        } else {
            "rejected"
        },
        "",
    );
    // Only the user can change the verify command: tell them at the first
    // rejection that says it is too weak, once per verify command.
    let alert = (inadequate
        && first_alert(harness, "verify_inadequate", &goal.verify))
    .then(|| {
        format!(
            "The evaluator says the verify command does not really test the goal. Only you can change it.\n\
             Goal: {}\nVerify: {}\nEvaluator's report:\n{}\nFull verdict: .harness/evaluation.json\n\
             To change it, in your terminal: jcode-harness goal set --verify \"<new command>\" \"<goal>\" (the work goes on meanwhile).",
            one_line(&goal.text, 300),
            goal.verify,
            last_lines(report, 25),
        )
    });
    if stalled {
        return GateOutcome::Stalled {
            notice: format!(
                "The independent evaluation rejected the result {rejections} times since your last message. \
                 Not pushing the model any further: please look at the report yourself, the evaluator can be wrong.\n\
                 Goal: {}\nEvaluator's last report:\n{}\nFull verdict: .harness/evaluation.json\n{CONTINUE_OR_PAUSE}",
                one_line(&goal.text, 300),
                last_lines(report, 25),
            ),
        };
    }
    GateOutcome::Failed {
        message: format!(
            "{EVALUATION_FAILED_PREFIX}: the verify command passed, but an independent evaluator checked the project \
             against the goal and the requirements and rejected the result (rejection {rejections}; \
             after {MAX_EVALUATION_REJECTIONS} the harness stops and asks the user).\n\n\
             Goal: {}\n\
             {}\
             Evaluator's report:\n{}\n\n\
             The evaluator is a different model with read-only access. It judges the project files, not your summary. \
             Fix every point it lists in the files themselves, then stop: the harness reruns the verify command and the evaluation. \
             Do not change files only to look compliant, and do not weaken any check. \
             If a point is factually wrong, say exactly why with evidence (file and line) and still fix the others. \
             Do not edit the goal, the requirements, the verify command or locked files. Only the user can.{}",
            goal.text,
            goal.requirements_paragraph(),
            report,
            if inadequate {
                "\n\nThe evaluator also found the verify command too weak. Changing it is for only the user, \
                 and the harness has told them. Do not wait for their answer: fix the other points now."
            } else {
                ""
            },
        ),
        alert,
        notice: format!(
            "Independent evaluation rejected the result ({}). Continuing toward: {}",
            judged.describe(),
            one_line(&goal.text, 160)
        ),
    }
}

/// The verify command reported an outside cause: record it, tell the user once,
/// and leave the model out of it.
fn outside_cause(
    harness: &Path,
    goal: &Goal,
    previous: &Value,
    session: &str,
    now: &str,
    run: &CommandRun,
    print: &str,
) -> GateOutcome {
    let _ = write_atomic(
        &harness.join(STATE_FILE),
        &format!(
            "{}\n",
            json!({
                "fingerprint": print,
                "same_failures": 0,
                "total_failures": count(previous, "total_failures"),
                "evaluation_rejections": count(previous, "evaluation_rejections"),
                "stopped": true,
                "updated_at": now,
            })
        ),
    );
    append_log(harness, now, session, "verify", run, "external", print);
    let alert = first_alert(harness, "external", print);
    GateOutcome::NeedsUser {
        notice: format!(
            "The goal check stopped on an outside cause the model cannot fix ({}). It was not passed to the model.\n\
             Goal: {}\nVerify: {}\nLast output:\n{}\n\
             Fix the cause, then send any message: the check runs again.",
            run.describe(),
            one_line(&goal.text, 300),
            goal.verify,
            last_lines(&run.tail, 15),
        ),
        alert,
    }
}

/// Whether `value` is new for `key` in the alerts file. Records it when new.
fn first_alert(harness: &Path, key: &str, value: &str) -> bool {
    let path = harness.join(ALERTS_FILE);
    let mut alerts = read_json(&path).unwrap_or_else(|| json!({}));
    if alerts.get(key).and_then(Value::as_str) == Some(value) {
        return false;
    }
    alerts[key] = json!(value);
    let _ = write_atomic(&path, &format!("{alerts}\n"));
    true
}

fn mark_done(harness: &Path, goal_value: &mut Value, now: &str) -> std::io::Result<()> {
    goal_value["status"] = json!("done");
    goal_value["done_at"] = json!(now);
    let saved = write_atomic(
        &harness.join(GOAL_FILE),
        &format!(
            "{}\n",
            serde_json::to_string_pretty(goal_value).unwrap_or_default()
        ),
    );
    let _ = fs::remove_file(harness.join(STATE_FILE));
    saved
}

/// The user spoke: forget earlier failure counts so the gate pushes again.
pub fn note_user_turn(cwd: &Path, session: &str) {
    if let Some(goal) = active_goal(cwd, session) {
        let path = goal.root.join(HARNESS_DIR).join(STATE_FILE);
        let previous = read_json(&path).unwrap_or(Value::Null);
        let failed = count(&previous, "total_failures") > 0
            || previous.get("last_check_failed").and_then(Value::as_bool) == Some(true);
        // Counts reset (the user may have fixed the cause); the fact that the
        // last check failed stays visible on the status line.
        let _ = fs::remove_file(&path);
        if failed {
            let _ = write_atomic(&path, &format!("{}\n", json!({"last_check_failed": true})));
        }
    }
}

/// The gate postponed its check because the session is waiting for running
/// background work (`waiting_on`: task or worker ids). Recorded in
/// `.harness/gate-waiting.json` so the status line and outside watchers can
/// tell waiting from idling. The next check removes the record.
pub fn note_waiting(cwd: &Path, session: &str, waiting_on: &[String]) {
    let Some(goal) = active_goal(cwd, session) else {
        return;
    };
    let path = goal.root.join(HARNESS_DIR).join(WAITING_FILE);
    let ids = json!(waiting_on);
    let since = read_json(&path)
        .filter(|old| old.get("waiting_on") == Some(&ids))
        .and_then(|old| old.get("since").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| format_utc(now_secs()));
    let _ = write_atomic(
        &path,
        &format!(
            "{}\n",
            json!({"waiting_on": ids, "since": since, "session": session})
        ),
    );
}

/// Where a goal stands, for a status line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoalState {
    /// Open: the gate checks it whenever the session is about to stop.
    Active,
    /// Open, but the gate stopped pushing and waits for the user.
    Stopped,
    Paused,
    /// Finished within the last hour.
    Done,
}

/// One line about the project goal, for a status line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoalDisplay {
    pub state: GoalState,
    pub text: String,
}

/// How long a finished goal stays on screen.
const SHOW_DONE_FOR: Duration = Duration::from_secs(3600);

/// The goal of the project `cwd` is in, summed up for a status line: what it
/// is, and how the checks are going. `None` without a goal, and for a goal
/// that was finished a while ago. Reads a few small files, so cache the result
/// rather than calling it on every frame.
pub fn goal_display(cwd: &Path) -> Option<GoalDisplay> {
    let root = cwd
        .ancestors()
        .find(|dir| dir.join(HARNESS_DIR).join(GOAL_FILE).is_file())?;
    let harness = root.join(HARNESS_DIR);
    let goal_file = harness.join(GOAL_FILE);
    let value = read_json(&goal_file)?;
    let goal = one_line(value.get("goal").and_then(Value::as_str).unwrap_or(""), 48);
    // A goal that is one step of a larger plan says which step ("T2 2/5").
    let step = value
        .get("label")
        .and_then(Value::as_str)
        .map(|label| one_line(label, 24))
        .filter(|label| !label.is_empty())
        .map(|label| format!(" [{label}]"))
        .unwrap_or_default();
    match value.get("status").and_then(Value::as_str)? {
        "done" => {
            let age = fs::metadata(&goal_file).ok()?.modified().ok()?.elapsed();
            // A clock that went backwards reads as "just now".
            (age.unwrap_or_default() < SHOW_DONE_FOR).then(|| GoalDisplay {
                state: GoalState::Done,
                text: format!("goal done{step}: {goal}"),
            })
        }
        // Written by an agent, not yet approved by the user: the gate does not run it.
        "draft" => Some(GoalDisplay {
            state: GoalState::Stopped,
            text: format!("goal draft{step}: {goal} · needs you: jcode-harness goal approve"),
        }),
        "paused" => Some(GoalDisplay {
            state: GoalState::Paused,
            text: format!("goal paused{step}: {goal}"),
        }),
        "active" => {
            let state = read_json(&harness.join(STATE_FILE)).unwrap_or(Value::Null);
            let rejections = count(&state, "evaluation_rejections");
            let failures = count(&state, "total_failures").saturating_sub(rejections);
            let requirements = value
                .get("requirements")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let mut text = format!("goal{step}: {goal}");
            if requirements > 0 {
                text.push_str(&format!(" · {requirements} requirements"));
            }
            if failures > 0 {
                text.push_str(&format!(" · check failed ×{failures}"));
            } else if state.get("last_check_failed").and_then(Value::as_bool) == Some(true) {
                text.push_str(" · last check failed");
            }
            if rejections > 0 {
                text.push_str(&format!(" · evaluator rejected ×{rejections}"));
            }
            let stopped = state.get("stopped").and_then(Value::as_bool) == Some(true);
            if stopped {
                text.push_str(" · stopped, needs you");
            } else if harness.join(WAITING_FILE).is_file() {
                text.push_str(" · waiting for background work");
            }
            Some(GoalDisplay {
                state: if stopped {
                    GoalState::Stopped
                } else {
                    GoalState::Active
                },
                text,
            })
        }
        _ => None,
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

struct CommandRun {
    exit_code: Option<i32>,
    timed_out: bool,
    seconds: f64,
    timeout_secs: u64,
    tail: String,
}

impl CommandRun {
    fn passed(&self) -> bool {
        self.exit_code == Some(0) && !self.timed_out
    }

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

/// A shell command the gate runs for a goal.
struct CommandSpec<'a> {
    command: &'a str,
    /// How messages name it: "verify command", "evaluate command".
    what: &'a str,
    /// Environment variable set to `1` for the command.
    marker: &'a str,
    timeout_secs: u64,
}

/// `PATH` for the gate's commands: the server's own, plus `~/.local/bin` where
/// the harness tools are installed (a daemon often starts without it).
fn search_path(home: Option<OsString>, path: Option<OsString>) -> Option<OsString> {
    let local_bin = PathBuf::from(home?).join(".local/bin");
    let mut dirs: Vec<PathBuf> = path
        .as_deref()
        .map(|path| std::env::split_paths(path).collect())
        .unwrap_or_default();
    if !dirs.contains(&local_bin) {
        dirs.push(local_bin);
    }
    std::env::join_paths(dirs).ok()
}

/// Run a goal command in the project root with stdout and stderr going to
/// `output_path` (so a long run can be followed with `tail -f`). `None` when
/// cancelled.
fn run_command(
    root: &Path,
    spec: &CommandSpec,
    output_path: &Path,
    cancel: &AtomicBool,
) -> Option<CommandRun> {
    let started = Instant::now();
    let finish = |exit_code, timed_out, tail: String| CommandRun {
        exit_code,
        timed_out,
        seconds: (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        timeout_secs: spec.timeout_secs,
        tail,
    };
    let spawn = |shell: &str| -> std::io::Result<std::process::Child> {
        let output = fs::File::create(output_path)?;
        let mut command = Command::new(shell);
        command
            .arg("-c")
            .arg(spec.command)
            .current_dir(root)
            .env(spec.marker, "1")
            // The harness runs these, not an agent session: its tools tell the
            // two apart by this variable.
            .env_remove("JCODE_SESSION_ID")
            .stdin(Stdio::null())
            .stdout(output.try_clone()?)
            .stderr(output);
        if let Some(path) = search_path(std::env::var_os("HOME"), std::env::var_os("PATH")) {
            command.env("PATH", path);
        }
        #[cfg(unix)]
        {
            // Own process group, so a timeout can stop everything the command started.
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
                format!("could not start the {}: {error}", spec.what),
            ));
        }
    };
    let deadline = started + Duration::from_secs(spec.timeout_secs);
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
                    format!("could not wait for the {}: {error}", spec.what),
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
                "(the {} timed out after {}s and was stopped)",
                spec.what, spec.timeout_secs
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
    stage: &str,
    run: &CommandRun,
    outcome: &str,
    print: &str,
) {
    let line = json!({
        "at": at,
        "session": session,
        "stage": stage,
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
