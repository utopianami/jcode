//! Project completion gate, daemon side.
//!
//! While a project has an active goal (`.harness/goal.json`, see the
//! `jcode-project-control` crate), a turn only ends for good once the
//! project's verify command passes. The model saying "done" is not enough.
//!
//! [`push_if_unverified`] is called by the daemon continuation loop at the
//! point where it would otherwise let the session go idle.
//!
//! A session whose todo list says it is waiting for background work that is
//! still running (a long build, a training run, swarm workers) is waiting, not
//! finished. The check is postponed: jcode wakes the session when that work
//! ends, and that turn's end is checked.
//!
//! [`retry_after_error`] keeps a turn the daemon started itself alive across
//! provider errors (usage limits, outages): nobody is watching at night, and
//! without it the session would sit idle with the goal still open.

use crate::{agent::Agent, protocol::ServerEvent};
use anyhow::Result;
use jcode_project_control::GateOutcome;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::mpsc;

/// The retry wait is slept in slices of this length so a stop request or a new
/// user message is noticed quickly.
const RETRY_WAIT_SLICE: std::time::Duration = std::time::Duration::from_secs(1);

/// Stops the verify command if the turn task is dropped while it runs.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn notify(event_tx: &mpsc::UnboundedSender<ServerEvent>, message: String) {
    let _ = event_tx.send(ServerEvent::Notification {
        from_session: "runtime".into(),
        from_name: Some("goal check".into()),
        notification_type: crate::protocol::NotificationType::Message {
            scope: Some("runtime".into()),
            channel: None,
            tldr: None,
        },
        message,
    });
}

/// Tell the user outside the TUI as well (Telegram, Discord: whatever channels
/// the config enables). Used when the gate stops pushing or the goal is done,
/// which is when someone away from the screen wants to know.
fn alert_user(goal: &jcode_project_control::Goal, text: &str) {
    let project = goal
        .root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| goal.root.display().to_string());
    crate::channel::ChannelRegistry::from_config(&crate::config::config().safety)
        .send_all(&format!("jcode goal [{project}]\n{text}"));
}

/// The session and folder the gate works with. Child sessions and swarm lane
/// workers have a narrower job than the project goal, so the gate leaves them
/// alone. Their coordinator is the one held to the goal.
fn gated_session(agent: &Agent) -> Option<(String, PathBuf)> {
    let session_id = agent.session_id().to_string();
    if agent.parent_session_id().is_some() || crate::todo::is_lane_worker(&session_id) {
        return None;
    }
    Some((session_id, PathBuf::from(agent.working_dir()?)))
}

/// Running work split into what an unfinished todo is waiting for (its
/// `waiting_on` tasks, the workers it is assigned to) and what merely runs in
/// the background, such as a dev server.
fn running_work(todos: &crate::todo::followup::TodoSnapshot) -> (Vec<String>, Vec<String>) {
    let unfinished: Vec<_> = todos
        .todos
        .iter()
        .filter(|todo| crate::todo::followup::is_incomplete_todo(todo))
        .collect();
    let (mut awaited, unawaited): (Vec<String>, Vec<String>) = todos
        .running_background_tasks
        .iter()
        .cloned()
        .partition(|id| unfinished.iter().any(|todo| todo.waiting_on.contains(id)));
    awaited.extend(todos.running_workers.iter().cloned());
    (awaited, unawaited)
}

/// The user sent a message: earlier failure counts no longer say the session is stuck.
/// Also remember what the work tree looked like, so a turn that only answered
/// (changed no file) is not pushed on afterwards (see [`unchanged_since_user_turn`]).
pub(super) fn note_user_turn(agent: &Agent) {
    let session_id = agent.session_id().to_string();
    let baseline = turn_state(agent);
    user_turn_baselines()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(session_id, baseline);
    if let Some((session_id, cwd)) = gated_session(agent) {
        jcode_project_control::note_user_turn(&cwd, &session_id);
    }
}

fn user_turn_baselines()
-> &'static std::sync::Mutex<std::collections::HashMap<String, Option<String>>> {
    static BASELINES: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, Option<String>>>,
    > = std::sync::OnceLock::new();
    BASELINES.get_or_init(Default::default)
}

/// Whether the work tree and the todo plan are exactly as they were when the user last spoke: the
/// turn answered a question, or the model was told to wait. Then nothing is
/// pushed to the model (todo reminders, quality digests, the goal check): a
/// push would turn a reply to the user into unasked work. `false` outside git
/// and when no user turn was seen, which keeps the old behaviour there.
pub(super) fn unchanged_since_user_turn(agent: &Agent) -> bool {
    let baseline = user_turn_baselines()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(agent.session_id())
        .cloned()
        .flatten();
    let Some(baseline) = baseline else {
        return false;
    };
    turn_state(agent).is_some_and(|now| now == baseline)
}

/// The work tree fingerprint plus the session's todo plan. `None` outside git.
fn turn_state(agent: &Agent) -> Option<String> {
    let tree = agent
        .working_dir()
        .and_then(|dir| jcode_project_control::worktree_fingerprint(std::path::Path::new(dir)))?;
    let todos = crate::todo::load_todos(agent.session_id())
        .ok()
        .and_then(|todos| serde_json::to_string(&todos).ok())
        .unwrap_or_default();
    Some(format!("{tree}\n{todos}"))
}

/// Run the project's verify command when the session is about to go idle.
///
/// `todos` is the session's todo state with the work that is running for it.
///
/// Returns `true` after a failed check was handed to the model and that turn
/// ran, so the caller should evaluate the turn end again. Returns `false` when
/// the session may stop: no active goal, the check passed, the session is
/// stuck on the same failure, the user switched continuation off, or a todo is
/// waiting for running background work.
pub(super) async fn push_if_unverified(
    agent: &mut Agent,
    lease: &crate::agent::TurnLease,
    event_tx: &mpsc::UnboundedSender<ServerEvent>,
    todos: &crate::todo::followup::TodoSnapshot,
) -> Result<bool> {
    let Some((session_id, cwd)) = gated_session(agent) else {
        return Ok(false);
    };
    if !super::runtime_ssh_loops::continuation_allowed(&session_id) {
        return Ok(false);
    }
    let Some(goal) = jcode_project_control::active_goal(&cwd, &session_id) else {
        return Ok(false);
    };
    let (awaited, unawaited) = running_work(todos);
    if !awaited.is_empty() {
        jcode_project_control::note_waiting(&cwd, &session_id, &awaited);
        crate::logging::info(&format!(
            "PROJECT_GATE session={session_id} outcome=waiting running={}",
            awaited.len()
        ));
        notify(
            event_tx,
            format!(
                "Goal check postponed: the todo list is waiting for work that is still running ({}). The session wakes when it ends, and the goal is checked after that turn.",
                awaited.join(", ")
            ),
        );
        return Ok(false);
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(cancel.clone());
    let outcome = {
        let session_id = session_id.clone();
        let progress_tx = event_tx.clone();
        tokio::task::spawn_blocking(move || {
            jcode_project_control::evaluate_with_progress(&cwd, &session_id, &cancel, &|line| {
                notify(&progress_tx, line)
            })
        })
        .await?
    };
    match outcome {
        GateOutcome::NotApplicable => Ok(false),
        GateOutcome::Passed { notice } => {
            crate::logging::info(&format!("PROJECT_GATE session={session_id} outcome=passed"));
            alert_user(&goal, &notice);
            notify(event_tx, notice);
            Ok(false)
        }
        GateOutcome::Stalled { notice } => {
            crate::logging::info(&format!(
                "PROJECT_GATE session={session_id} outcome=stalled"
            ));
            alert_user(&goal, &notice);
            notify(event_tx, notice);
            Ok(false)
        }
        GateOutcome::NeedsUser { notice, alert } => {
            crate::logging::info(&format!(
                "PROJECT_GATE session={session_id} outcome=needs_user alert={alert}"
            ));
            if alert {
                alert_user(&goal, &notice);
            }
            notify(event_tx, notice);
            Ok(false)
        }
        GateOutcome::Failed {
            mut message,
            notice,
            alert,
        } => {
            if let Some(alert) = alert {
                alert_user(&goal, &alert);
            }
            if !unawaited.is_empty() {
                message.push_str(&format!(
                    "\n\nBackground tasks of this session are still running: {}. If the goal depends on one of them, do not report on it now: record the wait with the todo tool (`waiting_on` with the task id on the todo it blocks) and end the turn. The harness then postpones this check until the task has ended.",
                    unawaited.join(", ")
                ));
            }
            // The check can take minutes. Respect a stop that arrived meanwhile.
            if agent.graceful_shutdown_signal().is_set()
                || !super::runtime_ssh_loops::continuation_allowed(&session_id)
            {
                crate::logging::info(&format!(
                    "PROJECT_GATE session={session_id} outcome=failed action=hold"
                ));
                notify(event_tx, format!("{notice} (not continuing: paused)"));
                return Ok(false);
            }
            crate::logging::info(&format!(
                "PROJECT_GATE session={session_id} outcome=failed action=continue"
            ));
            notify(event_tx, notice);
            // Shown as a system entry, never as something the user typed.
            let result = agent
                .run_reserved_streaming_mpsc(
                    lease,
                    &message,
                    Vec::new(),
                    None,
                    event_tx.clone(),
                    Some(crate::session::StoredDisplayRole::System),
                )
                .await;
            let result = super::turn_failover::retry_turn_with_server_failover(
                agent,
                lease,
                result,
                None,
                event_tx.clone(),
            )
            .await;
            retry_after_error(agent, lease, result, event_tx).await?;
            Ok(true)
        }
    }
}

/// Given the result of a turn the daemon started on its own (a continuation
/// or a gate push), wait and run it again while it keeps ending in an error
/// and the project goal is still open.
///
/// The waits come from [`jcode_project_control::error_retry_delay`]: short at
/// first, then every half hour, about six hours in total, so a usage limit that
/// resets overnight is ridden out. Returns the last result. Without an active
/// goal, or once the user stops the session, the result is passed through
/// untouched.
pub(super) async fn retry_after_error(
    agent: &mut Agent,
    lease: &crate::agent::TurnLease,
    mut result: Result<()>,
    event_tx: &mpsc::UnboundedSender<ServerEvent>,
) -> Result<()> {
    let mut attempt = 0;
    while let Err(error) = &result {
        let Some((session_id, cwd)) = gated_session(agent) else {
            break;
        };
        let may_continue = |agent: &Agent| {
            !agent.graceful_shutdown_signal().is_set()
                && super::runtime_ssh_loops::continuation_allowed(&session_id)
                && agent.validate_server_turn(lease).is_ok()
        };
        if !may_continue(agent) {
            break;
        }
        let Some(goal) = jcode_project_control::active_goal(&cwd, &session_id) else {
            break;
        };
        let error = crate::util::format_error_chain(error);
        let Some(delay) = jcode_project_control::error_retry_delay(attempt) else {
            crate::logging::info(&format!(
                "PROJECT_GATE session={session_id} outcome=error action=give_up attempts={attempt}"
            ));
            let notice = format!(
                "The turn kept ending in an error ({attempt} retries over about six hours), so the harness is giving up.                  The goal is still open: {}\nLast error: {error}\nSend a message to continue.",
                goal.text
            );
            alert_user(&goal, &notice);
            notify(event_tx, notice);
            break;
        };
        crate::logging::info(&format!(
            "PROJECT_GATE session={session_id} outcome=error action=retry attempt={attempt} wait_secs={}",
            delay.as_secs()
        ));
        notify(
            event_tx,
            format!(
                "The turn stopped on an error: {error}\nThe project goal is still open, so the harness retries in {} min (retry {}). Press Esc to stop.",
                delay.as_secs().div_ceil(60),
                attempt + 1
            ),
        );
        // Wake early when the user typed something or asked the session to stop.
        // Tests do not sit through the real schedule.
        let wait_until =
            tokio::time::Instant::now() + if cfg!(test) { delay / 100_000 } else { delay };
        while tokio::time::Instant::now() < wait_until {
            if agent.has_soft_interrupts() || !may_continue(agent) {
                break;
            }
            tokio::time::sleep(RETRY_WAIT_SLICE.min(wait_until - tokio::time::Instant::now()))
                .await;
        }
        if !may_continue(agent) || jcode_project_control::active_goal(&cwd, &session_id).is_none() {
            break;
        }
        attempt += 1;
        // Nothing came back from the model: run the same request again instead of
        // stacking a copy of it. After a partial reply, ask it to carry on.
        let retried = if agent.last_message_role() == Some(crate::message::Role::User) {
            agent
                .continue_turn_after_failover(lease, None, event_tx.clone())
                .await
        } else {
            agent
                .run_reserved_streaming_mpsc(
                    lease,
                    &format!(
                        "The previous turn stopped on an error ({error}). Continue from where you left off."
                    ),
                    Vec::new(),
                    None,
                    event_tx.clone(),
                    Some(crate::session::StoredDisplayRole::System),
                )
                .await
        };
        result = super::turn_failover::retry_turn_with_server_failover(
            agent,
            lease,
            retried,
            None,
            event_tx.clone(),
        )
        .await;
    }
    result
}

#[cfg(test)]
#[path = "project_gate_tests.rs"]
mod tests;
