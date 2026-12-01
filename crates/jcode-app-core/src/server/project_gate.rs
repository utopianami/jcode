//! Project completion gate, daemon side.
//!
//! While a project has an active goal (`.harness/goal.json`, see the
//! `jcode-project-control` crate), a turn only ends for good once the
//! project's verify command passes. The model saying "done" is not enough.
//!
//! [`push_if_unverified`] is called by the daemon continuation loop at the
//! point where it would otherwise let the session go idle.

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

/// The user sent a message: earlier failure counts no longer say the session is stuck.
pub(super) fn note_user_turn(agent: &Agent) {
    if let Some((session_id, cwd)) = gated_session(agent) {
        jcode_project_control::note_user_turn(&cwd, &session_id);
    }
}

/// Run the project's verify command when the session is about to go idle.
///
/// Returns `true` after a failed check was handed to the model and that turn
/// ran, so the caller should evaluate the turn end again. Returns `false` when
/// the session may stop: no active goal, the check passed, the session is
/// stuck on the same failure, or the user switched continuation off.
pub(super) async fn push_if_unverified(
    agent: &mut Agent,
    lease: &crate::agent::TurnLease,
    event_tx: &mpsc::UnboundedSender<ServerEvent>,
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
    notify(
        event_tx,
        format!(
            "Checking the project goal before stopping: running `{}` in {} (live output: .harness/verify-output.log)",
            goal.verify,
            goal.root.display()
        ),
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(cancel.clone());
    let outcome = {
        let session_id = session_id.clone();
        tokio::task::spawn_blocking(move || {
            jcode_project_control::evaluate_with_cancel(&cwd, &session_id, &cancel)
        })
        .await?
    };
    match outcome {
        GateOutcome::NotApplicable => Ok(false),
        GateOutcome::Passed { notice } => {
            crate::logging::info(&format!("PROJECT_GATE session={session_id} outcome=passed"));
            notify(event_tx, notice);
            Ok(false)
        }
        GateOutcome::Stalled { notice } => {
            crate::logging::info(&format!(
                "PROJECT_GATE session={session_id} outcome=stalled"
            ));
            notify(event_tx, notice);
            Ok(false)
        }
        GateOutcome::Failed { message, notice } => {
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
            super::turn_failover::retry_turn_with_server_failover(
                agent,
                lease,
                result,
                None,
                event_tx.clone(),
            )
            .await?;
            Ok(true)
        }
    }
}

#[cfg(test)]
#[path = "project_gate_tests.rs"]
mod tests;
