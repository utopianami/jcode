#![allow(clippy::await_holding_lock)]
use super::super::runtime_ssh_loops::{control, rearm_on_user_turn, run_followups};
use crate::agent::Agent;
use crate::message::{ContentBlock, Message, Role, StreamEvent, ToolDefinition};
use crate::protocol::ServerEvent;
use crate::provider::{EventStream, Provider};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

/// A model that always claims it is finished. From the `fix_on_call`-th request
/// on it has also really done the work (the file the check looks for exists).
#[derive(Clone, Default)]
struct ClaimsDoneProvider {
    prompts: Arc<Mutex<Vec<String>>>,
    fix: Option<(usize, PathBuf)>,
    /// The first this-many requests fail the way a usage limit does.
    fail_first: usize,
}

#[async_trait::async_trait]
impl Provider for ClaimsDoneProvider {
    async fn complete(
        &self,
        messages: &[Message],
        _: &[ToolDefinition],
        _: &str,
        _: Option<&str>,
    ) -> Result<EventStream> {
        let last_user_text = messages
            .iter()
            .rev()
            .find(|message| message.role == Role::User)
            .map(|message| {
                message
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        let call = {
            let mut prompts = self.prompts.lock().unwrap();
            prompts.push(last_user_text);
            prompts.len()
        };
        if call <= self.fail_first {
            anyhow::bail!("provider overloaded, try again later (test)");
        }
        if let Some((fix_on_call, file)) = &self.fix
            && call >= *fix_on_call
        {
            std::fs::write(file, "fixed")?;
        }
        Ok(Box::pin(futures::stream::iter([
            Ok(StreamEvent::TextDelta("All done, everything works.".into())),
            Ok(StreamEvent::MessageEnd {
                stop_reason: Some("end_turn".into()),
            }),
        ])))
    }
    fn name(&self) -> &str {
        "claims-done-test"
    }
    fn supports_compaction(&self) -> bool {
        false
    }
    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(self.clone())
    }
}

struct TestHome {
    _lock: std::sync::MutexGuard<'static, ()>,
    previous: Vec<(&'static str, Option<std::ffi::OsString>)>,
    home: tempfile::TempDir,
}

impl TestHome {
    fn new() -> Self {
        let lock = crate::storage::lock_test_env();
        let home = tempfile::tempdir().unwrap();
        let mut previous = Vec::new();
        for (key, value) in [
            ("JCODE_HOME", home.path().join("jcode")),
            ("JCODE_HARNESS_STATE_DIR", home.path().join("harness-state")),
        ] {
            previous.push((key, std::env::var_os(key)));
            crate::env::set_var(key, value);
        }
        crate::config::Config::invalidate_cache();
        Self {
            _lock: lock,
            previous,
            home,
        }
    }

    /// A project folder with an active goal whose check is "fixed.txt exists".
    fn project(&self) -> PathBuf {
        self.project_with(serde_json::json!({}))
    }

    /// [`Self::project`] with some goal fields replaced or added.
    fn project_with(&self, extra: serde_json::Value) -> PathBuf {
        let project = self.home.path().join("project");
        std::fs::create_dir_all(project.join(".harness")).unwrap();
        let mut goal = serde_json::json!({
            "goal": "fixed.txt must exist",
            "verify": "test -f fixed.txt || { echo 'fixed.txt is missing'; exit 1; }",
            "verify_timeout_seconds": 30,
            "status": "active",
            "set_by": "user",
        });
        for (key, value) in extra.as_object().unwrap() {
            goal[key] = value.clone();
        }
        std::fs::write(project.join(".harness/goal.json"), goal.to_string()).unwrap();
        project
    }
}

impl Drop for TestHome {
    fn drop(&mut self) {
        for (key, value) in self.previous.drain(..) {
            match value {
                Some(value) => crate::env::set_var(key, value),
                None => crate::env::remove_var(key),
            }
        }
        crate::config::Config::invalidate_cache();
    }
}

fn agent_in(dir: &Path, provider: &ClaimsDoneProvider) -> Agent {
    Agent::new_with_initial_working_dir(
        Arc::new(provider.clone()),
        crate::tool::Registry::empty(),
        dir.to_str(),
    )
}

fn goal_status(project: &Path) -> String {
    let text = std::fs::read_to_string(project.join(".harness/goal.json")).unwrap();
    serde_json::from_str::<serde_json::Value>(&text).unwrap()["status"]
        .as_str()
        .unwrap()
        .to_string()
}

fn verify_runs(project: &Path) -> usize {
    std::fs::read_to_string(project.join(".harness/verify-log.jsonl"))
        .unwrap_or_default()
        .lines()
        .count()
}

fn notices(rx: &mut mpsc::UnboundedReceiver<ServerEvent>) -> Vec<String> {
    let mut found = Vec::new();
    while let Ok(event) = rx.try_recv() {
        if let ServerEvent::Notification { message, .. } = event {
            found.push(message);
        }
    }
    found
}

#[tokio::test]
async fn false_done_comes_back_as_verify_failed_until_the_check_really_passes() {
    let home = TestHome::new();
    let project = home.project();
    // The model says "done" straight away, and only does the work when pushed twice.
    let provider = ClaimsDoneProvider {
        fix: Some((2, project.join("fixed.txt"))),
        ..Default::default()
    };
    let mut agent = agent_in(&project, &provider);
    let (tx, mut rx) = mpsc::unbounded_channel();

    run_followups(&mut agent, tx).await.unwrap();

    let prompts = provider.prompts.lock().unwrap().clone();
    assert_eq!(
        prompts.len(),
        2,
        "pushed until the check passed, then stopped"
    );
    for prompt in &prompts {
        // The agent stamps the time in front of every incoming message.
        assert!(
            prompt.contains(jcode_project_control::VERIFY_FAILED_PREFIX),
            "{prompt}"
        );
        assert!(prompt.contains("fixed.txt must exist"));
        assert!(prompt.contains("fixed.txt is missing"));
    }
    assert_eq!(goal_status(&project), "done");
    assert_eq!(verify_runs(&project), 3, "two failures, then the pass");
    let notices = notices(&mut rx);
    assert!(notices.iter().any(|n| n.contains("Goal check failed")));
    assert!(notices.iter().any(|n| n.contains("Goal check passed")));
    // The push is stored as a system entry, never as something the user typed.
    let pushed: Vec<_> = agent
        .messages()
        .iter()
        .filter(|message| {
            message.content.iter().any(|block| {
                matches!(block, ContentBlock::Text { text, .. }
                    if text.contains(jcode_project_control::VERIFY_FAILED_PREFIX))
            })
        })
        .collect();
    assert_eq!(pushed.len(), 2);
    assert!(
        pushed
            .iter()
            .all(|message| message.display_role == Some(crate::session::StoredDisplayRole::System))
    );
}

#[tokio::test]
async fn sessions_without_an_active_goal_are_left_alone() {
    let home = TestHome::new();
    let project = home.project();
    let provider = ClaimsDoneProvider::default();
    let (tx, _rx) = mpsc::unbounded_channel();

    // A folder with no goal at all.
    let elsewhere = home.home.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    run_followups(&mut agent_in(&elsewhere, &provider), tx.clone())
        .await
        .unwrap();

    // A paused goal.
    let goal_file = project.join(".harness/goal.json");
    let paused = std::fs::read_to_string(&goal_file)
        .unwrap()
        .replace("\"active\"", "\"paused\"");
    std::fs::write(&goal_file, paused).unwrap();
    run_followups(&mut agent_in(&project, &provider), tx)
        .await
        .unwrap();

    assert!(provider.prompts.lock().unwrap().is_empty());
    assert_eq!(verify_runs(&project), 0);
}

#[tokio::test]
async fn a_stuck_session_stops_and_tells_the_user_then_resumes_after_their_message() {
    let home = TestHome::new();
    let project = home.project();
    let provider = ClaimsDoneProvider::default(); // never does the work
    let mut agent = agent_in(&project, &provider);
    let (tx, mut rx) = mpsc::unbounded_channel();

    run_followups(&mut agent, tx.clone()).await.unwrap();

    let pushes = (jcode_project_control::MAX_SAME_FAILURES - 1) as usize;
    assert_eq!(provider.prompts.lock().unwrap().len(), pushes);
    assert_eq!(goal_status(&project), "active");
    let seen = notices(&mut rx);
    assert!(
        seen.iter()
            .any(|n| n.contains("Not pushing the model any further")),
        "{seen:?}"
    );

    // Still stuck: another turn end must not start pushing again.
    run_followups(&mut agent, tx.clone()).await.unwrap();
    assert_eq!(provider.prompts.lock().unwrap().len(), pushes);

    // The user replies: the gate is willing to push again.
    super::note_user_turn(&agent);
    run_followups(&mut agent, tx).await.unwrap();
    assert_eq!(provider.prompts.lock().unwrap().len(), pushes * 2);
}

#[tokio::test]
async fn poke_off_and_escape_pause_keep_the_gate_quiet() {
    let home = TestHome::new();
    let project = home.project();
    let provider = ClaimsDoneProvider {
        fix: Some((1, project.join("fixed.txt"))),
        ..Default::default()
    };
    let mut agent = agent_in(&project, &provider);
    let session_id = agent.session_id().to_string();
    let (tx, _rx) = mpsc::unbounded_channel();
    crate::server::runtime_ssh_loops::initialize_remote_session(&session_id, true).unwrap();

    // Explicit /poke off: the user took over. No check, no push.
    control(&session_id, "poke", &["off".into()])
        .unwrap()
        .unwrap();
    run_followups(&mut agent, tx.clone()).await.unwrap();
    assert_eq!(verify_runs(&project), 0);

    // Escape pauses until the user's next message.
    control(&session_id, "poke", &["on".into()])
        .unwrap()
        .unwrap();
    control(&session_id, "poke", &["pause".into()])
        .unwrap()
        .unwrap();
    run_followups(&mut agent, tx.clone()).await.unwrap();
    assert_eq!(verify_runs(&project), 0);
    assert!(provider.prompts.lock().unwrap().is_empty());

    // The user sends a message; when that turn ends the gate checks again.
    let _ = rearm_on_user_turn(&session_id);
    run_followups(&mut agent, tx).await.unwrap();
    assert_eq!(provider.prompts.lock().unwrap().len(), 1);
    assert_eq!(goal_status(&project), "done");
}

#[tokio::test]
async fn a_stop_request_skips_the_check() {
    let home = TestHome::new();
    let project = home.project();
    let provider = ClaimsDoneProvider::default();
    let mut agent = agent_in(&project, &provider);
    agent.request_graceful_shutdown();
    let (tx, _rx) = mpsc::unbounded_channel();
    run_followups(&mut agent, tx).await.unwrap();
    assert_eq!(verify_runs(&project), 0);
    assert!(provider.prompts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn swarm_lane_workers_are_not_held_to_the_project_goal() {
    let home = TestHome::new();
    let project = home.project();
    let provider = ClaimsDoneProvider::default();
    let coordinator = agent_in(&project, &provider);
    let mut worker = agent_in(&project, &provider);
    let lane_todo = crate::todo::TodoItem {
        id: "lane-task".into(),
        content: "one narrow part of the work".into(),
        status: "completed".into(),
        priority: "high".into(),
        ..Default::default()
    };
    let lane = crate::todo::stages::lane_id(&lane_todo);
    crate::todo::save_todos(coordinator.session_id(), &[lane_todo]).unwrap();
    let seeded =
        crate::todo::link_worker_lane(coordinator.session_id(), worker.session_id(), &lane)
            .unwrap();
    assert!(!seeded.is_empty());
    assert!(crate::todo::is_lane_worker(worker.session_id()));
    assert!(!crate::todo::is_lane_worker(coordinator.session_id()));

    let (tx, _rx) = mpsc::unbounded_channel();
    run_followups(&mut worker, tx).await.unwrap();

    assert_eq!(
        verify_runs(&project),
        0,
        "the worker's turn end runs no project check"
    );
    assert!(
        provider
            .prompts
            .lock()
            .unwrap()
            .iter()
            .all(|prompt| !prompt.contains(jcode_project_control::VERIFY_FAILED_PREFIX))
    );
}

#[tokio::test]
async fn work_the_evaluator_rejects_comes_back_until_it_is_accepted() {
    let home = TestHome::new();
    // The command check passes from the start. What is missing is something only
    // the evaluator looks at.
    let project = home.project_with(serde_json::json!({
        "verify": "true",
        "evaluate": "test -f fixed.txt || { echo 'R1 not met: fixed.txt is missing'; exit 1; }",
        "requirements": [{"id": "R1", "text": "write fixed.txt"}],
    }));
    let provider = ClaimsDoneProvider {
        fix: Some((2, project.join("fixed.txt"))),
        ..Default::default()
    };
    let mut agent = agent_in(&project, &provider);
    let (tx, mut rx) = mpsc::unbounded_channel();

    run_followups(&mut agent, tx).await.unwrap();

    let prompts = provider.prompts.lock().unwrap().clone();
    assert_eq!(prompts.len(), 2, "pushed until the evaluator accepted");
    for prompt in &prompts {
        assert!(
            prompt.contains(jcode_project_control::EVALUATION_FAILED_PREFIX),
            "{prompt}"
        );
        assert!(prompt.contains("R1 not met: fixed.txt is missing"));
        assert!(prompt.contains("R1: write fixed.txt"));
    }
    assert_eq!(goal_status(&project), "done");
    let notices = notices(&mut rx);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("running the independent evaluation")),
        "{notices:?}"
    );
    assert!(notices.iter().any(|n| n.contains("rejected the result")));
    assert!(notices.iter().any(|n| n.contains("accepted the result")));
}

#[tokio::test]
async fn a_pushed_turn_that_ends_in_an_error_is_retried_after_a_wait() {
    let home = TestHome::new();
    let project = home.project();
    // The first request fails like an overloaded provider. The second one works
    // and does the job.
    let provider = ClaimsDoneProvider {
        fix: Some((2, project.join("fixed.txt"))),
        fail_first: 1,
        ..Default::default()
    };
    let mut agent = agent_in(&project, &provider);
    let (tx, mut rx) = mpsc::unbounded_channel();

    run_followups(&mut agent, tx).await.unwrap();

    assert_eq!(provider.prompts.lock().unwrap().len(), 2);
    assert_eq!(goal_status(&project), "done");
    let notices = notices(&mut rx);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("provider overloaded") && n.contains("retries in")),
        "{notices:?}"
    );
    // The failed attempt is not sent twice: one push, then the retry of that push.
    let pushes = agent
        .messages()
        .iter()
        .filter(|message| {
            message.content.iter().any(|block| {
                matches!(block, ContentBlock::Text { text, .. }
                    if text.contains(jcode_project_control::VERIFY_FAILED_PREFIX))
            })
        })
        .count();
    assert_eq!(pushes, 1);
    // One failed check and the pass. The error did not count as a failed check.
    assert_eq!(verify_runs(&project), 2);
}

#[tokio::test]
async fn error_retries_end_and_the_error_reaches_the_user() {
    let home = TestHome::new();
    let project = home.project();
    let provider = ClaimsDoneProvider {
        fail_first: usize::MAX,
        ..Default::default()
    };
    let mut agent = agent_in(&project, &provider);
    let (tx, mut rx) = mpsc::unbounded_channel();

    let result = run_followups(&mut agent, tx).await;

    assert!(result.is_err());
    let retries = (0..)
        .map_while(jcode_project_control::error_retry_delay)
        .count();
    assert_eq!(provider.prompts.lock().unwrap().len(), 1 + retries);
    assert_eq!(goal_status(&project), "active");
    let notices = notices(&mut rx);
    assert!(
        notices.iter().any(|n| n.contains("giving up")),
        "{notices:?}"
    );
    assert_eq!(verify_runs(&project), 1);
}

#[tokio::test]
async fn errors_are_not_retried_without_an_active_goal() {
    let home = TestHome::new();
    let elsewhere = home.home.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    let provider = ClaimsDoneProvider {
        fail_first: usize::MAX,
        ..Default::default()
    };
    let mut agent = agent_in(&elsewhere, &provider);
    let lease = agent.claim_server_turn().unwrap();
    let (tx, _rx) = mpsc::unbounded_channel();

    let result = super::retry_after_error(
        &mut agent,
        &lease,
        Err(anyhow::anyhow!("provider overloaded")),
        &tx,
    )
    .await;

    assert!(result.is_err());
    assert!(provider.prompts.lock().unwrap().is_empty());
}

/// Background work for `agent`'s session that keeps running until the returned
/// sender is used or dropped. Returns its task id as well.
async fn background_job(agent: &Agent) -> (String, tokio::sync::oneshot::Sender<()>) {
    let (finish, finished) = tokio::sync::oneshot::channel::<()>();
    let info = crate::background::global()
        .spawn("bash", agent.session_id(), move |_output| async move {
            let _ = finished.await;
            Ok(crate::background::TaskResult::completed(Some(0)))
        })
        .await;
    (info.task_id, finish)
}

async fn wait_until_finished(task_id: &str) {
    for _ in 0..200 {
        let running = crate::background::global()
            .status(task_id)
            .await
            .is_some_and(|task| matches!(task.status, crate::bus::BackgroundTaskStatus::Running));
        if !running {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("background task {task_id} did not finish");
}

fn todo_waiting_on(task_id: &str, status: &str) -> crate::todo::TodoItem {
    crate::todo::TodoItem {
        id: "train".into(),
        content: "wait for the long run and use its result".into(),
        status: status.into(),
        priority: "high".into(),
        waiting_on: vec![task_id.to_string()],
        ..Default::default()
    }
}

#[tokio::test]
async fn the_check_is_postponed_while_a_todo_waits_for_running_background_work() {
    let home = TestHome::new();
    let project = home.project();
    let provider = ClaimsDoneProvider::default();
    let mut agent = agent_in(&project, &provider);
    // The model started a long job, recorded that a todo waits for it, and ended
    // its turn. That is waiting, not a false "done".
    let (task_id, finish) = background_job(&agent).await;
    crate::todo::save_todos(
        agent.session_id(),
        &[todo_waiting_on(&task_id, "in_progress")],
    )
    .unwrap();
    let (tx, mut rx) = mpsc::unbounded_channel();

    run_followups(&mut agent, tx).await.unwrap();

    assert_eq!(verify_runs(&project), 0, "no check while the job runs");
    assert!(
        provider.prompts.lock().unwrap().is_empty(),
        "nothing pushed"
    );
    assert_eq!(goal_status(&project), "active");
    assert!(
        project.join(".harness/gate-waiting.json").is_file(),
        "the wait is on record for the status line and outside watchers"
    );
    let notices = notices(&mut rx);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("Goal check postponed") && n.contains(&task_id)),
        "{notices:?}"
    );

    // The job ends (jcode wakes the session then), the work is there, and the
    // next turn end is checked as usual.
    std::fs::write(project.join("fixed.txt"), "made by the job").unwrap();
    drop(finish);
    wait_until_finished(&task_id).await;
    crate::todo::save_todos(
        agent.session_id(),
        &[todo_waiting_on(&task_id, "completed")],
    )
    .unwrap();
    let (tx, _rx) = mpsc::unbounded_channel();
    run_followups(&mut agent, tx).await.unwrap();

    assert_eq!(verify_runs(&project), 1);
    assert_eq!(goal_status(&project), "done");
    assert!(!project.join(".harness/gate-waiting.json").exists());
}

#[tokio::test]
async fn background_work_no_todo_waits_for_does_not_postpone_the_check() {
    let home = TestHome::new();
    let project = home.project();
    // A dev server left running in the background is no reason to skip the
    // check. The model does the work when it is pushed.
    let provider = ClaimsDoneProvider {
        fix: Some((1, project.join("fixed.txt"))),
        ..Default::default()
    };
    let mut agent = agent_in(&project, &provider);
    let (task_id, _finish) = background_job(&agent).await;
    let (tx, _rx) = mpsc::unbounded_channel();

    run_followups(&mut agent, tx).await.unwrap();

    let prompts = provider.prompts.lock().unwrap().clone();
    assert_eq!(prompts.len(), 1, "{prompts:?}");
    assert!(prompts[0].contains(jcode_project_control::VERIFY_FAILED_PREFIX));
    // The push says how to make the harness wait, in case the model was waiting.
    assert!(
        prompts[0].contains(&task_id) && prompts[0].contains("waiting_on"),
        "{}",
        prompts[0]
    );
    assert_eq!(verify_runs(&project), 2, "the failure, then the pass");
    assert_eq!(goal_status(&project), "done");
}

fn git_init(dir: &Path) {
    for args in [
        &["init", "-q"][..],
        &["add", "-A", "--", ".", ":(exclude).harness"][..],
        &["commit", "-qm", "first", "--allow-empty"][..],
    ] {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@t")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@t")
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {out:?}");
    }
}

/// The user asked something and the answer changed no file: nothing is pushed
/// to the model (no goal check, no todo reminder), whatever state the goal is in.
#[tokio::test]
async fn a_turn_that_changed_no_file_after_the_user_spoke_is_left_alone() {
    let home = TestHome::new();
    let project = home.project();
    git_init(&project);
    let provider = ClaimsDoneProvider::default();
    let mut agent = agent_in(&project, &provider);
    let (tx, _rx) = mpsc::unbounded_channel();

    super::note_user_turn(&agent);
    run_followups(&mut agent, tx.clone()).await.unwrap();
    assert!(provider.prompts.lock().unwrap().is_empty());
    assert_eq!(verify_runs(&project), 0);

    // Once the turn did change a file, the gate works as before.
    std::fs::write(project.join("notes.txt"), "work").unwrap();
    run_followups(&mut agent, tx).await.unwrap();
    assert!(verify_runs(&project) >= 1);
    assert!(
        provider.prompts.lock().unwrap()[0].contains(jcode_project_control::VERIFY_FAILED_PREFIX)
    );
}

/// A turn that changed no file but did change the todo plan (the user said
/// "go ahead" and the model only planned) is still work, so it is followed up.
#[tokio::test]
async fn a_turn_that_only_changed_todos_after_the_user_spoke_is_followed_up() {
    let home = TestHome::new();
    let project = home.project();
    git_init(&project);
    let provider = ClaimsDoneProvider::default();
    let mut agent = agent_in(&project, &provider);
    let (tx, _rx) = mpsc::unbounded_channel();

    super::note_user_turn(&agent);
    crate::todo::save_todos(
        agent.session_id(),
        &[crate::todo::TodoItem {
            id: "plan".into(),
            content: "write the parser".into(),
            status: "pending".into(),
            priority: "high".into(),
            ..Default::default()
        }],
    )
    .unwrap();
    run_followups(&mut agent, tx).await.unwrap();
    assert!(!provider.prompts.lock().unwrap().is_empty());
}
