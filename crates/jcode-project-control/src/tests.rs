use super::*;
use std::fs;

fn project(verify: &str, status: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join(".harness")).unwrap();
    let goal = serde_json::json!({
        "goal": "answer must be 42",
        "verify": verify,
        "verify_timeout_seconds": 20,
        "status": status,
        "set_by": "user",
    });
    fs::write(dir.path().join(".harness/goal.json"), goal.to_string()).unwrap();
    dir
}

fn goal_status(dir: &Path) -> String {
    let text = fs::read_to_string(dir.join(".harness/goal.json")).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    value["status"].as_str().unwrap().to_string()
}

fn log_lines(dir: &Path) -> Vec<serde_json::Value> {
    fs::read_to_string(dir.join(".harness/verify-log.jsonl"))
        .unwrap_or_default()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn no_goal_file_is_not_applicable() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
}

#[test]
fn paused_and_done_goals_are_not_applicable() {
    for status in ["paused", "done"] {
        // The verify command would fail if it ran; it must not run at all.
        let dir = project("exit 1", status);
        assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
        assert!(log_lines(dir.path()).is_empty());
    }
}

#[test]
fn unreadable_goal_file_is_not_applicable() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join(".harness")).unwrap();
    fs::write(dir.path().join(".harness/goal.json"), "not json").unwrap();
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
}

#[test]
fn goal_is_found_from_a_subdirectory() {
    let dir = project("exit 1", "active");
    let nested = dir.path().join("src/deep");
    fs::create_dir_all(&nested).unwrap();
    assert!(matches!(
        evaluate(&nested, "s1"),
        GateOutcome::Failed { .. }
    ));
}

#[test]
fn passing_verify_marks_the_goal_done_and_logs() {
    let dir = project("echo all good", "active");
    let outcome = evaluate(dir.path(), "s1");
    assert!(matches!(outcome, GateOutcome::Passed { .. }), "{outcome:?}");
    assert_eq!(goal_status(dir.path()), "done");
    let log = log_lines(dir.path());
    assert_eq!(log.len(), 1);
    assert_eq!(log[0]["exit_code"], 0);
    assert_eq!(log[0]["session"], "s1");
    assert!(log[0]["tail"].as_str().unwrap().contains("all good"));
    // Once done, the gate stays out of the way.
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
}

#[test]
fn passing_verify_keeps_other_goal_fields() {
    let dir = project("true", "active");
    evaluate(dir.path(), "s1");
    let text = fs::read_to_string(dir.path().join(".harness/goal.json")).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["goal"], "answer must be 42");
    assert_eq!(value["set_by"], "user");
    assert_eq!(value["verify"], "true");
}

#[test]
fn failing_verify_returns_the_output_to_the_model() {
    let dir = project(
        "echo 'expected 42, got 41'; echo oops >&2; exit 3",
        "active",
    );
    let GateOutcome::Failed {
        message, notice, ..
    } = evaluate(dir.path(), "s1")
    else {
        panic!("expected Failed");
    };
    assert!(message.starts_with(VERIFY_FAILED_PREFIX));
    assert!(message.contains("answer must be 42"));
    assert!(message.contains("expected 42, got 41"));
    assert!(message.contains("oops"), "stderr is included");
    assert!(message.contains("exit code 3"));
    assert!(!notice.is_empty());
    assert_eq!(goal_status(dir.path()), "active");
    assert_eq!(log_lines(dir.path())[0]["exit_code"], 3);
}

#[test]
fn verify_runs_in_the_project_root() {
    let dir = project("test -f marker.txt", "active");
    fs::write(dir.path().join("marker.txt"), "x").unwrap();
    let nested = dir.path().join("sub");
    fs::create_dir_all(&nested).unwrap();
    assert!(matches!(
        evaluate(&nested, "s1"),
        GateOutcome::Passed { .. }
    ));
}

#[test]
fn same_failure_repeated_stalls_instead_of_looping_forever() {
    let dir = project("echo same failure; exit 1", "active");
    for attempt in 1..MAX_SAME_FAILURES {
        assert!(
            matches!(evaluate(dir.path(), "s1"), GateOutcome::Failed { .. }),
            "attempt {attempt} should still push the model"
        );
    }
    let outcome = evaluate(dir.path(), "s1");
    assert!(
        matches!(outcome, GateOutcome::Stalled { .. }),
        "{outcome:?}"
    );
    // Still stalled while nothing changes: no more pushing.
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Stalled { .. }
    ));
    assert_eq!(goal_status(dir.path()), "active");
}

#[test]
fn a_different_failure_counts_as_progress_and_resets_the_stall() {
    let dir = project("cat state.txt; exit 1", "active");
    fs::write(dir.path().join("state.txt"), "3 failed\n").unwrap();
    for _ in 0..MAX_SAME_FAILURES {
        evaluate(dir.path(), "s1");
    }
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Stalled { .. }
    ));
    fs::write(dir.path().join("state.txt"), "2 failed\n").unwrap();
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
}

#[test]
fn timing_noise_does_not_hide_a_repeated_failure() {
    // Test runners print a different duration every run.
    let dir = project(
        "echo \"1 failed, 4 passed in 0.$(date +%N | cut -c1-3)s\"; exit 1",
        "active",
    );
    for _ in 1..MAX_SAME_FAILURES {
        assert!(matches!(
            evaluate(dir.path(), "s1"),
            GateOutcome::Failed { .. }
        ));
    }
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Stalled { .. }
    ));
}

#[test]
fn total_failures_are_capped_even_when_output_keeps_changing() {
    let dir = project("date +%N; exit 1", "active");
    let mut stalled_at = None;
    for attempt in 1..=MAX_TOTAL_FAILURES + 1 {
        if matches!(evaluate(dir.path(), "s1"), GateOutcome::Stalled { .. }) {
            stalled_at = Some(attempt);
            break;
        }
    }
    assert_eq!(stalled_at, Some(MAX_TOTAL_FAILURES));
}

#[test]
fn passing_after_failures_clears_the_failure_state() {
    let dir = project("test -f fixed.txt", "active");
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
    fs::write(dir.path().join("fixed.txt"), "x").unwrap();
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Passed { .. }
    ));
    assert!(!dir.path().join(".harness/gate-state.json").exists());
}

#[test]
fn timeout_is_a_failure_and_kills_the_command() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join(".harness")).unwrap();
    let goal = serde_json::json!({
        "goal": "g", "verify": "sleep 30; touch finished.txt", "verify_timeout_seconds": 1, "status": "active",
    });
    fs::write(dir.path().join(".harness/goal.json"), goal.to_string()).unwrap();
    let started = std::time::Instant::now();
    let GateOutcome::Failed { message, .. } = evaluate(dir.path(), "s1") else {
        panic!("expected Failed");
    };
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    assert!(message.contains("timed out"));
    assert_eq!(log_lines(dir.path())[0]["timed_out"], true);
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(!dir.path().join("finished.txt").exists());
}

#[test]
fn long_output_is_cut_to_the_end() {
    let dir = project("seq 1 5000; echo THE-END; exit 1", "active");
    let GateOutcome::Failed { message, .. } = evaluate(dir.path(), "s1") else {
        panic!("expected Failed");
    };
    assert!(message.contains("THE-END"));
    assert!(!message.contains("\n100\n"), "early lines are dropped");
    assert!(message.len() < 8000);
}

#[test]
fn missing_verify_command_is_not_applicable() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join(".harness")).unwrap();
    fs::write(
        dir.path().join(".harness/goal.json"),
        r#"{"goal": "g", "status": "active"}"#,
    )
    .unwrap();
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
}

#[test]
fn fingerprint_ignores_durations_but_not_counts() {
    assert_eq!(
        fingerprint(Some(1), "2 failed in 0.12s"),
        fingerprint(Some(1), "2 failed in 3.40s")
    );
    assert_eq!(
        fingerprint(Some(1), "ran 5 tests in 1.5 seconds"),
        fingerprint(Some(1), "ran 5 tests in 0.2 seconds")
    );
    assert_ne!(
        fingerprint(Some(1), "2 failed in 0.12s"),
        fingerprint(Some(1), "1 failed in 0.12s")
    );
    assert_ne!(fingerprint(Some(1), "x"), fingerprint(Some(2), "x"));
}

#[test]
fn utc_timestamp_format() {
    assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
    assert_eq!(format_utc(1_796_136_053), "2026-12-01T14:40:53Z");
}

#[test]
fn goal_this_session_set_in_another_project_is_found_through_the_registry() {
    // The session lives in one folder, but its agent ran `goal set` in another.
    let session_dir = tempfile::tempdir().unwrap();
    let dir = project("exit 1", "active");
    let goal_file = dir.path().join(".harness/goal.json");
    let mut goal: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&goal_file).unwrap()).unwrap();
    goal["set_by"] = serde_json::json!("agent session=s1");
    fs::write(&goal_file, goal.to_string()).unwrap();
    let registry = session_dir.path().join("roots");
    fs::write(
        &registry,
        format!("/nonexistent\n{}\n", dir.path().display()),
    )
    .unwrap();
    let cancel = AtomicBool::new(false);

    let mine = evaluate_in(session_dir.path(), "s1", &cancel, Some(&registry), &|_| {});
    assert!(matches!(mine, GateOutcome::Failed { .. }), "{mine:?}");
    // Another session in that same folder is not bound by it.
    let other = evaluate_in(session_dir.path(), "s2", &cancel, Some(&registry), &|_| {});
    assert_eq!(other, GateOutcome::NotApplicable);
}

#[test]
fn a_user_set_goal_elsewhere_does_not_bind_unrelated_sessions() {
    let session_dir = tempfile::tempdir().unwrap();
    let dir = project("exit 1", "active"); // set_by = user
    let registry = session_dir.path().join("roots");
    fs::write(&registry, format!("{}\n", dir.path().display())).unwrap();
    let outcome = evaluate_in(
        session_dir.path(),
        "s1",
        &AtomicBool::new(false),
        Some(&registry),
        &|_| {},
    );
    assert_eq!(outcome, GateOutcome::NotApplicable);
}

#[test]
fn nearest_goal_file_decides_even_when_paused() {
    // A paused goal in the session's own project must not fall through to
    // some other project's goal.
    let outer = project("exit 1", "active");
    let inner = outer.path().join("inner");
    fs::create_dir_all(inner.join(".harness")).unwrap();
    fs::write(
        inner.join(".harness/goal.json"),
        r#"{"goal": "g", "verify": "exit 1", "status": "paused"}"#,
    )
    .unwrap();
    assert_eq!(evaluate(&inner, "s1"), GateOutcome::NotApplicable);
}

#[test]
fn user_turn_resets_failure_counts() {
    let dir = project("echo same failure; exit 1", "active");
    for _ in 0..MAX_SAME_FAILURES {
        evaluate(dir.path(), "s1");
    }
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Stalled { .. }
    ));
    note_user_turn(dir.path(), "s1");
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
}

#[test]
fn cancel_stops_the_command_and_changes_nothing() {
    let dir = project("sleep 30; touch finished.txt", "active");
    let cancel = std::sync::Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(200));
        flag.store(true, Ordering::Relaxed);
    });
    let started = std::time::Instant::now();
    let outcome = evaluate_with_cancel(dir.path(), "s1", &cancel);
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    assert_eq!(outcome, GateOutcome::NotApplicable);
    assert!(log_lines(dir.path()).is_empty());
    assert!(!dir.path().join(".harness/gate-state.json").exists());
    assert_eq!(goal_status(dir.path()), "active");
}

#[test]
fn stalled_notice_tells_the_user_what_to_do() {
    let dir = project("echo same failure; exit 1", "active");
    let mut last = GateOutcome::NotApplicable;
    for _ in 0..MAX_SAME_FAILURES {
        last = evaluate(dir.path(), "s1");
    }
    let GateOutcome::Stalled { notice } = last else {
        panic!("expected Stalled");
    };
    assert!(notice.contains("same failure"));
    assert!(notice.contains("answer must be 42"));
    assert!(notice.contains("goal pause"));
    assert_eq!(log_lines(dir.path()).last().unwrap()["outcome"], "stalled");
}

// ---------- Independent evaluation after the verify command passes ----------

fn project_with(extra: serde_json::Value) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join(".harness")).unwrap();
    let mut goal = serde_json::json!({
        "goal": "answer must be 42",
        "verify": "echo verify ok",
        "verify_timeout_seconds": 20,
        "status": "active",
        "set_by": "user",
    });
    for (key, value) in extra.as_object().unwrap() {
        goal[key] = value.clone();
    }
    fs::write(dir.path().join(".harness/goal.json"), goal.to_string()).unwrap();
    dir
}

#[test]
fn accepted_evaluation_marks_the_goal_done() {
    let dir = project_with(serde_json::json!({"evaluate": "echo looks right"}));
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::Passed { notice } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(notice.contains("evaluation"), "{notice}");
    assert_eq!(goal_status(dir.path()), "done");
    let log = log_lines(dir.path());
    assert_eq!(log.len(), 2);
    assert_eq!(log[0]["stage"], "verify");
    assert_eq!(log[0]["outcome"], "passed");
    assert_eq!(log[1]["stage"], "evaluate");
    assert_eq!(log[1]["outcome"], "accepted");
}

#[test]
fn rejected_evaluation_keeps_the_goal_open_and_tells_the_model_why() {
    let dir = project_with(
        serde_json::json!({"evaluate": "echo 'R1 not met: report.md is missing'; exit 1"}),
    );
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::Failed {
        message, notice, ..
    } = &outcome
    else {
        panic!("{outcome:?}");
    };
    assert!(message.starts_with(EVALUATION_FAILED_PREFIX), "{message}");
    assert!(message.contains("R1 not met: report.md is missing"));
    assert!(message.contains("answer must be 42"));
    assert!(notice.contains("evaluation"), "{notice}");
    assert_eq!(goal_status(dir.path()), "active");
    assert_eq!(log_lines(dir.path())[1]["outcome"], "rejected");
}

#[test]
fn evaluation_does_not_run_while_verify_fails() {
    let dir = project_with(serde_json::json!({"verify": "exit 1", "evaluate": "touch evaluated"}));
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::Failed { message, .. } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(message.starts_with(VERIFY_FAILED_PREFIX));
    assert!(!dir.path().join("evaluated").exists());
}

#[test]
fn repeated_rejections_stop_and_hand_over_to_the_user() {
    let dir = project_with(serde_json::json!({"evaluate": "echo not good enough; exit 1"}));
    for _ in 1..MAX_EVALUATION_REJECTIONS {
        assert!(matches!(
            evaluate(dir.path(), "s1"),
            GateOutcome::Failed { .. }
        ));
    }
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::Stalled { notice } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(notice.contains("evaluat"), "{notice}");
    assert!(notice.contains("not good enough"));
    assert_eq!(goal_status(dir.path()), "active");
}

#[test]
fn user_turn_resets_the_rejection_count() {
    let dir = project_with(serde_json::json!({"evaluate": "echo no; exit 1"}));
    for _ in 1..MAX_EVALUATION_REJECTIONS {
        evaluate(dir.path(), "s1");
    }
    note_user_turn(dir.path(), "s1");
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
}

#[test]
fn evaluator_that_cannot_run_stops_without_marking_done() {
    // Exit codes other than 0 (accept) and 1 (reject) mean "could not evaluate".
    let dir = project_with(serde_json::json!({"evaluate": "echo not logged in; exit 2"}));
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::Stalled { notice } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(notice.contains("could not"), "{notice}");
    assert!(notice.contains("not logged in"));
    assert_eq!(goal_status(dir.path()), "active");
    assert_eq!(log_lines(dir.path())[1]["outcome"], "unavailable");
}

#[test]
fn evaluation_timeout_counts_as_unavailable() {
    let dir =
        project_with(serde_json::json!({"evaluate": "sleep 30", "evaluate_timeout_seconds": 1}));
    let started = Instant::now();
    let outcome = evaluate(dir.path(), "s1");
    assert!(
        matches!(outcome, GateOutcome::Stalled { .. }),
        "{outcome:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(goal_status(dir.path()), "active");
}

#[test]
fn cancel_during_evaluation_changes_nothing() {
    let dir = project_with(serde_json::json!({"evaluate": "sleep 30"}));
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(400));
        flag.store(true, Ordering::Relaxed);
    });
    let started = Instant::now();
    let outcome = evaluate_with_cancel(dir.path(), "s1", &cancel);
    stopper.join().unwrap();
    assert_eq!(outcome, GateOutcome::NotApplicable);
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(goal_status(dir.path()), "active");
}

#[test]
fn progress_is_reported_before_the_evaluation_starts() {
    let dir = project_with(serde_json::json!({"evaluate": "echo fine"}));
    let seen = Mutex::new(Vec::new());
    let outcome = evaluate_with_progress(dir.path(), "s1", &AtomicBool::new(false), &|text| {
        seen.lock().unwrap().push(text)
    });
    assert!(matches!(outcome, GateOutcome::Passed { .. }));
    let seen = seen.into_inner().unwrap();
    // First the verify run is announced (only when it really runs), then the evaluation.
    assert_eq!(seen.len(), 2, "{seen:?}");
    assert!(seen[0].contains("Checking the project goal"), "{seen:?}");
    assert!(seen[1].contains("independent evaluation"), "{seen:?}");
}

#[test]
fn commands_run_as_the_harness_not_as_an_agent_session() {
    // The harness tools refuse user-only actions when this variable is set, and the
    // evaluator must not look like the working agent.
    let dir = project_with(serde_json::json!({
        "verify": "test -z \"${JCODE_SESSION_ID:-}\"",
        "evaluate": "test -z \"${JCODE_SESSION_ID:-}\" && test \"$JCODE_GOAL_EVALUATE\" = 1",
    }));
    let outcome = evaluate(dir.path(), "s1");
    assert!(matches!(outcome, GateOutcome::Passed { .. }), "{outcome:?}");
}

#[test]
fn search_path_includes_the_users_local_bin() {
    let path = search_path(Some("/home/me".into()), Some("/usr/bin:/bin".into())).unwrap();
    assert_eq!(path.to_str().unwrap(), "/usr/bin:/bin:/home/me/.local/bin");
    let same = search_path(
        Some("/home/me".into()),
        Some("/home/me/.local/bin:/bin".into()),
    )
    .unwrap();
    assert_eq!(same.to_str().unwrap(), "/home/me/.local/bin:/bin");
}

// ---------- Keeping the goal and the requirements in front of the model ----------

#[test]
fn requirements_are_repeated_in_failure_messages() {
    let dir = project_with(serde_json::json!({
        "verify": "exit 1",
        "requirements": [
            {"id": "R1", "text": "write report.md"},
            {"id": "R2", "text": "use every item of answers.json"},
        ],
    }));
    let GateOutcome::Failed { message, .. } = evaluate(dir.path(), "s1") else {
        panic!("expected a failure");
    };
    assert!(message.contains("R1: write report.md"), "{message}");
    assert!(message.contains("R2: use every item of answers.json"));
}

#[test]
fn repeated_identical_failure_asks_for_a_different_approach() {
    let dir = project_with(serde_json::json!({"verify": "echo same error; exit 1"}));
    for round in 1..MAX_SAME_FAILURES {
        let GateOutcome::Failed { message, .. } = evaluate(dir.path(), "s1") else {
            panic!("expected a failure in round {round}");
        };
        assert_eq!(
            message.contains("different approach"),
            round >= CHANGE_APPROACH_AFTER,
            "round {round}: {message}"
        );
    }
}

// ---------- Waiting before retrying a turn that ended in an error ----------

#[test]
fn error_retry_waits_grow_and_end_within_six_hours() {
    let delays: Vec<u64> = (0..)
        .map_while(error_retry_delay)
        .map(|d| d.as_secs())
        .collect();
    assert_eq!(&delays[..6], &[60, 120, 300, 600, 1200, 1800]);
    assert!(delays.windows(2).all(|pair| pair[0] <= pair[1]));
    let total: u64 = delays.iter().sum();
    assert!(total <= 6 * 3600, "{total}");
    assert!(total >= 5 * 3600, "{total}");
}

// ---------- One line about the goal for the screen ----------

#[test]
fn no_goal_means_nothing_to_show() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(goal_display(dir.path()), None);
}

#[test]
fn open_goal_is_shown_with_its_requirement_count() {
    let dir = project_with(serde_json::json!({
        "verify": "exit 1",
        "requirements": [{"id": "R1", "text": "a"}, {"id": "R2", "text": "b"}],
    }));
    let nested = dir.path().join("src");
    fs::create_dir_all(&nested).unwrap();
    let shown = goal_display(&nested).unwrap();
    assert_eq!(shown.state, GoalState::Active);
    assert!(shown.text.contains("answer must be 42"), "{}", shown.text);
    assert!(shown.text.contains("2 requirements"), "{}", shown.text);
    assert!(!shown.text.contains("failed"), "{}", shown.text);
}

#[test]
fn failed_checks_are_counted_on_screen() {
    let dir = project("echo nope; exit 1", "active");
    evaluate(dir.path(), "s1");
    evaluate(dir.path(), "s1");
    let shown = goal_display(dir.path()).unwrap();
    assert_eq!(shown.state, GoalState::Active);
    assert!(shown.text.contains("check failed ×2"), "{}", shown.text);
}

#[test]
fn a_stopped_gate_is_shown_until_the_user_speaks() {
    let dir = project("echo nope; exit 1", "active");
    for _ in 0..MAX_SAME_FAILURES {
        evaluate(dir.path(), "s1");
    }
    let shown = goal_display(dir.path()).unwrap();
    assert_eq!(shown.state, GoalState::Stopped);
    assert!(shown.text.contains("needs you"), "{}", shown.text);
    note_user_turn(dir.path(), "s1");
    assert_eq!(goal_display(dir.path()).unwrap().state, GoalState::Active);
}

#[test]
fn evaluator_rejections_and_outages_are_shown() {
    let dir = project_with(serde_json::json!({"evaluate": "exit 1"}));
    evaluate(dir.path(), "s1");
    let shown = goal_display(dir.path()).unwrap();
    assert_eq!(shown.state, GoalState::Active);
    assert!(
        shown.text.contains("evaluator rejected ×1"),
        "{}",
        shown.text
    );

    let dir = project_with(serde_json::json!({"evaluate": "exit 2"}));
    evaluate(dir.path(), "s1");
    assert_eq!(goal_display(dir.path()).unwrap().state, GoalState::Stopped);
}

#[test]
fn paused_and_recently_done_goals_are_shown_old_done_goals_are_not() {
    let dir = project("true", "paused");
    assert_eq!(goal_display(dir.path()).unwrap().state, GoalState::Paused);

    let dir = project("true", "active");
    evaluate(dir.path(), "s1");
    assert_eq!(goal_display(dir.path()).unwrap().state, GoalState::Done);
    let file = fs::File::options()
        .write(true)
        .open(dir.path().join(".harness/goal.json"))
        .unwrap();
    file.set_modified(SystemTime::now() - Duration::from_secs(2 * 3600))
        .unwrap();
    assert_eq!(goal_display(dir.path()), None);
}

#[test]
fn long_goal_text_is_cut_for_the_screen() {
    let dir = project_with(serde_json::json!({"goal": "word ".repeat(60)}));
    let shown = goal_display(dir.path()).unwrap();
    assert!(shown.text.chars().count() < 90, "{}", shown.text);
}

fn waiting_record(dir: &Path) -> Option<serde_json::Value> {
    let text = fs::read_to_string(dir.join(".harness/gate-waiting.json")).ok()?;
    serde_json::from_str(&text).ok()
}

#[test]
fn a_postponed_check_is_recorded_and_shown_until_the_check_runs() {
    let dir = project("test -f fixed.txt", "active");
    assert!(waiting_record(dir.path()).is_none());

    note_waiting(dir.path(), "s1", &["task-1".to_string()]);

    let record = waiting_record(dir.path()).expect("the wait is on disk");
    assert_eq!(record["waiting_on"], serde_json::json!(["task-1"]));
    assert_eq!(record["session"], "s1");
    let since = record["since"].as_str().unwrap().to_string();
    assert!(since.ends_with('Z'), "{since}");
    let shown = goal_display(dir.path()).unwrap();
    assert_eq!(shown.state, GoalState::Active);
    assert!(
        shown.text.contains("waiting for background work"),
        "{}",
        shown.text
    );

    // Noting the same wait again keeps the time it began.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    note_waiting(dir.path(), "s1", &["task-1".to_string()]);
    assert_eq!(waiting_record(dir.path()).unwrap()["since"], since.as_str());

    // The next real check ends the wait, whatever its result.
    evaluate(dir.path(), "s1");
    assert!(waiting_record(dir.path()).is_none());
    assert!(
        !goal_display(dir.path())
            .unwrap()
            .text
            .contains("waiting for background work")
    );
}

#[test]
fn a_wait_is_not_recorded_without_an_active_goal() {
    let dir = project("true", "paused");
    note_waiting(dir.path(), "s1", &["task-1".to_string()]);
    assert!(waiting_record(dir.path()).is_none());
}

#[test]
fn a_goal_that_is_one_step_of_a_plan_shows_which_step() {
    let dir = project_with(serde_json::json!({"label": "T2 2/5", "evaluate": null}));
    let shown = goal_display(dir.path()).unwrap();
    assert!(shown.text.starts_with("goal [T2 2/5]: "), "{}", shown.text);

    evaluate(dir.path(), "s1");
    let shown = goal_display(dir.path()).unwrap();
    assert_eq!(shown.state, GoalState::Done);
    assert!(
        shown.text.starts_with("goal done [T2 2/5]: "),
        "{}",
        shown.text
    );
}

// ---------- unchanged work tree, outside causes, weak verify command ----------

fn git(dir: &Path, args: &[&str]) {
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_AUTHOR_NAME", "t")
        .env("GIT_AUTHOR_EMAIL", "t@t")
        .env("GIT_COMMITTER_NAME", "t")
        .env("GIT_COMMITTER_EMAIL", "t@t")
        .output()
        .unwrap();
    assert!(status.status.success(), "git {args:?}: {status:?}");
}

/// A git project with one committed file and the goal in `.harness/` (not committed).
fn git_project(extra: serde_json::Value) -> tempfile::TempDir {
    let dir = project_with(extra);
    git(dir.path(), &["init", "-q"]);
    fs::write(dir.path().join("code.txt"), "v1").unwrap();
    git(dir.path(), &["add", "code.txt"]);
    git(dir.path(), &["commit", "-qm", "first"]);
    dir
}

#[test]
fn an_unchanged_work_tree_is_not_checked_again() {
    let dir = git_project(serde_json::json!({"verify": "exit 1", "evaluate": null}));
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
    // Nothing changed (the gate's own files in .harness/ do not count): no second run.
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
    assert_eq!(log_lines(dir.path()).len(), 1);
    // An edit to a tracked file, and a new untracked file, each count as a change.
    fs::write(dir.path().join("code.txt"), "v2").unwrap();
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
    fs::write(dir.path().join("new.txt"), "x").unwrap();
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
    assert_eq!(log_lines(dir.path()).len(), 3);
}

#[test]
fn the_user_speaking_allows_one_more_run_on_the_same_tree() {
    let dir = git_project(serde_json::json!({"verify": "exit 1", "evaluate": null}));
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
    note_user_turn(dir.path(), "s1");
    assert!(matches!(
        evaluate(dir.path(), "s1"),
        GateOutcome::Failed { .. }
    ));
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
    assert_eq!(log_lines(dir.path()).len(), 2);
}

#[test]
fn worktree_fingerprint_is_none_outside_git() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(worktree_fingerprint(dir.path()), None);
}

#[test]
fn an_outside_cause_goes_to_the_user_once_and_never_to_the_model() {
    let dir = git_project(
        serde_json::json!({"verify": "echo 'valley login needed'; exit 75", "evaluate": null}),
    );
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::NeedsUser { notice, alert } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(*alert);
    assert!(notice.contains("valley login needed"), "{notice}");
    assert_eq!(log_lines(dir.path())[0]["outcome"], "external");
    // Same tree: not run again.
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
    // The user spoke: one more run. Same cause: shown, but not sent again.
    note_user_turn(dir.path(), "s1");
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::NeedsUser { alert, .. } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(!*alert);
    assert_eq!(goal_status(dir.path()), "active");
}

#[test]
fn a_weak_verify_command_is_sent_to_the_user_at_the_first_rejection() {
    let dir = project_with(serde_json::json!({
        "evaluate": "echo 'blocker: the verify command passes without testing R3'; exit 3"
    }));
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::Failed { message, alert, .. } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(message.starts_with(EVALUATION_FAILED_PREFIX), "{message}");
    assert!(message.contains("only the user"), "{message}");
    let alert = alert
        .as_deref()
        .expect("the user is told at the first rejection");
    assert!(alert.contains("without testing R3"), "{alert}");
    assert_eq!(log_lines(dir.path())[1]["outcome"], "verify_inadequate");
    // Same verify command: the user is not told again.
    let outcome = evaluate(dir.path(), "s1");
    let GateOutcome::Failed { alert, .. } = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(alert.is_none());
}

#[test]
fn a_draft_goal_is_not_checked_and_asks_for_approval_on_screen() {
    let dir = project("exit 1", "draft");
    assert_eq!(evaluate(dir.path(), "s1"), GateOutcome::NotApplicable);
    let shown = goal_display(dir.path()).unwrap();
    assert_eq!(shown.state, GoalState::Stopped);
    assert!(
        shown.text.contains("jcode-harness goal approve"),
        "{}",
        shown.text
    );
}

/// After the user speaks the failure counts reset, but the status line still
/// says the last check failed: a question turn pushes nothing to the model, so
/// this line is where the user sees that the work is still broken.
#[test]
fn a_failed_check_stays_on_screen_after_the_user_speaks() {
    let dir = project("echo nope; exit 1", "active");
    evaluate(dir.path(), "s1");
    note_user_turn(dir.path(), "s1");
    let shown = goal_display(dir.path()).unwrap();
    assert!(shown.text.contains("last check failed"), "{}", shown.text);
}
