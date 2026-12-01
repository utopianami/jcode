use super::*;

#[test]
fn project_goal_gets_its_own_notification_line() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join(".harness")).unwrap();
    std::fs::write(
        dir.path().join(".harness/goal.json"),
        r#"{"goal": "accuracy over 95%", "verify": "true", "status": "active"}"#,
    )
    .unwrap();
    let state = TestState {
        working_dir: dir.path().to_str().map(str::to_string),
        ..Default::default()
    };

    // The goal alone is reason enough to show the line, with nothing else going on.
    assert_eq!(input_ui::notification_height(&state, 80), 1);
    let text: String = input_ui::build_notification_spans(&state)
        .iter()
        .map(|span| span.content.as_ref())
        .collect();
    assert!(text.contains("goal: accuracy over 95%"), "{text}");
}
