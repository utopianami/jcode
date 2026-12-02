//! The project goal on the notification line.
//!
//! When the session's folder belongs to a project with a goal (see the
//! `jcode-project-control` crate), one short item says what the goal is and how
//! its checks are going, so it stays in view through a long session.

use jcode_project_control::{GoalDisplay, GoalState};
use ratatui::style::{Color, Style};
use ratatui::text::Span;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The goal files are read at most this often, not on every frame.
const REFRESH: Duration = Duration::from_secs(2);

struct Cached {
    dir: String,
    read_at: Instant,
    shown: Option<GoalDisplay>,
}

static CACHE: Mutex<Option<Cached>> = Mutex::new(None);

fn goal_for(working_dir: &str) -> Option<GoalDisplay> {
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(cached) = cache.as_ref()
        && cached.dir == working_dir
        && cached.read_at.elapsed() < REFRESH
    {
        return cached.shown.clone();
    }
    let shown = jcode_project_control::goal_display(Path::new(working_dir));
    *cache = Some(Cached {
        dir: working_dir.to_string(),
        read_at: Instant::now(),
        shown: shown.clone(),
    });
    shown
}

/// The notification-line item for the goal of the project `working_dir` is in.
pub(crate) fn goal_span(working_dir: Option<&str>) -> Option<Span<'static>> {
    let shown = goal_for(working_dir?)?;
    let (mark, color) = match shown.state {
        GoalState::Active => ("◎", Color::Rgb(140, 180, 255)),
        GoalState::Stopped => ("■", Color::Rgb(255, 110, 110)),
        GoalState::Paused => ("‖", Color::Rgb(150, 150, 150)),
        GoalState::Done => ("✓", Color::Rgb(120, 220, 140)),
    };
    Some(Span::styled(
        format!("{mark} {}", shown.text),
        Style::default().fg(color),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(status: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".harness")).unwrap();
        std::fs::write(
            dir.path().join(".harness/goal.json"),
            format!(r#"{{"goal": "accuracy over 95%", "verify": "true", "status": "{status}"}}"#),
        )
        .unwrap();
        dir
    }

    #[test]
    fn open_goal_is_on_the_notification_line() {
        let dir = project("active");
        let span = goal_span(dir.path().to_str()).unwrap();
        assert_eq!(span.content, "◎ goal: accuracy over 95%");
    }

    #[test]
    fn finished_goal_is_marked_done() {
        let dir = project("done");
        let span = goal_span(dir.path().to_str()).unwrap();
        assert_eq!(span.content, "✓ goal done: accuracy over 95%");
    }

    #[test]
    fn nothing_is_shown_without_a_goal_or_a_folder() {
        let dir = tempfile::tempdir().unwrap();
        assert!(goal_span(dir.path().to_str()).is_none());
        assert!(goal_span(None).is_none());
    }
}
