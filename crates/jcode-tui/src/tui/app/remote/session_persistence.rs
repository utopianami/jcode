use super::*;

pub(super) fn persist_replay_display_message(
    app: &mut App,
    role: &str,
    title: Option<String>,
    content: &str,
) {
    if app.is_remote {
        // In remote mode, the server owns authoritative session history. Persisting the
        // client's stale shadow copy can roll back newer turns after reconnect/reload.
        return;
    }
    app.session
        .record_replay_display_message(role.to_string(), title, content.to_string());
    let _ = app.session.save();
}

pub(super) fn persist_swarm_status_snapshot(app: &mut App) {
    if app.is_remote {
        // Avoid clobbering the server-owned session file from a remote client's shadow copy.
        return;
    }
    app.session
        .record_swarm_status_event(app.remote_swarm_members.clone());
    let _ = app.session.save();
}

pub(super) fn persist_swarm_plan_snapshot(
    app: &mut App,
    swarm_id: String,
    version: u64,
    items: Vec<crate::plan::PlanItem>,
    participants: Vec<String>,
    reason: Option<String>,
) {
    if app.is_remote {
        // Avoid clobbering the server-owned session file from a remote client's shadow copy.
        return;
    }
    app.session
        .record_swarm_plan_event(swarm_id, version, items, participants, reason);
    let _ = app.session.save();
}

pub(super) fn persist_remote_session_metadata<F>(app: &mut App, update: F) -> Result<()>
where
    F: FnOnce(&mut crate::session::Session),
{
    if crate::tui::is_ssh_remote() {
        anyhow::bail!("Session metadata belongs to the SSH server; local persistence is disabled");
    }
    let session_id = app
        .remote_session_id
        .as_deref()
        .or(app.resume_session_id.as_deref())
        .unwrap_or(app.session.id.as_str());
    let mut session = crate::session::Session::load(session_id)?;
    update(&mut session);
    session.save()?;
    app.session = session;
    app.reapply_subscribed_working_dir();
    Ok(())
}

/// The folder the server binds a session to when this client subscribes with
/// `reported`. Mirrors the server rule (`effective_subscribe_working_dir`,
/// issue #481): a reported home folder does not replace another folder.
pub(in crate::tui::app) fn subscribed_working_dir(
    current: Option<&str>,
    reported: Option<&str>,
    home: Option<&std::path::Path>,
) -> Option<String> {
    let current = current.map(str::trim).filter(|dir| !dir.is_empty());
    let Some(reported) = reported.map(str::trim).filter(|dir| !dir.is_empty()) else {
        return current.map(str::to_string);
    };
    if let (Some(current), Some(home)) = (current, home)
        && std::path::Path::new(reported) == home
        && std::path::Path::new(current) != home
    {
        return Some(current.to_string());
    }
    Some(reported.to_string())
}

impl App {
    /// Take the folder the server binds this session to on subscribe. A resumed
    /// session is loaded from disk first, and that copy can name the folder it
    /// was created in (palmtree: created in seesaw, resumed from dotfiles/jcode),
    /// so the goal line showed another project's goal.
    pub(in crate::tui::app) fn adopt_subscribe_working_dir(
        &mut self,
        remote_working_dir: Option<&str>,
    ) {
        if crate::tui::is_ssh_remote() {
            // `run_remote` already uses the remote folder; the laptop cwd is unrelated.
            return;
        }
        let (reported, _selfdev) = crate::tui::subscribe_metadata(remote_working_dir);
        let dir = subscribed_working_dir(
            self.session.working_dir.as_deref(),
            reported.as_deref(),
            dirs::home_dir().as_deref(),
        );
        self.session.working_dir = dir.clone();
        self.subscribed_working_dir = dir.map(|dir| (self.session.id.clone(), dir));
    }

    /// After the session is reloaded from disk, keep the subscribed folder: the
    /// file can still hold the old one until the server saves the new binding.
    pub(in crate::tui::app) fn reapply_subscribed_working_dir(&mut self) {
        // Only for the session it was subscribed for: a session switched to later
        // keeps its own folder on the server.
        if let Some((session_id, dir)) = &self.subscribed_working_dir
            && *session_id == self.session.id
        {
            self.session.working_dir = Some(dir.clone());
        }
    }
}

pub(super) fn reload_marker_active() -> bool {
    crate::server::reload_marker_active(RELOAD_MARKER_MAX_AGE)
}
