use warpui::AppContext;

use crate::context_chips::display_chip::GitLineChanges;
use crate::context_chips::{ContextChipKind, git_line_changes_from_chips};
use crate::terminal::TerminalView;

pub(super) fn normalize_ssh_tab_host(target: &str) -> Option<&str> {
    let host = target.rsplit('@').next()?;
    let host = host
        .strip_prefix('[')
        .and_then(|address| address.strip_suffix(']'))
        .unwrap_or(host);
    (!host.is_empty()
        && host.len() <= 253
        && host.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_' | b':' | b'%')
        }))
    .then_some(host)
}

pub(super) fn tmux_tab_title_parts(title: &str) -> (Option<&str>, Option<&str>) {
    if let Some(remote) = title.strip_prefix("warpl:ssh:") {
        let (host, pane_title) = remote.split_once('|').unwrap_or((remote, ""));
        let app = pane_title
            .strip_prefix("warpl:app:")
            .and_then(program_label);
        (normalize_ssh_tab_host(host), app)
    } else {
        (
            None,
            title.strip_prefix("warpl:tmux:").and_then(program_label),
        )
    }
}

fn program_label(command: &str) -> Option<&str> {
    let program = command.rsplit(['/', '\\']).next()?;
    let program = program.strip_suffix(".exe").unwrap_or(program);
    (!program.is_empty()
        && program.len() <= 48
        && program
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_' | b'+'))
        && !matches!(
            program,
            "sh" | "bash"
                | "zsh"
                | "fish"
                | "dash"
                | "ksh"
                | "tcsh"
                | "csh"
                | "pwsh"
                | "powershell"
                | "cmd"
                | "nu"
                | "ssh"
                | "tmux"
                | "env"
        ))
    .then_some(program)
}

fn host_and_program_title(host: Option<&str>, program: Option<&str>) -> Option<String> {
    match (host, program) {
        (Some(host), Some(program)) => Some(format!("{host} · {program}")),
        (Some(value), None) | (None, Some(value)) => Some(value.to_owned()),
        (None, None) => None,
    }
}

#[cfg(test)]
#[path = "tab_metadata_tests.rs"]
mod tests;

impl TerminalView {
    pub fn active_program_tab_title(&self, app: &AppContext) -> Option<String> {
        if self.is_attached_to_persistent_tmux() {
            return self.persistent_tmux_tab_title();
        }
        let host = self.ssh_tab_host(app);
        let model = self.model.lock();
        let block = model.block_list().active_block();
        let command = block
            .is_active_and_long_running()
            .then(|| block.top_level_command(self.sessions.as_ref(app)))
            .flatten();
        host_and_program_title(host.as_deref(), command.as_deref().and_then(program_label))
    }

    pub(super) fn persistent_tmux_tab_title(&self) -> Option<String> {
        host_and_program_title(
            self.persistent_tmux_ssh_host.as_deref(),
            self.persistent_tmux_program.as_deref(),
        )
    }

    pub fn ssh_tab_host(&self, app: &AppContext) -> Option<String> {
        if self.is_attached_to_persistent_tmux() {
            return self.persistent_tmux_ssh_host.clone();
        }
        self.warpify_state
            .get_pending_ssh_host()
            .filter(|_| self.is_long_running())
            .or_else(|| self.active_session_remote_host(app))
            .as_deref()
            .and_then(normalize_ssh_tab_host)
            .map(str::to_owned)
    }

    fn prompt_chip_value(&self, chip_kind: &ContextChipKind, ctx: &AppContext) -> Option<String> {
        self.current_prompt
            .as_ref(ctx)
            .latest_chip_value(chip_kind, ctx)
            .map(|v| v.to_string())
            .filter(|value| !value.trim().is_empty())
    }

    pub fn display_working_directory(&self, ctx: &AppContext) -> Option<String> {
        let raw = self
            .prompt_chip_value(&ContextChipKind::WorkingDirectory, ctx)
            .or_else(|| self.pwd())?;
        let home_dir = self
            .active_block_session_id()
            .and_then(|session_id| self.sessions.as_ref(ctx).get(session_id))
            .and_then(|session| session.home_dir().map(str::to_owned));
        Some(warp_util::path::user_friendly_path(&raw, home_dir.as_deref()).to_string())
    }

    pub fn terminal_title_from_shell(&self) -> String {
        if self.is_attached_to_persistent_tmux() {
            return self
                .persistent_tmux_tab_title()
                .unwrap_or_else(|| "Terminal".to_owned());
        }

        let model = self.model.lock();
        let fallback_title = model.shell_launch_state().display_name().to_owned();
        model
            .terminal_title()
            .filter(|title| !title.trim().is_empty())
            .unwrap_or(fallback_title)
    }

    pub fn current_git_branch(&self, ctx: &AppContext) -> Option<String> {
        self.prompt_chip_value(&ContextChipKind::ShellGitBranch, ctx)
            .or_else(|| {
                self.git_status_metadata(ctx)
                    .map(|metadata| metadata.current_branch_name.clone())
                    .filter(|branch| !branch.trim().is_empty())
            })
    }

    pub fn last_completed_command_text(&self) -> Option<String> {
        let model = self.model.lock();
        model.block_list().blocks().iter().rev().find_map(|block| {
            if block.finished()
                && !block.is_background()
                && !block.is_static()
                && !block.is_hidden()
                && !block.is_in_band_command_block()
                && (block.bootstrap_stage().is_done() || block.is_restored())
            {
                let cmd = block.command_to_string();
                #[cfg(all(unix, not(target_family = "wasm"), feature = "local_tty"))]
                if self.persistent_tmux_command.as_ref() == Some(&cmd) {
                    return None;
                }
                if cmd.trim().is_empty() {
                    None
                } else {
                    Some(cmd)
                }
            } else {
                None
            }
        })
    }

    pub fn terminal_title_text(&self) -> String {
        if !self.terminal_title.trim().is_empty() {
            return self.terminal_title.clone();
        }
        self.terminal_title_from_shell()
    }

    pub fn current_pull_request_url(&self, ctx: &AppContext) -> Option<String> {
        self.current_prompt
            .as_ref(ctx)
            .latest_chip_value(&ContextChipKind::GithubPullRequest, ctx)
            .map(|v| v.to_string())
            .filter(|value| !value.trim().is_empty())
    }

    pub fn current_diff_line_changes(&self, ctx: &AppContext) -> Option<GitLineChanges> {
        // Prefer the externally-updated GitRepoStatusModel (local filesystem
        // watcher or remote daemon push receiver) over parsing the raw shell
        // chip output. This matches the preference order used by the prompt
        // chip display (display.rs) and agent footer (chips.rs).
        let from_model = self
            .git_status_metadata(ctx)
            .map(|metadata| GitLineChanges::from_diff_stats(&metadata.stats_against_head));

        from_model
            .or_else(|| {
                git_line_changes_from_chips(&self.current_prompt.as_ref(ctx).agent_view_chips(ctx))
            })
            .filter(|line_changes| {
                line_changes.files_changed > 0
                    || line_changes.lines_added > 0
                    || line_changes.lines_removed > 0
            })
    }
}
