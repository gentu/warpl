use std::time::Duration;

use unicode_width::UnicodeWidthStr;
use warpui::r#async::SpawnedFutureHandle;
use warpui::elements::MouseStateHandle;

use crate::server::server_api::local_command_inference::MAX_COMMAND_SUGGESTIONS;
use crate::terminal::input::command_predictions::render_prediction_row;

use super::{
    AISettings, AppContext, Appearance, ClipboardContent, ContextMenuAction, Element,
    LocalCommandInference, MenuItem, MenuItemFields, Point, PtyInputSource, SessionId,
    SingletonEntity, TerminalAction, TerminalModel, TerminalView, Timer, ViewContext,
};

const MAX_CURSOR_COLUMN: usize = 256;
const MAX_EDIT_BYTES: usize = 64;

#[derive(Default)]
pub(super) struct PtySuggestions {
    paused: bool,
    results: Option<PtyPredictionResults>,
    buttons: [MouseStateHandle; MAX_COMMAND_SUGGESTIONS],
    pending: Option<SpawnedFutureHandle>,
}

struct PtyPredictionResults {
    line: VisibleLine,
    session: Option<SessionId>,
    endpoint: String,
    model: String,
    original: String,
    suggestions: Vec<String>,
}

enum VisibleEdit {
    Insert(String),
    Backspace,
    Delete,
}

#[derive(PartialEq, Eq)]
struct VisibleLine {
    cursor: Point,
    text: String,
    suffix: String,
}

impl TerminalView {
    pub(super) fn add_pty_suggestions_menu_item(
        &self,
        items: &mut Vec<MenuItem<TerminalAction>>,
        app: &AppContext,
    ) {
        if !local_suggestions_configured(app) {
            return;
        }
        let label = if self.pty_suggestions.paused {
            "Enable automatic local suggestions in this pane"
        } else {
            "Disable automatic local suggestions in this pane"
        };
        items.push(
            MenuItemFields::new(label)
                .with_on_select_action(TerminalAction::ContextMenu(
                    ContextMenuAction::TogglePtySuggestions,
                ))
                .into_item(),
        );
    }

    pub(super) fn toggle_pty_suggestions(&mut self, ctx: &mut ViewContext<Self>) {
        self.pty_suggestions.paused = !self.pty_suggestions.paused;
        self.clear_pty_suggestion(ctx);
        self.close_context_menu(ctx, true);
    }

    pub(super) fn clear_pty_suggestion(&mut self, ctx: &mut ViewContext<Self>) {
        if let Some(pending) = self.pty_suggestions.pending.take() {
            pending.abort_handle().abort();
        }
        if self.pty_suggestions.results.take().is_some() {
            ctx.notify();
        }
    }

    pub(super) fn render_pty_suggestion_row(
        &self,
        model: &TerminalModel,
        appearance: &Appearance,
        app: &AppContext,
    ) -> Option<Box<dyn Element>> {
        if self.pty_suggestions.paused
            || !local_suggestions_configured(app)
            || !model.can_suggest_pty_edits()
        {
            return None;
        }
        let limit = (*AISettings::as_ref(app).local_ollama_completion_suggestions)
            .min(MAX_COMMAND_SUGGESTIONS);
        let results = self.current_pty_suggestions(model, app);
        Some(render_prediction_row(
            results.map(|result| (result.original.as_str(), &result.suggestions[..])),
            &self.pty_suggestions.buttons[..limit],
            appearance,
            self.size_info().pane_width_px().as_f32(),
            |_, suggestion, index| {
                TerminalAction::ContextMenu(ContextMenuAction::CopyPtySuggestion {
                    index,
                    suggestion: suggestion.to_owned(),
                })
            },
        ))
    }

    fn current_pty_suggestions<'a>(
        &'a self,
        model: &TerminalModel,
        app: &AppContext,
    ) -> Option<&'a PtyPredictionResults> {
        let results = self.pty_suggestions.results.as_ref()?;
        let settings = AISettings::as_ref(app);
        (self.active_block_session_id() == results.session
            && settings.ollama_url() == results.endpoint
            && settings.ollama_completion_model() == results.model
            && VisibleLine::read(model).as_ref() == Some(&results.line))
        .then_some(results)
    }

    pub(super) fn copy_pty_suggestion(
        &self,
        index: usize,
        suggestion: &str,
        ctx: &mut ViewContext<Self>,
    ) {
        if !self.pty_suggestions.paused
            && local_suggestions_configured(ctx)
            && self
                .current_pty_suggestions(&self.model.lock(), ctx)
                .and_then(|result| result.suggestions.get(index))
                .is_some_and(|current| current == suggestion)
        {
            ctx.clipboard()
                .write(ClipboardContent::plain_text(suggestion.to_owned()));
        }
    }

    pub(super) fn observe_pty_edit(
        &mut self,
        source: PtyInputSource,
        bytes: &[u8],
        ctx: &mut ViewContext<Self>,
    ) {
        self.clear_pty_suggestion(ctx);
        if self.pty_suggestions.paused {
            return;
        }
        // Consult the rendered grid only after an ordinary keypress. Raw PTY bytes never
        // become prompt context, including when a program disables echo.
        let Some(edit) = VisibleEdit::from_input(source, bytes) else {
            return;
        };
        let Some(before) = self.visible_pty_line(ctx) else {
            return;
        };
        let session = self.active_block_session_id();
        self.pty_suggestions.pending = Some(ctx.spawn(
            Timer::after(Duration::from_millis(450)),
            move |view, _, ctx| {
                view.pty_suggestions.pending = None;
                if view.active_block_session_id() != session {
                    return;
                }
                let Some(line) = view
                    .visible_pty_line(ctx)
                    .filter(|line| line.matches_edit(&before, &edit))
                else {
                    return;
                };
                let settings = AISettings::as_ref(ctx);
                let url = settings.ollama_url();
                let model = settings.ollama_completion_model();
                let Ok(provider) = LocalCommandInference::new(&url, model.clone()) else {
                    return;
                };
                let limit = *settings.local_ollama_completion_suggestions;
                let complete_line = format!("{}{}", line.text, line.suffix);
                let shell_command = shell_prompt_command(&complete_line);
                let is_shell_command = shell_command.is_some();
                let original = shell_command.unwrap_or(&complete_line).to_owned();
                let prompt = original.clone();
                view.pty_suggestions.pending = Some(ctx.spawn(
                    async move {
                        if is_shell_command {
                            provider.predict(&prompt, limit).await
                        } else {
                            provider.suggest_pty_edits(&prompt, limit).await
                        }
                    },
                    move |view, suggestions, ctx| {
                        view.pty_suggestions.pending = None;
                        let settings = AISettings::as_ref(ctx);
                        if view.active_block_session_id() != session
                            || settings.ollama_url() != url
                            || settings.ollama_completion_model() != model
                            || view.visible_pty_line(ctx).as_ref() != Some(&line)
                        {
                            return;
                        }
                        if let Some(suggestions) = suggestions.filter(|values| !values.is_empty()) {
                            view.pty_suggestions.results = Some(PtyPredictionResults {
                                line,
                                session,
                                endpoint: url,
                                model,
                                original,
                                suggestions,
                            });
                            ctx.notify();
                        }
                    },
                ));
            },
        ));
    }

    fn visible_pty_line(&self, ctx: &ViewContext<Self>) -> Option<VisibleLine> {
        if self.pty_suggestions.paused
            || !ctx.is_self_or_child_focused()
            || !local_suggestions_configured(ctx)
        {
            return None;
        }
        VisibleLine::read(&self.model.lock())
    }
}

fn local_suggestions_configured(app: &AppContext) -> bool {
    let settings = AISettings::as_ref(app);
    settings.is_local_inference_allowed(app)
        && *settings.local_ollama_completion_suggestions != 0
        && !settings.ollama_completion_model().trim().is_empty()
}

fn shell_prompt_command(line: &str) -> Option<&str> {
    let boundary = line
        .match_indices(['%', '$', '#'])
        .find_map(|(index, _)| line[index + 1..].starts_with(' ').then_some(index))?;
    let prompt = &line[..boundary];
    let (user, host) = prompt.split_whitespace().next()?.split_once('@')?;
    let valid_name = |segment: &str| {
        !segment.is_empty()
            && segment
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '.' | '-' | '_'))
    };
    let host = host.split(':').next()?;
    (valid_name(user) && valid_name(host)).then(|| &line[boundary + 2..])
}

impl VisibleEdit {
    fn from_input(source: PtyInputSource, bytes: &[u8]) -> Option<Self> {
        match (source, bytes) {
            (PtyInputSource::Keyboard, [0x08 | 0x7f]) => Some(Self::Backspace),
            (PtyInputSource::Keyboard, b"\x1b[3~") => Some(Self::Delete),
            (PtyInputSource::TypedCharacters, _) => {
                let text = std::str::from_utf8(bytes).ok()?;
                (!text.is_empty()
                    && text.len() <= MAX_EDIT_BYTES
                    && !text.chars().any(char::is_control)
                    && text.width() != 0)
                    .then(|| Self::Insert(text.to_owned()))
            }
            _ => None,
        }
    }
}

impl VisibleLine {
    fn read(model: &TerminalModel) -> Option<Self> {
        let (cursor, text, suffix) = model.visible_pty_line(MAX_CURSOR_COLUMN)?;
        Some(Self {
            cursor,
            text,
            suffix,
        })
    }

    fn matches_edit(&self, before: &Self, edit: &VisibleEdit) -> bool {
        if self.cursor.row != before.cursor.row
            || self
                .text
                .bytes()
                .chain(self.suffix.bytes())
                .eq(before.text.bytes().chain(before.suffix.bytes()))
        {
            return false;
        }
        match edit {
            VisibleEdit::Insert(text) => {
                self.cursor.col == before.cursor.col + text.width()
                    && self.text.strip_prefix(&before.text) == Some(text)
                    && (self.suffix == before.suffix
                        || before
                            .suffix
                            .strip_suffix(&self.suffix)
                            .is_some_and(|replaced| replaced.width() == text.width()))
            }
            VisibleEdit::Backspace => {
                self.suffix == before.suffix
                    && before.text.strip_prefix(&self.text).is_some_and(|removed| {
                        removed.width() != 0
                            && self.cursor.col + removed.width() == before.cursor.col
                    })
            }
            VisibleEdit::Delete => {
                self.text == before.text
                    && self.cursor.col == before.cursor.col
                    && before
                        .suffix
                        .strip_suffix(&self.suffix)
                        .is_some_and(|removed| removed.chars().count() == 1)
            }
        }
    }
}

#[cfg(test)]
#[path = "pty_suggestions_tests.rs"]
mod tests;
