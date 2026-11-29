use itertools::Itertools;
use similar::{ChangeTag, TextDiff};
use warpui::elements::{
    Border, Clipped, ConstrainedBox, Container, CornerRadius, CrossAxisAlignment, Flex, Highlight,
    MouseStateHandle, ParentElement, Radius, Text,
};
use warpui::fonts::{Properties, Weight};
use warpui::text_layout::TextStyle;
use warpui::ui_components::button::ButtonVariant;
use warpui::ui_components::components::{UiComponent, UiComponentStyles};
use warpui::{AppContext, Element, SingletonEntity, ViewContext};

use super::{AbortHandle, Input, InputAction, SessionId, TerminalModel};
use crate::appearance::Appearance;
use crate::server::server_api::local_command_inference::{
    LocalCommandInference, MAX_COMMAND_SUGGESTIONS,
};
use crate::settings::AISettings;
use crate::util::color::coloru_with_opacity;

#[derive(Default)]
pub(super) struct CommandPredictions {
    pending: Option<AbortHandle>,
    waiting_for_cursor_at_end: bool,
    results: Option<PredictionResults>,
    buttons: [MouseStateHandle; MAX_COMMAND_SUGGESTIONS],
}

struct PredictionResults {
    session: SessionId,
    prefix: String,
    commands: Vec<String>,
}

impl Input {
    fn can_show_command_predictions(&self, app: &AppContext) -> bool {
        let settings = AISettings::as_ref(app);
        if !settings.is_local_inference_allowed(app) || !self.prediction_editor_is_active(app) {
            return false;
        }

        let model = self.model.lock();
        !model.shared_session_status().is_reader()
            && !model.is_alt_screen_active()
            && model.block_list().active_block().is_command_grid_active()
    }

    fn prediction_editor_is_active(&self, app: &AppContext) -> bool {
        let editor = self.editor.as_ref(app);
        *AISettings::as_ref(app).local_ollama_completion_suggestions != 0
            && !self.ai_input_model.as_ref(app).is_ai_input_enabled()
            && !self.suggestions_mode_model.as_ref(app).is_visible()
            && !self.is_voltron_open
            && self.is_pane_focused(app)
            && editor.single_cursor_at_buffer_end(false, app)
            && !editor.has_marked_text(app)
    }

    pub(super) fn refresh_command_predictions(&mut self, typed: bool, ctx: &mut ViewContext<Self>) {
        if let Some(pending) = self.command_predictions.pending.take() {
            pending.abort();
        }
        if self.command_predictions.results.take().is_some() {
            ctx.notify();
        }
        self.command_predictions.waiting_for_cursor_at_end = typed
            && !self
                .editor
                .as_ref(ctx)
                .single_cursor_at_buffer_end(false, ctx);
        if !typed || !self.can_show_command_predictions(ctx) {
            return;
        }

        let Some(session) = self.active_block_session_id() else {
            return;
        };
        let settings = AISettings::as_ref(ctx);
        let count = *settings.local_ollama_completion_suggestions;
        let Ok(provider) =
            LocalCommandInference::new(&settings.ollama_url(), settings.ollama_completion_model())
        else {
            return;
        };
        let prefix = self.editor.as_ref(ctx).buffer_text(ctx);
        let future = ctx.spawn_abortable(
            async move {
                let commands = provider.predict(&prefix, count).await?;
                Some(PredictionResults {
                    session,
                    prefix,
                    commands,
                })
            },
            |input, result, ctx| {
                input.command_predictions.pending = None;
                if let Some(result) = result
                    && input.can_show_command_predictions(ctx)
                    && input.predictions_match(&result, ctx)
                {
                    input.command_predictions.results = Some(result);
                    ctx.notify();
                }
            },
            |_, _| {},
        );
        self.command_predictions.pending = Some(future.abort_handle());
    }

    pub(super) fn command_prediction_cursor_changed(&mut self, ctx: &mut ViewContext<Self>) {
        if self.command_predictions.waiting_for_cursor_at_end
            && self
                .editor
                .as_ref(ctx)
                .single_cursor_at_buffer_end(false, ctx)
        {
            // Skipping an auto-paired closing quote moves the cursor without editing the text.
            self.refresh_command_predictions(true, ctx);
        } else if self.command_predictions.results.is_some() {
            ctx.notify();
        }
    }

    fn predictions_match(&self, results: &PredictionResults, app: &AppContext) -> bool {
        self.prediction_editor_is_active(app)
            && self.active_block_session_id() == Some(results.session)
            && self.editor.as_ref(app).buffer_text(app) == results.prefix
    }

    pub(super) fn apply_command_prediction(
        &mut self,
        prefix: &str,
        command: &str,
        ctx: &mut ViewContext<Self>,
    ) {
        let Some(results) = self.command_predictions.results.as_ref() else {
            return;
        };
        if results.prefix != prefix
            || !self.can_show_command_predictions(ctx)
            || !self.predictions_match(results, ctx)
            || !results
                .commands
                .iter()
                .any(|candidate| candidate == command)
        {
            return;
        }
        self.command_predictions.results = None;
        self.replace_buffer_content(command, ctx);
        self.focus_input_box(ctx);
        ctx.notify();
    }

    pub(super) fn render_command_predictions(
        &self,
        model: &TerminalModel,
        appearance: &Appearance,
        app: &AppContext,
    ) -> Option<Box<dyn Element>> {
        let settings = AISettings::as_ref(app);
        let limit = *settings.local_ollama_completion_suggestions;
        if limit == 0
            || !*settings.is_any_ai_enabled
            || settings.ollama_completion_model().is_empty()
            || self.ai_input_model.as_ref(app).is_ai_input_enabled()
            || model.shared_session_status().is_reader()
            || model.is_alt_screen_active()
            || !model.block_list().active_block().is_command_grid_active()
        {
            return None;
        }

        let results = self
            .command_predictions
            .results
            .as_ref()
            .filter(|results| self.predictions_match(results, app));
        let theme = appearance.theme();
        let font_size = (appearance.monospace_font_size() - 2.).max(10.);
        let label = if results.is_some() {
            "AI"
        } else {
            "AI predictions"
        };
        let mut row = Flex::row()
            .with_spacing(8.)
            .with_cross_axis_alignment(CrossAxisAlignment::Center)
            .with_child(
                Text::new_inline(label.to_owned(), appearance.ui_font_family(), font_size)
                    .with_color(theme.sub_text_color(theme.background()).into_solid())
                    .finish(),
            );

        if let Some(results) = results {
            let count = limit.min(results.commands.len());
            let width = ((self.size_info(app).pane_width_px().as_f32() - 72.) / count as f32)
                .clamp(32., 300.);
            for (command, mouse_state) in results
                .commands
                .iter()
                .zip(&self.command_predictions.buttons)
                .take(count)
            {
                let action = InputAction::ApplyCommandPrediction {
                    prefix: results.prefix.clone(),
                    command: command.clone(),
                };
                let preview =
                    render_prediction_diff(&results.prefix, command, appearance, font_size);
                let button = appearance
                    .ui_builder()
                    .button(ButtonVariant::Outlined, mouse_state.clone())
                    .with_custom_label(preview)
                    .with_style(UiComponentStyles {
                        padding: Some(warpui::ui_components::components::Coords {
                            top: 3.,
                            bottom: 3.,
                            left: 7.,
                            right: 7.,
                        }),
                        ..Default::default()
                    })
                    .build()
                    .on_click(move |ctx, _, _| ctx.dispatch_typed_action(action.clone()))
                    .finish();
                row.add_child(
                    ConstrainedBox::new(Clipped::new(button).finish())
                        .with_max_width(width)
                        .finish(),
                );
            }
        }

        Some(
            ConstrainedBox::new(
                Container::new(Clipped::new(row.finish()).finish())
                    .with_padding_bottom(4.)
                    .finish(),
            )
            .with_height(font_size + 20.)
            .finish(),
        )
    }
}

fn render_prediction_diff(
    typed: &str,
    prediction: &str,
    appearance: &Appearance,
    font_size: f32,
) -> Box<dyn Element> {
    let theme = appearance.theme();
    let text_color = theme.main_text_color(theme.background()).into_solid();
    let diff = TextDiff::from_chars(typed.trim_end_matches(' '), prediction);
    let runs = diff.iter_all_changes().chunk_by(|change| change.tag());
    let mut preview = Flex::row().with_cross_axis_alignment(CrossAxisAlignment::Center);
    for (tag, changes) in &runs {
        let content = changes.map(|change| change.value()).collect::<String>();
        let character_count = content.chars().count();
        let mut text = Text::new_inline(content, appearance.monospace_font_family(), font_size)
            .with_color(text_color);

        let color = match tag {
            ChangeTag::Equal => {
                preview.add_child(text.finish());
                continue;
            }
            ChangeTag::Delete => {
                text = text.with_single_highlight(
                    Highlight::new()
                        .with_text_style(TextStyle::new().with_show_strikethrough(true)),
                    (0..character_count).collect(),
                );
                theme.terminal_colors().bright.red.into()
            }
            ChangeTag::Insert => {
                text = text.with_single_highlight(
                    Highlight::new().with_properties(Properties::default().weight(Weight::Bold)),
                    (0..character_count).collect(),
                );
                theme.accent().into_solid()
            }
        };
        preview.add_child(
            Container::new(Clipped::new(text.finish()).finish())
                .with_padding_left(2.)
                .with_padding_right(2.)
                .with_margin_right(1.)
                .with_corner_radius(CornerRadius::with_all(Radius::Pixels(3.)))
                .with_background_color(coloru_with_opacity(color, 48))
                .with_border(Border::all(1.).with_border_color(coloru_with_opacity(color, 80)))
                .finish(),
        );
    }
    preview.finish()
}
