use settings::Setting;
use warpui::elements::{Flex, ParentElement};
use warpui::ui_components::components::{UiComponent, UiComponentStyles};
use warpui::{AppContext, Element, SingletonEntity, ViewContext, ViewHandle};

use super::{WarpAgentPageAction, WarpAgentPageView};
use crate::appearance::Appearance;
use crate::editor::{EditorView, Event as EditorEvent, SingleLineEditorOptions};
use crate::server::server_api::local_command_inference::{
    MAX_COMMAND_SUGGESTIONS, MAX_HISTORY_HINTS, is_valid_ollama_url,
};
use crate::settings::AISettings;
use crate::settings_view::settings_page::{
    LocalOnlyIconState, SettingsWidget, ToggleState, render_body_item,
};
use crate::view_components::DismissibleToast;

#[derive(Clone, Copy)]
enum Field {
    Url,
    CommandModel,
    CompletionSuggestions,
    PredictionHistory,
    CompletionModel,
}

impl Field {
    fn label(self) -> &'static str {
        match self {
            Self::Url => "Ollama server URL",
            Self::CommandModel => "Command Search model",
            Self::CompletionSuggestions => "AI command predictions",
            Self::PredictionHistory => "Command history hints",
            Self::CompletionModel => "AI command prediction model",
        }
    }

    fn value(self, settings: &AISettings) -> String {
        match self {
            Self::Url => settings.ollama_url(),
            Self::CommandModel => settings.ollama_command_model(),
            Self::CompletionSuggestions => (*settings.local_ollama_completion_suggestions)
                .min(MAX_COMMAND_SUGGESTIONS)
                .to_string(),
            Self::PredictionHistory => (*settings.local_ollama_prediction_history)
                .min(MAX_HISTORY_HINTS)
                .to_string(),
            Self::CompletionModel => settings.ollama_completion_model_override(),
        }
    }

    fn description(self) -> String {
        match self {
            Self::Url => "A numeric loopback address such as http://127.0.0.1:11434.".to_owned(),
            Self::CommandModel => {
                "Enter an installed Ollama model name. Leave blank to disable local Command Search."
                    .to_owned()
            }
            Self::CompletionSuggestions => {
                format!("Number shown below the command input (0–{MAX_COMMAND_SUGGESTIONS}).")
            }
            Self::PredictionHistory => format!(
                "Recent related commands sent to local Ollama (0–{MAX_HISTORY_HINTS}). Use 0 to disable history context."
            ),
            Self::CompletionModel => "Leave blank to use the Command Search model.".to_owned(),
        }
    }

    fn editor(self, ctx: &mut ViewContext<WarpAgentPageView>) -> ViewHandle<EditorView> {
        let value = self.value(AISettings::as_ref(ctx));
        let editor = ctx.add_typed_action_view(|ctx| {
            let mut editor = EditorView::single_line(SingleLineEditorOptions::default(), ctx);
            editor.set_buffer_text(&value, ctx);
            editor
        });
        ctx.subscribe_to_view(&editor, move |_, editor, event, ctx| {
            if !matches!(event, EditorEvent::Blurred | EditorEvent::Enter) {
                return;
            }

            let raw = editor.as_ref(ctx).buffer_text(ctx);
            let value = raw.trim().to_owned();
            let count = value.parse::<usize>().unwrap_or(usize::MAX);
            let valid = match self {
                Self::CompletionSuggestions => count <= MAX_COMMAND_SUGGESTIONS,
                Self::PredictionHistory => count <= MAX_HISTORY_HINTS,
                Self::Url => is_valid_ollama_url(&value),
                Self::CommandModel | Self::CompletionModel => {
                    value.len() <= 256 && !value.chars().any(char::is_control)
                }
            };
            let error = if !valid {
                Some(match self {
                    Self::CompletionSuggestions => format!("Enter a whole number from 0 to {MAX_COMMAND_SUGGESTIONS}."),
                    Self::PredictionHistory => format!("Enter a whole number from 0 to {MAX_HISTORY_HINTS}."),
                    Self::Url => "Enter a numeric loopback HTTP or HTTPS origin, such as http://127.0.0.1:11434.".to_owned(),
                    Self::CommandModel | Self::CompletionModel => "Enter a single Ollama model name of up to 256 bytes.".to_owned(),
                })
            } else {
                AISettings::handle(ctx).update(ctx, |settings, ctx| match self {
                    Self::Url => settings.local_ollama_url.set_value(Some(value), ctx),
                    Self::CommandModel => settings.local_ollama_command_model.set_value(Some(value), ctx),
                    Self::CompletionSuggestions => settings.local_ollama_completion_suggestions.set_value(count, ctx),
                    Self::PredictionHistory => settings.local_ollama_prediction_history.set_value(count, ctx),
                    Self::CompletionModel => settings.local_ollama_completion_model.set_value(Some(value), ctx),
                }).err().map(|_| "Couldn't save the Ollama setting.".to_owned())
            };
            if let Some(error) = error {
                let window_id = ctx.window_id();
                crate::ToastStack::handle(ctx).update(ctx, |stack, ctx| {
                    stack.add_ephemeral_toast(DismissibleToast::error(error), window_id, ctx);
                });
            }
            let effective = self.value(AISettings::as_ref(ctx));
            if raw != effective {
                editor.update(ctx, |editor, ctx| editor.set_buffer_text(&effective, ctx));
            }
        });
        editor
    }
}

pub(super) struct LocalOllamaWidget {
    fields: [(Field, ViewHandle<EditorView>); 5],
}

impl LocalOllamaWidget {
    pub(super) fn new(ctx: &mut ViewContext<WarpAgentPageView>) -> Self {
        Self {
            fields: [
                Field::Url,
                Field::CommandModel,
                Field::CompletionModel,
                Field::CompletionSuggestions,
                Field::PredictionHistory,
            ]
            .map(|field| (field, field.editor(ctx))),
        }
    }
}

impl SettingsWidget for LocalOllamaWidget {
    type View = WarpAgentPageView;

    fn search_terms(&self) -> &str {
        "local ollama server url command search model suggestion count command predictions corrections history hints"
    }

    fn render(&self, _: &Self::View, appearance: &Appearance, _: &AppContext) -> Box<dyn Element> {
        let mut rows = Flex::column().with_spacing(12.);
        for (field, editor) in &self.fields {
            let input = appearance
                .ui_builder()
                .text_input(editor.clone())
                .with_style(UiComponentStyles {
                    width: Some(230.),
                    ..Default::default()
                })
                .build()
                .finish();
            rows.add_child(render_body_item::<WarpAgentPageAction>(
                field.label().to_owned(),
                None,
                LocalOnlyIconState::Hidden,
                ToggleState::Enabled,
                appearance,
                input,
                Some(field.description()),
            ));
        }
        rows.finish()
    }
}
