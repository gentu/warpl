use settings::Setting;
use warpui::elements::{Flex, ParentElement};
use warpui::ui_components::components::{UiComponent, UiComponentStyles};
use warpui::ui_components::switch::SwitchStateHandle;
use warpui::{AppContext, Element, SingletonEntity, ViewContext, ViewHandle};

use super::{WarpAgentPageAction, WarpAgentPageView};
use crate::appearance::Appearance;
use crate::editor::{EditorView, Event as EditorEvent, SingleLineEditorOptions};
use crate::server::server_api::local_command_inference::is_valid_ollama_url;
use crate::settings::AISettings;
use crate::settings_view::settings_page::{
    LocalOnlyIconState, SettingsWidget, ToggleState, render_body_item,
};
use crate::view_components::DismissibleToast;

#[derive(Clone, Copy)]
enum Field {
    Url,
    CommandModel,
    CompletionModel,
}

impl Field {
    fn label(self) -> &'static str {
        match self {
            Self::Url => "Ollama server URL",
            Self::CommandModel => "Command Search model",
            Self::CompletionModel => "Autocomplete model",
        }
    }

    fn value(self, settings: &AISettings) -> String {
        match self {
            Self::Url => settings.ollama_url(),
            Self::CommandModel => settings.ollama_command_model(),
            Self::CompletionModel => settings.ollama_completion_model_override(),
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Url => "A numeric loopback address such as http://127.0.0.1:11434.",
            Self::CommandModel => {
                "Enter an installed Ollama model name. Leave blank to disable local Command Search."
            }
            Self::CompletionModel => "Leave blank to use the Command Search model.",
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
            let valid = match self {
                Self::Url => is_valid_ollama_url(&value),
                Self::CommandModel | Self::CompletionModel => {
                    value.len() <= 256 && !value.chars().any(char::is_control)
                }
            };
            let error = if !valid {
                Some(match self {
                    Self::Url => "Enter a numeric loopback HTTP or HTTPS origin, such as http://127.0.0.1:11434.",
                    Self::CommandModel | Self::CompletionModel => "Enter a single Ollama model name of up to 256 bytes.",
                })
            } else {
                AISettings::handle(ctx).update(ctx, |settings, ctx| match self {
                    Self::Url => settings.local_ollama_url.set_value(Some(value), ctx),
                    Self::CommandModel => settings.local_ollama_command_model.set_value(Some(value), ctx),
                    Self::CompletionModel => settings.local_ollama_completion_model.set_value(Some(value), ctx),
                }).err().map(|_| "Couldn't save the Ollama setting.")
            };
            if let Some(error) = error {
                let window_id = ctx.window_id();
                crate::ToastStack::handle(ctx).update(ctx, |stack, ctx| {
                    stack.add_ephemeral_toast(DismissibleToast::error(error.to_owned()), window_id, ctx);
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
    fields: [(Field, ViewHandle<EditorView>); 3],
    priority_switch: SwitchStateHandle,
}

impl LocalOllamaWidget {
    pub(super) fn new(ctx: &mut ViewContext<WarpAgentPageView>) -> Self {
        Self {
            fields: [Field::Url, Field::CommandModel, Field::CompletionModel]
                .map(|field| (field, field.editor(ctx))),
            priority_switch: SwitchStateHandle::default(),
        }
    }
}

impl SettingsWidget for LocalOllamaWidget {
    type View = WarpAgentPageView;

    fn search_terms(&self) -> &str {
        "local ollama server url command search model autocomplete priority ghost text"
    }

    fn render(
        &self,
        _: &Self::View,
        appearance: &Appearance,
        app: &AppContext,
    ) -> Box<dyn Element> {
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
                Some(field.description().to_owned()),
            ));
        }
        let first = AISettings::as_ref(app).ollama_completion_first();
        let toggle = appearance
            .ui_builder()
            .switch(self.priority_switch.clone())
            .check(first)
            .build()
            .on_click(move |ctx, _, _| {
                ctx.dispatch_typed_action(WarpAgentPageAction::SetLocalOllamaCompletionFirst(
                    !first,
                ))
            })
            .finish();
        rows.add_child(render_body_item::<WarpAgentPageAction>(
            "Prefer Ollama autocomplete".to_owned(),
            None,
            LocalOnlyIconState::Hidden,
            ToggleState::Enabled,
            appearance,
            toggle,
            Some("Try Ollama before history and native completions.".to_owned()),
        ));
        rows.finish()
    }
}
