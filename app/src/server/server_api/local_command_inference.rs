use std::net::IpAddr;
use std::sync::OnceLock;
use std::time::Duration;

use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::json;

use crate::ai_assistant::{AIGeneratedCommand, GenerateCommandsFromNaturalLanguageError};

const MAX_PROMPT_BYTES: usize = 4096;
const MAX_RESPONSE_BYTES: usize = 16 * 1024;
const MAX_COMMAND_BYTES: usize = 1024;

type GenerationError = GenerateCommandsFromNaturalLanguageError;

pub(crate) struct LocalCommandInference {
    client: Client,
    endpoint: Url,
    model: String,
}

impl LocalCommandInference {
    pub(crate) fn is_configured() -> bool {
        std::env::var_os("WARP_LOCAL_COMMAND_MODEL").is_some()
            || std::env::var_os("WARP_LOCAL_OLLAMA_URL").is_some()
    }

    /// A configured but invalid provider is an error, so callers cannot fall back to Warp.
    pub(super) fn configured() -> Option<Result<&'static Self, GenerationError>> {
        static PROVIDER: OnceLock<Option<Result<LocalCommandInference, GenerationError>>> =
            OnceLock::new();
        PROVIDER
            .get_or_init(|| {
                Self::is_configured().then(|| {
                    let model = std::env::var("WARP_LOCAL_COMMAND_MODEL")
                        .map_err(|_| GenerationError::Other)?;
                    let base = match std::env::var("WARP_LOCAL_OLLAMA_URL") {
                        Ok(base) => base,
                        Err(std::env::VarError::NotPresent) => "http://127.0.0.1:11434".into(),
                        Err(std::env::VarError::NotUnicode(_)) => {
                            return Err(GenerationError::Other);
                        }
                    };
                    Self::new(&base, model)
                })
            })
            .as_ref()
            .map(|provider| provider.as_ref().map_err(|error| *error))
    }

    fn new(base: &str, model: String) -> Result<Self, GenerationError> {
        let endpoint = generation_endpoint(base).ok_or(GenerationError::Other)?;
        if model.trim().is_empty() || model.len() > 256 || model.chars().any(char::is_control) {
            return Err(GenerationError::Other);
        }

        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .timeout(Duration::from_secs(15))
            .connect_timeout(Duration::from_secs(2))
            .build()
            .map_err(|_| GenerationError::Other)?;

        Ok(Self {
            client,
            endpoint,
            model,
        })
    }

    pub(super) async fn generate(
        &self,
        prompt: &str,
    ) -> Result<AIGeneratedCommand, GenerationError> {
        if prompt.trim().is_empty() || prompt.len() > MAX_PROMPT_BYTES {
            return Err(GenerationError::BadPrompt);
        }

        let mut response = self
            .client
            .post(self.endpoint.clone())
            .json(&json!({
                "model": self.model,
                "system": "Return one JSON object with a command field that contains one shell command and no explanation.",
                "format": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                    "additionalProperties": false
                },
                "prompt": prompt,
                "stream": false,
                "think": false,
                "options": {"num_predict": 128, "temperature": 0}
            }))
            .send()
            .await
            .map_err(|_| GenerationError::AiProviderError)?;

        if !response.status().is_success() {
            return Err(GenerationError::AiProviderError);
        }

        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| GenerationError::AiProviderError)?
        {
            if chunk.len() > MAX_RESPONSE_BYTES - body.len() {
                return Err(GenerationError::AiProviderError);
            }
            body.extend_from_slice(&chunk);
        }

        let command = parse_generated_command(&body).ok_or(GenerationError::AiProviderError)?;
        Ok(AIGeneratedCommand::from_local_translation(command))
    }
}

fn generation_endpoint(base: &str) -> Option<Url> {
    let mut url = Url::parse(base).ok()?;
    let address = match url.host()? {
        url::Host::Ipv4(address) => IpAddr::V4(address),
        url::Host::Ipv6(address) => IpAddr::V6(address),
        url::Host::Domain(_) => return None,
    };
    if !address.is_loopback()
        || !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }

    url.set_path("/api/generate");
    Some(url)
}

#[derive(Deserialize)]
struct GenerateResponse {
    response: String,
    done: bool,
    done_reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Translation {
    command: String,
}

fn parse_generated_command(body: &[u8]) -> Option<String> {
    let result: GenerateResponse = serde_json::from_slice(body).ok()?;
    if !result.done || result.done_reason.as_deref() == Some("length") {
        return None;
    }

    let Translation { command } = serde_json::from_str(&result.response).ok()?;
    if command.trim().is_empty()
        || command.len() > MAX_COMMAND_BYTES
        || command.contains("```")
        || command.contains("{{")
        || command.chars().any(|c| {
            c.is_control() || matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        })
    {
        return None;
    }
    Some(command)
}

#[cfg(test)]
#[path = "local_command_inference_tests.rs"]
mod tests;
