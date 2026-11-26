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

#[derive(Clone)]
pub(crate) struct LocalCommandInference {
    client: Client,
    endpoint: Url,
    model: String,
}

impl LocalCommandInference {
    pub(crate) async fn complete(&self, prefix: &str) -> Option<String> {
        if !completion_input_is_allowed(prefix)
            || !secret_redaction::find_secrets_in_text(prefix).is_empty()
        {
            return None;
        }
        warpui::r#async::Timer::after(Duration::from_millis(300)).await;

        // Keep the slot until the HTTP request finishes even if the editor cancels
        // its consumer. New requests never queue behind abandoned generations.
        static IN_FLIGHT: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
        let permit = IN_FLIGHT.try_acquire().ok()?;
        let prefix = prefix.to_owned();
        let provider = self.clone();
        let result = tokio::spawn(async move {
            let _permit = permit;
            tokio::time::timeout(Duration::from_secs(2), async {
                log::debug!("Local Ollama completion requested");
                let body = provider.request(
                    &prefix,
                    concat!(
                        "You are shell autocomplete. Append text that makes the partial command useful. ",
                        "Never return the input unchanged. Keep the exact prefix, including spaces. Close any open quotes if appropriate. ",
                        "Examples: \"echo hel\" -> \"echo hello\"; \"printf 'Hello, wor\" -> \"printf 'Hello, world'\". ",
                        "Return JSON with one command field containing the complete command. Do not add a second command.",
                    ),
                    40,
                    Duration::from_secs(2),
                ).await.ok()?;
                if let Some(command) = parse_generated_command(&body)
                    && completion_suffix(&prefix, &command).is_some()
                {
                    log::debug!("Local Ollama completion accepted");
                    return Some(command);
                }

                // Some instruction models repeat input formatted as a bare command.
                let prompt = format!(
                    "Finish typing this incomplete shell command by appending useful characters. Preserve every original character. The incomplete command is {}. What is the complete command?",
                    json!(prefix),
                );
                let body = provider.request(
                    &prompt,
                    "You are a shell command autocomplete engine. Return a JSON object with one command property. For example, an incomplete command of \"git log --onel\" becomes \"git log --oneline\".",
                    40,
                    Duration::from_secs(2),
                ).await.ok()?;
                let candidate = parse_generated_command(&body)
                    .filter(|command| completion_suffix(&prefix, command).is_some());
                log::debug!("Local Ollama completion retry yielded a usable suggestion: {}", candidate.is_some());
                candidate
            }).await.ok().flatten()
        }).await.ok()?;
        result
    }

    pub(crate) fn new(base: &str, model: String) -> Result<Self, GenerationError> {
        let endpoint = generation_endpoint(base).ok_or(GenerationError::Other)?;
        if model.trim().is_empty() || model.len() > 256 || model.chars().any(char::is_control) {
            return Err(GenerationError::Other);
        }

        static CLIENT: OnceLock<Option<Client>> = OnceLock::new();
        let client = CLIENT
            .get_or_init(|| {
                Client::builder()
                    .no_proxy()
                    .redirect(reqwest::redirect::Policy::none())
                    .retry(reqwest::retry::never())
                    .timeout(Duration::from_secs(15))
                    .connect_timeout(Duration::from_secs(2))
                    .build()
                    .ok()
            })
            .clone()
            .ok_or(GenerationError::Other)?;

        Ok(Self {
            client,
            endpoint,
            model,
        })
    }

    pub(crate) async fn generate(
        &self,
        prompt: &str,
    ) -> Result<AIGeneratedCommand, GenerationError> {
        if prompt.trim().is_empty() || prompt.len() > MAX_PROMPT_BYTES {
            return Err(GenerationError::BadPrompt);
        }

        let body = self.request(
            prompt,
            "Return one JSON object with a command field that contains one shell command and no explanation.",
            128,
            Duration::from_secs(15),
        ).await?;
        let command = parse_generated_command(&body).ok_or(GenerationError::AiProviderError)?;
        Ok(AIGeneratedCommand::from_local_translation(command))
    }

    async fn request(
        &self,
        prompt: &str,
        instruction: &str,
        max_tokens: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, GenerationError> {
        let mut response = self
            .client
            .post(self.endpoint.clone())
            .timeout(timeout)
            .json(&json!({
                "model": self.model,
                "system": instruction,
                "format": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                    "additionalProperties": false
                },
                "prompt": prompt,
                "stream": false,
                "think": false,
                "options": {"num_predict": max_tokens, "temperature": 0}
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

        Ok(body)
    }
}

pub(crate) fn is_valid_ollama_url(value: &str) -> bool {
    value.is_empty() || generation_endpoint(value).is_some()
}

fn completion_input_is_allowed(prefix: &str) -> bool {
    let lower = prefix.to_ascii_lowercase();
    let mut words = lower.split_whitespace();
    let Some(program) = words.next() else {
        return false;
    };
    (4..=256).contains(&prefix.len())
        && program
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        && words.next().is_some()
        && !prefix.contains(['=', '|', ';', '&', '<', '>', '`', '$'])
        && !prefix.chars().any(char::is_control)
        && ![
            "password",
            "passwd",
            "secret",
            "token",
            "api-key",
            "api_key",
            "authorization",
            "credential",
            ".ssh",
            ".env",
            "private_key",
            "login",
            "auth",
            "bearer",
            "sk-",
            "ghp_",
            "github_pat_",
            "://",
        ]
        .iter()
        .any(|pattern| lower.contains(pattern))
}

fn completion_suffix<'a>(prefix: &str, command: &'a str) -> Option<&'a str> {
    let suffix = command.strip_prefix(prefix)?;
    (!suffix.trim().is_empty() && !suffix.contains(['|', ';', '&', '<', '>', '`', '$']))
        .then_some(suffix)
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
