use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use reqwest::{header, Client, StatusCode};
use serde_json::{json, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::auth::TokenProvider;
use crate::config::{AppConfig, GoogleConfig, ThinkingLevel};
use crate::usage::UsageMetadata;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct ChatResult {
    pub text: String,
    pub usage: Option<UsageMetadata>,
    pub finish_reason: Option<String>,
    pub block_reason: Option<String>,
}

#[derive(Clone)]
pub struct VertexClient {
    http: Client,
    config: AppConfig,
    tokens: TokenProvider,
}

impl VertexClient {
    pub fn new(config: AppConfig) -> Result<Self> {
        let http = build_http_client()?;
        Ok(Self {
            http,
            config,
            tokens: TokenProvider::new(),
        })
    }

    pub async fn generate_stream(
        &self,
        history: &[ChatMessage],
        thinking: ThinkingLevel,
        text_tx: UnboundedSender<String>,
    ) -> Result<ChatResult> {
        let endpoint = build_endpoint(&self.config.google)?;
        let body = build_request(&self.config, history, thinking)?;
        let mut last_error = None;

        // Retry once on HTTP 401 by refreshing the cached ADC token.
        for attempt in 0..2 {
            let token = if attempt == 0 {
                self.tokens.get_token().await?
            } else {
                self.tokens.refresh_token().await?
            };

            let response = self
                .http
                .post(&endpoint)
                .bearer_auth(token)
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::ACCEPT, "text/event-stream")
                .header("x-goog-user-project", &self.config.google.project_id)
                .json(&body)
                .send()
                .await
                .context("Vertex AI request failed before receiving an HTTP response")?;

            if response.status() == StatusCode::UNAUTHORIZED && attempt == 0 {
                last_error = Some(
                    "Vertex AI returned HTTP 401; refreshed ADC token and retried once."
                        .to_string(),
                );
                continue;
            }

            if !response.status().is_success() {
                let status = response.status();
                let body_text = response
                    .text()
                    .await
                    .unwrap_or_else(|_| "<could not read error body>".into());
                bail!(format_vertex_error(
                    status,
                    &body_text,
                    &self.config.google.model_id
                ));
            }

            let is_sse = response
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.to_ascii_lowercase().contains("text/event-stream"));

            if !is_sse {
                let body_text = response
                    .text()
                    .await
                    .context("Could not read Vertex AI JSON response")?;
                let value: Value = serde_json::from_str(&body_text)
                    .context("Vertex AI returned neither an SSE stream nor valid JSON")?;
                let mut result = ChatResult::default();
                process_vertex_value(&value, &mut result, &text_tx);
                return Ok(result);
            }

            let mut stream = response.bytes_stream();
            let mut pending: Vec<u8> = Vec::new();
            let mut data_lines: Vec<String> = Vec::new();
            let mut result = ChatResult::default();

            while let Some(chunk) = stream.next().await {
                let bytes = chunk.context("Error while reading Vertex AI response stream")?;
                pending.extend_from_slice(&bytes);
                while let Some(newline) = pending.iter().position(|byte| *byte == b'\n') {
                    let line_bytes: Vec<u8> = pending.drain(..=newline).collect();
                    let line = String::from_utf8_lossy(&line_bytes);
                    let line = line.trim_end_matches(&['\r', '\n'][..]);
                    if line.is_empty() {
                        process_sse_event(&data_lines, &mut result, &text_tx)?;
                        data_lines.clear();
                    } else if let Some(data) = line.strip_prefix("data:") {
                        data_lines.push(data.trim_start().to_string());
                    }
                }
            }

            if !pending.is_empty() {
                let line = String::from_utf8_lossy(&pending);
                if let Some(data) = line.trim().strip_prefix("data:") {
                    data_lines.push(data.trim_start().to_string());
                }
            }
            if !data_lines.is_empty() {
                process_sse_event(&data_lines, &mut result, &text_tx)?;
            }
            return Ok(result);
        }

        bail!(last_error.unwrap_or_else(|| "Vertex AI authentication failed".to_string()))
    }
}

pub fn build_http_client() -> Result<Client> {
    Client::builder()
        .timeout(std::time::Duration::from_secs(240))
        .user_agent(concat!("neon-chat/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("Could not create HTTP client")
}

fn vertex_host(location: &str) -> String {
    if location == "global" {
        "https://aiplatform.googleapis.com".to_string()
    } else {
        format!("https://{location}-aiplatform.googleapis.com")
    }
}

/// Build the native Vertex AI Gemini streaming endpoint.
pub fn build_endpoint(config: &GoogleConfig) -> Result<String> {
    validate_project_id(&config.project_id)?;
    validate_location(&config.location)?;
    let model_id = config
        .model_id
        .as_deref()
        .context("No model ID configured. Run `neon-chat configure`.")?;
    validate_model_id(model_id)?;

    let host = vertex_host(&config.location);
    let encoded_model = urlencoding::encode(model_id);
    Ok(format!(
        "{host}/v1/projects/{}/locations/{}/publishers/google/models/{}:streamGenerateContent?alt=sse",
        config.project_id, config.location, encoded_model
    ))
}

/// Build the Vertex AI native OpenAI-compatible Chat Completions endpoint.
pub fn build_openai_endpoint(config: &GoogleConfig) -> Result<String> {
    validate_project_id(&config.project_id)?;
    validate_location(&config.location)?;

    let host = vertex_host(&config.location);
    Ok(format!(
        "{host}/v1/projects/{}/locations/{}/endpoints/openapi/chat/completions",
        config.project_id, config.location
    ))
}

/// Normalize an OpenAI `model` field into Vertex AI's `{publisher}/{model}` form.
pub fn normalize_openai_model(requested: &str, default_model: &str) -> Result<String> {
    let trimmed = requested.trim();
    let target = if trimmed.is_empty() {
        default_model.trim()
    } else {
        trimmed
    };
    if target.is_empty() {
        bail!("No model ID specified in request or configuration.");
    }

    if let Some((publisher, model)) = target.split_once('/') {
        if publisher.is_empty()
            || !publisher
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        {
            bail!("Invalid model publisher prefix: {publisher}");
        }
        validate_model_id(model)?;
        Ok(format!("{publisher}/{model}"))
    } else {
        validate_model_id(target)?;
        Ok(format!("google/{target}"))
    }
}

pub fn validate_project_id(project_id: &str) -> Result<()> {
    let valid = (6..=30).contains(&project_id.len())
        && project_id.as_bytes()[0].is_ascii_lowercase()
        && project_id
            .as_bytes()
            .last()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && project_id
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-');
    if !valid {
        bail!(
            "Invalid Google Cloud project ID syntax: expected 6-30 lowercase letters, digits or hyphens, beginning with a letter and ending with a letter or digit."
        );
    }
    Ok(())
}

pub fn validate_location(location: &str) -> Result<()> {
    if location.is_empty()
        || !location
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
    {
        bail!("Invalid location. Use `global` or a Vertex AI region such as `us-central1`.");
    }
    Ok(())
}

pub fn validate_model_id(model_id: &str) -> Result<()> {
    if model_id.is_empty()
        || model_id.len() > 128
        || !model_id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.' | b'@'))
    {
        bail!(
            "Invalid model ID syntax. Enter the exact publisher model ID, not a display name or full endpoint URL."
        );
    }
    Ok(())
}

pub fn build_request(
    config: &AppConfig,
    history: &[ChatMessage],
    thinking: ThinkingLevel,
) -> Result<Value> {
    // Vertex AI requires conversations to begin with a "user" turn.
    let first_user = history
        .iter()
        .position(|m| m.role != "assistant" && m.role != "model");
    let trimmed = match first_user {
        Some(idx) => &history[idx..],
        None => bail!("Conversation contains no user messages"),
    };

    let contents: Vec<Value> = trimmed
        .iter()
        .map(|message| {
            let role = if message.role == "assistant" || message.role == "model" {
                "model"
            } else {
                "user"
            };
            json!({"role": role, "parts": [{"text": &message.text}]})
        })
        .collect();

    let mut request = json!({
        "contents": contents,
        "generationConfig": {
            "temperature": config.generation.temperature,
            "maxOutputTokens": config.generation.max_output_tokens
        }
    });

    if !config.generation.system_instruction.trim().is_empty() {
        request["systemInstruction"] = json!({
            "parts": [{"text": &config.generation.system_instruction}]
        });
    }

    if let Some(level) = thinking.as_api_str() {
        request["generationConfig"]["thinkingConfig"] = json!({"thinkingLevel": level});
    }

    Ok(request)
}

pub fn process_sse_event(
    data_lines: &[String],
    result: &mut ChatResult,
    text_tx: &UnboundedSender<String>,
) -> Result<()> {
    if data_lines.is_empty() {
        return Ok(());
    }
    let data = data_lines.join("\n");
    if data.trim() == "[DONE]" {
        return Ok(());
    }
    let value: Value = serde_json::from_str(&data).with_context(|| {
        format!("Vertex AI returned an SSE data event that was not valid JSON: {data}")
    })?;

    process_vertex_value(&value, result, text_tx);
    Ok(())
}

pub fn process_vertex_value(
    value: &Value,
    result: &mut ChatResult,
    text_tx: &UnboundedSender<String>,
) {
    if let Some(block) = value
        .get("promptFeedback")
        .and_then(|v| v.get("blockReason"))
        .and_then(Value::as_str)
    {
        result.block_reason = Some(block.to_string());
    }

    if let Some(candidate) = value
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str) {
            result.finish_reason = Some(reason.to_string());
        }
        if let Some(parts) = candidate
            .get("content")
            .and_then(|v| v.get("parts"))
            .and_then(Value::as_array)
        {
            for part in parts {
                // Skip internal model thought parts so they are not mixed into assistant replies.
                let is_thought = part.get("thought").and_then(Value::as_bool).unwrap_or(false);
                if is_thought {
                    continue;
                }
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    result.text.push_str(text);
                    let _ = text_tx.send(text.to_string());
                }
            }
        }
    }

    if let Some(metadata) = value.get("usageMetadata") {
        result.usage = Some(UsageMetadata {
            prompt_tokens: metadata.get("promptTokenCount").and_then(Value::as_u64),
            output_tokens: metadata.get("candidatesTokenCount").and_then(Value::as_u64),
            total_tokens: metadata.get("totalTokenCount").and_then(Value::as_u64),
            cached_content_tokens: metadata
                .get("cachedContentTokenCount")
                .and_then(Value::as_u64),
            thoughts_tokens: metadata.get("thoughtsTokenCount").and_then(Value::as_u64),
        });
    }
}

fn format_vertex_error(status: StatusCode, body: &str, model_id: &Option<String>) -> String {
    let hint = match status.as_u16() {
        400 => "The request may contain an unsupported field, invalid generation setting, or incompatible model configuration.",
        401 => "ADC authentication was rejected. Run `gcloud auth application-default login`.",
        403 => "The identity may lack Vertex AI permissions, the API may be disabled, or billing/quota configuration may be incomplete.",
        404 => "The model ID, publisher path, project, or location may not exist or may not be available for this endpoint.",
        429 => "The project or model may have exceeded a quota or rate limit.",
        _ => "Check the Vertex AI API error details and project configuration.",
    };
    let model_note = model_id
        .as_deref()
        .map(|m| format!(" (model: {m})"))
        .unwrap_or_default();
    format!("Vertex AI returned HTTP {status}{model_note}. {hint}\nResponse: {body}")
}
