use anyhow::{bail, Context, Result};
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::CorsLayer;

use crate::auth::TokenProvider;
use crate::config::{AppConfig, GoogleConfig};
use crate::storage::Storage;
use crate::usage::{self, UsageMetadata};

pub struct ServerState {
    pub config: AppConfig,
    pub http: reqwest::Client,
    pub tokens: TokenProvider,
    pub storage: Storage,
    pub log_tx: Option<mpsc::UnboundedSender<String>>,
}

impl ServerState {
    fn log(&self, message: impl Into<String>) {
        if let Some(tx) = &self.log_tx {
            let _ = tx.send(message.into());
        }
    }
}

pub fn build_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(240))
        .user_agent(concat!("neon-gateway/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("Could not create HTTP client")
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
            "Invalid Google Cloud project ID: expected 6-30 lowercase letters, digits, or hyphens starting with a letter."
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
        bail!("Invalid model ID syntax. Enter the exact Vertex AI publisher model ID.");
    }
    Ok(())
}

/// Build the Vertex AI native OpenAI-compatible Chat Completions endpoint.
pub fn build_openai_endpoint(config: &GoogleConfig) -> Result<String> {
    validate_project_id(&config.project_id)?;
    validate_location(&config.location)?;

    let host = if config.location == "global" {
        "https://aiplatform.googleapis.com".to_string()
    } else {
        format!("https://{}-aiplatform.googleapis.com", config.location)
    };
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
        bail!("No model ID specified in request or settings.");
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

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/:model_id", get(model_detail_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub async fn run_server_with_shutdown(
    config: AppConfig,
    storage: Storage,
    shutdown_rx: oneshot::Receiver<()>,
    log_tx: Option<mpsc::UnboundedSender<String>>,
) -> Result<()> {
    let _ = build_openai_endpoint(&config.google)?;
    let bind_addr = format!("{}:{}", config.server.host, config.server.port);
    let http = build_http_client()?;
    let tokens = TokenProvider::new(http.clone());

    let state = Arc::new(ServerState {
        config,
        http,
        tokens,
        storage,
        log_tx: log_tx.clone(),
    });

    let app = build_router(state);
    let listener = TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("Could not bind local API server to {bind_addr}"))?;

    if let Some(tx) = &log_tx {
        let _ = tx.send(format!("Gateway listening on http://{bind_addr}/v1"));
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.await;
        })
        .await
        .context("Local API server exited with an error")?;

    if let Some(tx) = &log_tx {
        let _ = tx.send("Gateway stopped.".to_string());
    }
    Ok(())
}

pub fn verify_api_key(headers: &HeaderMap, expected_key: &str) -> bool {
    if expected_key.is_empty() {
        return true;
    }
    if let Some(auth_value) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let mut parts = auth_value.trim().splitn(2, char::is_whitespace);
        if let (Some(scheme), Some(token)) = (parts.next(), parts.next()) {
            if scheme.eq_ignore_ascii_case("bearer") {
                return token.trim() == expected_key;
            }
        }
    }
    if let Some(api_key) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        return api_key.trim() == expected_key;
    }
    false
}

fn openai_error(status: StatusCode, message: impl Into<String>, err_type: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": status.as_u16()
            }
        })),
    )
        .into_response()
}

fn configured_models(config: &GoogleConfig) -> Vec<String> {
    let mut set = BTreeSet::new();
    if !config.default_model.trim().is_empty() {
        set.insert(config.default_model.trim().to_string());
    }
    for m in &config.extra_models {
        if !m.trim().is_empty() {
            set.insert(m.trim().to_string());
        }
    }
    set.into_iter().collect()
}

async fn health_handler(State(state): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "neon-gateway",
        "version": env!("CARGO_PKG_VERSION"),
        "project_id": state.config.google.project_id,
        "location": state.config.google.location,
        "default_model": state.config.google.default_model
    }))
}

async fn models_handler(State(state): State<Arc<ServerState>>, headers: HeaderMap) -> Response {
    if !verify_api_key(&headers, &state.config.server.api_key) {
        state.log("GET /v1/models -> 401 Unauthorized");
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid or missing API key. Pass Authorization: Bearer <api_key>.",
            "authentication_error",
        );
    }

    let data: Vec<Value> = configured_models(&state.config.google)
        .into_iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "google-vertex-ai"
            })
        })
        .collect();

    state.log(format!("GET /v1/models -> 200 OK ({} models)", data.len()));
    Json(json!({
        "object": "list",
        "data": data
    }))
    .into_response()
}

async fn model_detail_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
) -> Response {
    if !verify_api_key(&headers, &state.config.server.api_key) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid or missing API key.",
            "authentication_error",
        );
    }

    Json(json!({
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": "google-vertex-ai"
    }))
    .into_response()
}

async fn chat_completions_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(mut payload): Json<Value>,
) -> Response {
    if !verify_api_key(&headers, &state.config.server.api_key) {
        state.log("POST /v1/chat/completions -> 401 Unauthorized");
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid or missing API key. Pass Authorization: Bearer <api_key>.",
            "authentication_error",
        );
    }

    let endpoint = match build_openai_endpoint(&state.config.google) {
        Ok(url) => url,
        Err(err) => {
            state.log(format!("Config error: {err}"));
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Server configuration error: {err}"),
                "server_error",
            );
        }
    };

    let requested_model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let normalized_model =
        match normalize_openai_model(requested_model, &state.config.google.default_model) {
            Ok(model) => model,
            Err(err) => {
                state.log(format!("Invalid model in request: {err}"));
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    err.to_string(),
                    "invalid_request_error",
                );
            }
        };

    let is_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), Value::String(normalized_model.clone()));
        if is_stream {
            if matches!(obj.get("stream_options"), None | Some(Value::Null)) {
                obj.insert("stream_options".to_string(), json!({"include_usage": true}));
            }
        } else if matches!(obj.get("stream_options"), Some(Value::Null)) {
            obj.remove("stream_options");
        }
    } else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "Request body must be a JSON object.",
            "invalid_request_error",
        );
    }

    let upstream = match send_vertex_openai_request(&state, &endpoint, &payload).await {
        Ok(resp) => resp,
        Err(err) => {
            state.log(format!("Upstream error ({normalized_model}): {err:#}"));
            return openai_error(
                StatusCode::BAD_GATEWAY,
                format!("Failed to reach Vertex AI: {err:#}"),
                "api_connection_error",
            );
        }
    };

    let upstream_status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);

    if !upstream_status.is_success() {
        let error_text = upstream
            .text()
            .await
            .unwrap_or_else(|_| "Could not read upstream error body".to_string());

        if error_text.contains("automated queries") || error_text.contains("/sorry/") {
            let friendly = "Google's network edge blocked this IP (automated queries / sorry page). Disable any VPN/proxy or switch networks and retry.";
            state.log(format!("Blocked by Google edge ({upstream_status}): {friendly}"));
            return openai_error(StatusCode::TOO_MANY_REQUESTS, friendly, "network_blocked");
        }

        state.log(format!(
            "POST /v1/chat/completions ({normalized_model}) -> {upstream_status}"
        ));
        if let Ok(parsed) = serde_json::from_str::<Value>(&error_text) {
            return (upstream_status, Json(parsed)).into_response();
        }
        return openai_error(upstream_status, error_text, "upstream_error");
    }

    state.log(format!(
        "POST /v1/chat/completions ({normalized_model}, stream={is_stream}) -> 200 OK"
    ));

    if !is_stream {
        let body_text = match upstream.text().await {
            Ok(text) => text,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_GATEWAY,
                    format!("Could not read Vertex AI response body: {err}"),
                    "api_connection_error",
                );
            }
        };
        if let Ok(parsed) = serde_json::from_str::<Value>(&body_text) {
            if let Some(usage_meta) = extract_openai_usage(&parsed) {
                let cost = usage::estimate_cost(&usage_meta, &state.config.cost);
                let _ = state.storage.add_usage(&normalized_model, &usage_meta, cost);
            }
            return (upstream_status, Json(parsed)).into_response();
        }
        return Response::builder()
            .status(upstream_status)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body_text))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    // Streaming SSE passthrough with zero buffering delay + passive usage capture.
    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(32);
    let storage = state.storage.clone();
    let cost_config = state.config.cost.clone();
    let model_for_log = normalized_model;

    tokio::spawn(async move {
        let mut upstream_stream = upstream.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut last_usage: Option<UsageMetadata> = None;

        while let Some(chunk_res) = upstream_stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    scan_sse_for_usage(&mut line_buf, &chunk, &mut last_usage);
                    if tx.send(Ok(chunk)).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = tx.send(Err(std::io::Error::other(err.to_string()))).await;
                    break;
                }
            }
        }

        if !line_buf.is_empty() {
            scan_sse_line(&line_buf, &mut last_usage);
        }

        if let Some(usage_meta) = last_usage {
            let cost = usage::estimate_cost(&usage_meta, &cost_config);
            let _ = storage.add_usage(&model_for_log, &usage_meta, cost);
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn send_vertex_openai_request(
    state: &ServerState,
    endpoint: &str,
    payload: &Value,
) -> Result<reqwest::Response> {
    for attempt in 0..2 {
        let token = if attempt == 0 {
            state.tokens.get_token().await?
        } else {
            state.tokens.refresh_token().await?
        };

        let response = state
            .http
            .post(endpoint)
            .bearer_auth(token)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header("x-goog-user-project", &state.config.google.project_id)
            .json(payload)
            .send()
            .await
            .context("HTTP request to Vertex AI OpenAI endpoint failed")?;

        if response.status() == reqwest::StatusCode::UNAUTHORIZED && attempt == 0 {
            continue;
        }
        return Ok(response);
    }

    bail!("Vertex AI authentication failed after token refresh")
}

fn scan_sse_for_usage(line_buf: &mut Vec<u8>, chunk: &[u8], last_usage: &mut Option<UsageMetadata>) {
    line_buf.extend_from_slice(chunk);
    while let Some(pos) = line_buf.iter().position(|b| *b == b'\n') {
        let line_bytes: Vec<u8> = line_buf.drain(..=pos).collect();
        scan_sse_line(&line_bytes, last_usage);
    }
}

fn scan_sse_line(line_bytes: &[u8], last_usage: &mut Option<UsageMetadata>) {
    let line = String::from_utf8_lossy(line_bytes);
    let trimmed = line.trim();
    if let Some(data) = trimmed.strip_prefix("data:") {
        let data = data.trim();
        if data == "[DONE]" || data.is_empty() {
            return;
        }
        if let Ok(value) = serde_json::from_str::<Value>(data) {
            if let Some(usage) = extract_openai_usage(&value) {
                *last_usage = Some(usage);
            }
        }
    }
}

pub fn extract_openai_usage(value: &Value) -> Option<UsageMetadata> {
    let usage = value.get("usage")?;
    if usage.is_null() {
        return None;
    }
    let prompt_tokens = usage.get("prompt_tokens").and_then(Value::as_u64);
    let output_tokens = usage.get("completion_tokens").and_then(Value::as_u64);
    let total_tokens = usage.get("total_tokens").and_then(Value::as_u64);
    let cached_content_tokens = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64);
    let reasoning_tokens = usage
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64);

    if prompt_tokens.is_none() && output_tokens.is_none() && total_tokens.is_none() {
        return None;
    }

    Some(UsageMetadata {
        prompt_tokens,
        output_tokens,
        total_tokens,
        cached_content_tokens,
        reasoning_tokens,
    })
}
