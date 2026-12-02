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
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::CorsLayer;

use crate::auth::TokenProvider;
use crate::config::{AppConfig, GoogleConfig};
use crate::storage::Storage;
use crate::thought_cache::{
    build_openai_usage_chunk, build_vertex_request_from_anthropic,
    build_vertex_request_from_openai, translate_vertex_json_to_anthropic,
    translate_vertex_json_to_openai, translate_vertex_sse_to_openai_chunk, StreamTranslationState,
    ThoughtSignatureCache,
};
use crate::usage::{self, UsageMetadata};

pub struct ServerState {
    pub config: AppConfig,
    pub http: reqwest::Client,
    pub tokens: TokenProvider,
    pub thought_cache: ThoughtSignatureCache,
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

/// Build an ultra-low-latency HTTP/2 + TCP_NODELAY pooled client for Vertex AI.
pub fn build_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(240))
        .pool_idle_timeout(Duration::from_secs(300))
        .pool_max_idle_per_host(16)
        .http2_keep_alive_interval(Duration::from_secs(20))
        .http2_keep_alive_while_idle(true)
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

pub fn resolve_vertex_model_id(requested: &str, default_model: &str) -> Result<String> {
    let raw = if requested.trim().is_empty() {
        default_model.trim()
    } else {
        requested.trim()
    };
    let clean = raw.strip_prefix("google/").unwrap_or(raw);
    validate_model_id(clean)?;
    Ok(clean.to_string())
}

pub fn build_vertex_native_endpoint(
    config: &GoogleConfig,
    model_id: &str,
    stream: bool,
) -> Result<String> {
    validate_project_id(&config.project_id)?;
    validate_location(&config.location)?;
    validate_model_id(model_id)?;

    let host = if config.location == "global" {
        "https://aiplatform.googleapis.com".to_string()
    } else {
        format!("https://{}-aiplatform.googleapis.com", config.location)
    };
    let encoded_model = urlencoding::encode(model_id);
    let suffix = if stream {
        "streamGenerateContent?alt=sse"
    } else {
        "generateContent"
    };

    Ok(format!(
        "{host}/v1/projects/{}/locations/{}/publishers/google/models/{encoded_model}:{suffix}",
        config.project_id, config.location
    ))
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/:model_id", get(model_detail_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub async fn run_server_with_shutdown(
    config: AppConfig,
    storage: Storage,
    shutdown_rx: oneshot::Receiver<()>,
    log_tx: Option<mpsc::UnboundedSender<String>>,
) -> Result<()> {
    validate_project_id(&config.google.project_id)?;
    validate_location(&config.google.location)?;

    let bind_addr = format!("{}:{}", config.server.host, config.server.port);
    let http = build_http_client()?;
    let tokens = TokenProvider::new(http.clone());
    let thought_cache = ThoughtSignatureCache::with_storage(storage.clone());
    let loaded_sigs = thought_cache.len();

    let refresher = tokens.spawn_background_refresher(log_tx.clone());

    let state = Arc::new(ServerState {
        config,
        http,
        tokens,
        thought_cache,
        storage,
        log_tx: log_tx.clone(),
    });

    let app = build_router(state);
    let listener = TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("Could not bind local API server to {bind_addr}"))?;

    if let Some(tx) = &log_tx {
        let _ = tx.send(format!(
            "HTTP/2 gateway listening on http://{bind_addr}/v1 (OpenAI + Anthropic, {loaded_sigs} cached signatures)"
        ));
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.await;
        })
        .await
        .context("Local API server exited with an error")?;

    refresher.abort();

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
    if !config.fallback_model.trim().is_empty() {
        set.insert(config.fallback_model.trim().to_string());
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
        "http2_pool": true,
        "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/models"],
        "thought_signature_cache_entries": state.thought_cache.len(),
        "project_id": state.config.google.project_id,
        "location": state.config.google.location,
        "default_model": state.config.google.default_model,
        "fallback_model": state.config.google.fallback_model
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
    Json(openai_payload): Json<Value>,
) -> Response {
    let started = Instant::now();

    if !verify_api_key(&headers, &state.config.server.api_key) {
        state.log("POST /v1/chat/completions -> 401 Unauthorized");
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid or missing API key. Pass Authorization: Bearer <api_key>.",
            "authentication_error",
        );
    }

    let requested_model = openai_payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let model_id =
        match resolve_vertex_model_id(requested_model, &state.config.google.default_model) {
            Ok(m) => m,
            Err(err) => {
                state.log(format!("Invalid model in request: {err}"));
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    err.to_string(),
                    "invalid_request_error",
                );
            }
        };

    let is_stream = openai_payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_usage = openai_payload
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let vertex_body = match build_vertex_request_from_openai(&openai_payload, &state.thought_cache)
    {
        Ok(body) => body,
        Err(err) => {
            state.log(format!("Translation error: {err}"));
            return openai_error(StatusCode::BAD_REQUEST, err, "invalid_request_error");
        }
    };

    let pre_upstream_us = started.elapsed().as_micros();
    let (upstream, effective_model) =
        match send_vertex_with_retry_and_fallback(&state, &model_id, &vertex_body, is_stream).await
        {
            Ok(pair) => pair,
            Err(err) => {
                state.log(format!("Upstream error ({model_id}): {err:#}"));
                return openai_error(
                    StatusCode::BAD_GATEWAY,
                    format!("Failed to reach Vertex AI: {err:#}"),
                    "api_connection_error",
                );
            }
        };

    let ttfb_ms = started.elapsed().as_millis();
    let upstream_status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);

    if !upstream_status.is_success() {
        let error_text = upstream
            .text()
            .await
            .unwrap_or_else(|_| "Could not read upstream error body".to_string());

        if error_text.contains("automated queries") || error_text.contains("/sorry/") {
            let friendly = "Google's network edge blocked this IP (automated queries / sorry page). Disable any VPN/proxy or switch networks and retry.";
            state.log(format!(
                "Blocked by Google edge ({upstream_status}): {friendly}"
            ));
            return openai_error(StatusCode::TOO_MANY_REQUESTS, friendly, "network_blocked");
        }

        state.log(format!(
            "POST /v1/chat/completions ({effective_model}) -> {upstream_status} ({ttfb_ms} ms)"
        ));
        return openai_error(upstream_status, error_text, "upstream_error");
    }

    state.log(format!(
        "POST /v1/chat/completions ({effective_model}, stream={is_stream}) -> 200 OK · TTFB {ttfb_ms} ms · proxy {pre_upstream_us} µs"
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
        let parsed: Value = match serde_json::from_str(&body_text) {
            Ok(v) => v,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_GATEWAY,
                    format!("Vertex AI returned invalid JSON: {err}"),
                    "upstream_error",
                );
            }
        };

        let (openai_resp, usage_meta) =
            translate_vertex_json_to_openai(&parsed, &effective_model, &state.thought_cache);
        if let Some(u) = usage_meta {
            record_usage_async(
                state.storage.clone(),
                effective_model,
                u,
                state.config.cost.clone(),
            );
        }
        return (StatusCode::OK, Json(openai_resp)).into_response();
    }

    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(64);
    let thought_cache = state.thought_cache.clone();
    let storage = state.storage.clone();
    let cost_config = state.config.cost.clone();
    let model_for_stream = effective_model;

    tokio::spawn(async move {
        let mut upstream_stream = upstream.bytes_stream();
        let mut pending: Vec<u8> = Vec::new();
        let mut data_lines: Vec<String> = Vec::new();
        let mut stream_state = StreamTranslationState::new(model_for_stream.clone(), include_usage);

        while let Some(chunk_res) = upstream_stream.next().await {
            match chunk_res {
                Ok(bytes) => {
                    pending.extend_from_slice(&bytes);
                    while let Some(nl) = pending.iter().position(|b| *b == b'\n') {
                        let line_bytes: Vec<u8> = pending.drain(..=nl).collect();
                        let line = String::from_utf8_lossy(&line_bytes);
                        let line = line.trim_end_matches(&['\r', '\n'][..]);
                        if line.is_empty() {
                            if !data_lines.is_empty() {
                                let joined = data_lines.join("\n");
                                data_lines.clear();
                                if let Some(chunk_json) = translate_vertex_sse_to_openai_chunk(
                                    &joined,
                                    &thought_cache,
                                    &mut stream_state,
                                ) {
                                    let frame = format!("data: {chunk_json}\n\n");
                                    if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                                        return;
                                    }
                                }
                            }
                        } else if let Some(data) = line.strip_prefix("data:") {
                            data_lines.push(data.trim_start().to_string());
                        }
                    }
                }
                Err(err) => {
                    let _ = tx.send(Err(std::io::Error::other(err.to_string()))).await;
                    return;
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
            let joined = data_lines.join("\n");
            if let Some(chunk_json) =
                translate_vertex_sse_to_openai_chunk(&joined, &thought_cache, &mut stream_state)
            {
                let frame = format!("data: {chunk_json}\n\n");
                let _ = tx.send(Ok(Bytes::from(frame))).await;
            }
        }

        if let Some(usage_chunk) = build_openai_usage_chunk(&stream_state) {
            let frame = format!("data: {usage_chunk}\n\n");
            let _ = tx.send(Ok(Bytes::from(frame))).await;
        }
        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;

        if let Some(usage_meta) = stream_state.last_usage {
            record_usage_async(storage, model_for_stream, usage_meta, cost_config);
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Anthropic-compatible `/v1/messages` endpoint (for Claude Code and Anthropic SDKs).
async fn anthropic_messages_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(anthropic_payload): Json<Value>,
) -> Response {
    let started = Instant::now();

    if !verify_api_key(&headers, &state.config.server.api_key) {
        state.log("POST /v1/messages -> 401 Unauthorized");
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid or missing API key. Pass x-api-key or Authorization: Bearer <api_key>.",
            "authentication_error",
        );
    }

    let requested_model = anthropic_payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    // Map Claude aliases from Claude Code cleanly to the configured default Vertex model
    let model_id = if requested_model.starts_with("claude-") || requested_model.trim().is_empty() {
        state.config.google.default_model.clone()
    } else {
        match resolve_vertex_model_id(requested_model, &state.config.google.default_model) {
            Ok(m) => m,
            Err(_) => state.config.google.default_model.clone(),
        }
    };

    let vertex_body =
        match build_vertex_request_from_anthropic(&anthropic_payload, &state.thought_cache) {
            Ok(body) => body,
            Err(err) => {
                state.log(format!("Anthropic translation error: {err}"));
                return openai_error(StatusCode::BAD_REQUEST, err, "invalid_request_error");
            }
        };

    let (upstream, effective_model) =
        match send_vertex_with_retry_and_fallback(&state, &model_id, &vertex_body, false).await {
            Ok(pair) => pair,
            Err(err) => {
                state.log(format!("Upstream error (/v1/messages, {model_id}): {err:#}"));
                return openai_error(
                    StatusCode::BAD_GATEWAY,
                    format!("Failed to reach Vertex AI: {err:#}"),
                    "api_connection_error",
                );
            }
        };

    let ttfb_ms = started.elapsed().as_millis();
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
            "POST /v1/messages ({effective_model}) -> {upstream_status} ({ttfb_ms} ms)"
        ));
        return openai_error(upstream_status, error_text, "upstream_error");
    }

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
    let parsed: Value = match serde_json::from_str(&body_text) {
        Ok(v) => v,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_GATEWAY,
                format!("Vertex AI returned invalid JSON: {err}"),
                "upstream_error",
            );
        }
    };

    let (anthropic_resp, usage_meta) =
        translate_vertex_json_to_anthropic(&parsed, &effective_model, &state.thought_cache);
    if let Some(u) = usage_meta {
        record_usage_async(
            state.storage.clone(),
            effective_model.clone(),
            u,
            state.config.cost.clone(),
        );
    }

    let wants_stream = anthropic_payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    state.log(format!(
        "POST /v1/messages ({effective_model}, stream={wants_stream}) -> 200 OK · {ttfb_ms} ms"
    ));

    if !wants_stream {
        return (StatusCode::OK, Json(anthropic_resp)).into_response();
    }

    // Emit valid Anthropic SSE framing from the translated message so Claude Code streaming works cleanly.
    let mut sse = String::new();
    let msg_start = json!({
        "type": "message_start",
        "message": {
            "id": anthropic_resp["id"],
            "type": "message",
            "role": "assistant",
            "model": anthropic_resp["model"],
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": { "input_tokens": anthropic_resp["usage"]["input_tokens"], "output_tokens": 0 }
        }
    });
    sse.push_str(&format!("event: message_start\ndata: {msg_start}\n\n"));

    if let Some(blocks) = anthropic_resp["content"].as_array() {
        for (idx, block) in blocks.iter().enumerate() {
            let btype = block.get("type").and_then(Value::as_str).unwrap_or("text");
            if btype == "tool_use" {
                let start = json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": { "type": "tool_use", "id": block["id"], "name": block["name"], "input": {} }
                });
                let partial = serde_json::to_string(&block["input"]).unwrap_or_else(|_| "{}".into());
                let delta = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "input_json_delta", "partial_json": partial }
                });
                let stop = json!({ "type": "content_block_stop", "index": idx });
                sse.push_str(&format!("event: content_block_start\ndata: {start}\n\n"));
                sse.push_str(&format!("event: content_block_delta\ndata: {delta}\n\n"));
                sse.push_str(&format!("event: content_block_stop\ndata: {stop}\n\n"));
            } else {
                let start = json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": { "type": "text", "text": "" }
                });
                let delta = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "text_delta", "text": block["text"] }
                });
                let stop = json!({ "type": "content_block_stop", "index": idx });
                sse.push_str(&format!("event: content_block_start\ndata: {start}\n\n"));
                sse.push_str(&format!("event: content_block_delta\ndata: {delta}\n\n"));
                sse.push_str(&format!("event: content_block_stop\ndata: {stop}\n\n"));
            }
        }
    }

    let msg_delta = json!({
        "type": "message_delta",
        "delta": { "stop_reason": anthropic_resp["stop_reason"], "stop_sequence": null },
        "usage": { "output_tokens": anthropic_resp["usage"]["output_tokens"] }
    });
    sse.push_str(&format!("event: message_delta\ndata: {msg_delta}\n\n"));
    sse.push_str("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from(sse))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn record_usage_async(
    storage: Storage,
    model_id: String,
    usage_meta: UsageMetadata,
    cost_config: crate::config::CostConfig,
) {
    tokio::task::spawn_blocking(move || {
        let cost = usage::estimate_cost_for_model(&model_id, &usage_meta, &cost_config);
        let _ = storage.add_usage(&model_id, &usage_meta, cost);
    });
}

/// Sends a Vertex AI request with automatic 401 token refresh, exponential backoff retry on
/// HTTP 429/503, and optional automatic failover to `config.google.fallback_model`.
async fn send_vertex_with_retry_and_fallback(
    state: &ServerState,
    primary_model: &str,
    payload: &Value,
    is_stream: bool,
) -> Result<(reqwest::Response, String)> {
    let primary_endpoint =
        build_vertex_native_endpoint(&state.config.google, primary_model, is_stream)?;
    let max_retries = state.config.google.max_retries.min(5);

    let mut resp =
        send_vertex_with_backoff(state, &primary_endpoint, payload, is_stream, max_retries).await?;

    let status = resp.status();
    if matches!(
        status,
        reqwest::StatusCode::TOO_MANY_REQUESTS | reqwest::StatusCode::SERVICE_UNAVAILABLE
    ) {
        let fallback = state.config.google.fallback_model.trim();
        if !fallback.is_empty() && fallback != primary_model {
            if let Ok(fallback_endpoint) =
                build_vertex_native_endpoint(&state.config.google, fallback, is_stream)
            {
                state.log(format!(
                    "Model {primary_model} returned HTTP {status}; failing over to {fallback}..."
                ));
                resp = send_vertex_with_backoff(state, &fallback_endpoint, payload, is_stream, 1)
                    .await?;
                return Ok((resp, fallback.to_string()));
            }
        }
    }

    Ok((resp, primary_model.to_string()))
}

async fn send_vertex_with_backoff(
    state: &ServerState,
    endpoint: &str,
    payload: &Value,
    is_stream: bool,
    max_retries: u32,
) -> Result<reqwest::Response> {
    let mut refreshed_auth = false;

    for attempt in 0..=max_retries {
        let token = if refreshed_auth {
            state.tokens.refresh_token().await?
        } else {
            state.tokens.get_token().await?
        };

        let mut req = state
            .http
            .post(endpoint)
            .bearer_auth(token.as_str())
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header("x-goog-user-project", &state.config.google.project_id)
            .json(payload);

        if is_stream {
            req = req.header(reqwest::header::ACCEPT, "text/event-stream");
        }

        let response = req
            .send()
            .await
            .context("HTTP request to Vertex AI failed")?;

        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED && !refreshed_auth {
            refreshed_auth = true;
            continue;
        }

        if matches!(
            status,
            reqwest::StatusCode::TOO_MANY_REQUESTS | reqwest::StatusCode::SERVICE_UNAVAILABLE
        ) && attempt < max_retries
        {
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .map(|secs| Duration::from_secs(secs.min(5)));
            let backoff = retry_after.unwrap_or_else(|| {
                let ms = 400u64.saturating_mul(1u64 << attempt.min(3));
                Duration::from_millis(ms)
            });
            state.log(format!(
                "Vertex AI returned HTTP {status}; retrying in {} ms (attempt {}/{})...",
                backoff.as_millis(),
                attempt + 1,
                max_retries
            ));
            tokio::time::sleep(backoff).await;
            continue;
        }

        return Ok(response);
    }

    bail!("Vertex AI request exhausted retries")
}
