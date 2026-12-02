use crate::storage::Storage;
use crate::usage::UsageMetadata;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

/// Official Vertex AI fallback string when a cached `thoughtSignature` is unavailable.
pub const FALLBACK_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

/// Maximum cached tool_call_id -> thoughtSignature mappings in RAM before pruning old entries.
const MAX_CACHE_ENTRIES: usize = 10_000;

/// Retention window (7 days) for SQLite-persisted signatures.
const SIGNATURE_TTL_SECS: i64 = 7 * 24 * 60 * 60;

/// Thread-safe, bounded, optionally SQLite-backed cache mapping `tool_call.id` -> `thoughtSignature`.
/// Reads are always served from the in-memory `DashMap` in nanoseconds; writes persist to SQLite
/// asynchronously on a blocking pool so zero disk I/O touches the HTTP streaming path.
#[derive(Clone, Default)]
pub struct ThoughtSignatureCache {
    store: Arc<DashMap<String, (String, Instant)>>,
    storage: Option<Storage>,
}

impl ThoughtSignatureCache {
    pub fn new() -> Self {
        Self {
            store: Arc::new(DashMap::new()),
            storage: None,
        }
    }

    /// Create a cache backed by SQLite, pre-loading recent signatures from disk.
    pub fn with_storage(storage: Storage) -> Self {
        let store = Arc::new(DashMap::new());
        if let Ok(rows) = storage.load_recent_thought_signatures(SIGNATURE_TTL_SECS, MAX_CACHE_ENTRIES)
        {
            let now = Instant::now();
            for (id, sig) in rows {
                store.insert(id, (sig, now));
            }
        }
        Self {
            store,
            storage: Some(storage),
        }
    }

    pub fn insert(&self, tool_call_id: String, signature: String) {
        if signature.trim().is_empty() {
            return;
        }
        if self.store.len() >= MAX_CACHE_ENTRIES {
            self.prune_oldest(MAX_CACHE_ENTRIES / 5);
        }
        self.store
            .insert(tool_call_id.clone(), (signature.clone(), Instant::now()));

        if let Some(storage) = self.storage.clone() {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || {
                    let _ = storage.upsert_thought_signature(&tool_call_id, &signature);
                });
            } else {
                let _ = storage.upsert_thought_signature(&tool_call_id, &signature);
            }
        }
    }

    pub fn get(&self, tool_call_id: &str) -> Option<String> {
        self.store
            .get(tool_call_id)
            .map(|entry| entry.value().0.clone())
    }

    pub fn get_or_fallback(&self, tool_call_id: &str) -> String {
        self.get(tool_call_id)
            .unwrap_or_else(|| FALLBACK_THOUGHT_SIGNATURE.to_string())
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }

    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    fn prune_oldest(&self, count: usize) {
        let mut entries: Vec<(String, Instant)> = self
            .store
            .iter()
            .map(|e| (e.key().clone(), e.value().1))
            .collect();
        entries.sort_by_key(|(_, ts)| *ts);
        for (key, _) in entries.into_iter().take(count) {
            self.store.remove(&key);
        }
    }
}

// ============================================================================
// Vertex AI Wire Types (CamelCase + snake_case aliases for resilient parsing)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VertexContent {
    pub role: String,
    pub parts: Vec<VertexPart>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct VertexPart {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought: Option<bool>,
    #[serde(alias = "thought_signature", skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
    #[serde(alias = "inline_data", skip_serializing_if = "Option::is_none")]
    pub inline_data: Option<VertexInlineData>,
    #[serde(alias = "file_data", skip_serializing_if = "Option::is_none")]
    pub file_data: Option<VertexFileData>,
    #[serde(alias = "function_call", skip_serializing_if = "Option::is_none")]
    pub function_call: Option<VertexFunctionCall>,
    #[serde(alias = "function_response", skip_serializing_if = "Option::is_none")]
    pub function_response: Option<VertexFunctionResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VertexInlineData {
    pub mime_type: String,
    pub data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VertexFileData {
    pub mime_type: String,
    pub file_uri: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VertexFunctionCall {
    pub name: String,
    #[serde(default)]
    pub args: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VertexFunctionResponse {
    pub name: String,
    pub response: Value,
}

#[derive(Debug)]
pub struct StreamTranslationState {
    pub response_id: String,
    pub model: String,
    pub created: u64,
    pub emitted_role: bool,
    pub tool_call_counter: usize,
    pub had_tool_calls: bool,
    pub include_usage: bool,
    pub last_usage: Option<UsageMetadata>,
}

impl StreamTranslationState {
    pub fn new(model: String, include_usage: bool) -> Self {
        Self {
            response_id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
            model,
            created: unix_timestamp(),
            emitted_role: false,
            tool_call_counter: 0,
            had_tool_calls: false,
            include_usage,
            last_usage: None,
        }
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_735_689_600)
}

// ============================================================================
// 1. OpenAI SSE & JSON Response Translation
// ============================================================================

pub fn translate_vertex_sse_to_openai_chunk(
    raw_sse_data: &str,
    cache: &ThoughtSignatureCache,
    state: &mut StreamTranslationState,
) -> Option<Value> {
    let trimmed = raw_sse_data.trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return None;
    }

    let payload: Value = serde_json::from_str(trimmed).ok()?;

    if let Some(usage) = extract_vertex_usage(&payload) {
        state.last_usage = Some(usage);
    }

    let candidate = payload.get("candidates").and_then(|c| c.get(0));
    let parts: Vec<VertexPart> = candidate
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| serde_json::from_value(p.clone()).ok())
        .unwrap_or_default();

    let mut delta_text = String::new();
    let mut openai_tool_calls: Vec<Value> = Vec::new();
    let mut carried_signature: Option<String> = None;

    for part in parts {
        if part.thought.unwrap_or(false) {
            if let Some(sig) = part.thought_signature.filter(|s| !s.is_empty()) {
                carried_signature = Some(sig);
            }
            continue;
        }

        if let Some(text) = part.text {
            delta_text.push_str(&text);
        }

        if let Some(fc) = part.function_call {
            let call_id = format!("call_{}", Uuid::new_v4().simple());
            let index = state.tool_call_counter;
            state.tool_call_counter += 1;
            state.had_tool_calls = true;

            let sig = part
                .thought_signature
                .filter(|s| !s.is_empty())
                .or_else(|| carried_signature.take());
            if let Some(sig) = sig {
                cache.insert(call_id.clone(), sig);
            }

            let args_obj = if fc.args.is_null() { json!({}) } else { fc.args };
            let args_str = serde_json::to_string(&args_obj).unwrap_or_else(|_| "{}".to_string());

            openai_tool_calls.push(json!({
                "index": index,
                "id": call_id,
                "type": "function",
                "function": {
                    "name": fc.name,
                    "arguments": args_str
                }
            }));
        }
    }

    let raw_finish = candidate
        .and_then(|c| c.get("finishReason"))
        .and_then(Value::as_str);

    let finish_reason = raw_finish.map(|reason| {
        if state.had_tool_calls {
            "tool_calls"
        } else {
            map_vertex_finish_reason(reason)
        }
    });

    if delta_text.is_empty() && openai_tool_calls.is_empty() && finish_reason.is_none() {
        return None;
    }

    let mut delta = Map::new();
    if !state.emitted_role {
        delta.insert("role".to_string(), Value::String("assistant".to_string()));
        state.emitted_role = true;
    }
    if !delta_text.is_empty() {
        delta.insert("content".to_string(), Value::String(delta_text));
    }
    if !openai_tool_calls.is_empty() {
        delta.insert("tool_calls".to_string(), Value::Array(openai_tool_calls));
    }

    Some(json!({
        "id": state.response_id,
        "object": "chat.completion.chunk",
        "created": state.created,
        "model": state.model,
        "choices": [{
            "index": 0,
            "delta": Value::Object(delta),
            "finish_reason": finish_reason
        }]
    }))
}

pub fn build_openai_usage_chunk(state: &StreamTranslationState) -> Option<Value> {
    if !state.include_usage {
        return None;
    }
    let usage = state.last_usage.as_ref()?;
    Some(json!({
        "id": state.response_id,
        "object": "chat.completion.chunk",
        "created": state.created,
        "model": state.model,
        "choices": [],
        "usage": vertex_usage_to_openai_json(usage)
    }))
}

pub fn translate_vertex_json_to_openai(
    payload: &Value,
    model: &str,
    cache: &ThoughtSignatureCache,
) -> (Value, Option<UsageMetadata>) {
    let usage = extract_vertex_usage(payload);
    let candidate = payload.get("candidates").and_then(|c| c.get(0));
    let parts: Vec<VertexPart> = candidate
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| serde_json::from_value(p.clone()).ok())
        .unwrap_or_default();

    let mut text_out = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut carried_signature: Option<String> = None;

    for part in parts {
        if part.thought.unwrap_or(false) {
            if let Some(sig) = part.thought_signature.filter(|s| !s.is_empty()) {
                carried_signature = Some(sig);
            }
            continue;
        }
        if let Some(text) = part.text {
            text_out.push_str(&text);
        }
        if let Some(fc) = part.function_call {
            let call_id = format!("call_{}", Uuid::new_v4().simple());
            let sig = part
                .thought_signature
                .filter(|s| !s.is_empty())
                .or_else(|| carried_signature.take());
            if let Some(sig) = sig {
                cache.insert(call_id.clone(), sig);
            }
            let args_obj = if fc.args.is_null() { json!({}) } else { fc.args };
            let args_str = serde_json::to_string(&args_obj).unwrap_or_else(|_| "{}".to_string());
            tool_calls.push(json!({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": fc.name,
                    "arguments": args_str
                }
            }));
        }
    }

    let raw_finish = candidate
        .and_then(|c| c.get("finishReason"))
        .and_then(Value::as_str)
        .unwrap_or("STOP");
    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else {
        map_vertex_finish_reason(raw_finish)
    };

    let mut message = Map::new();
    message.insert("role".to_string(), Value::String("assistant".to_string()));
    if text_out.is_empty() && !tool_calls.is_empty() {
        message.insert("content".to_string(), Value::Null);
    } else {
        message.insert("content".to_string(), Value::String(text_out));
    }
    if !tool_calls.is_empty() {
        message.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }

    let mut response = json!({
        "id": format!("chatcmpl-{}", Uuid::new_v4().simple()),
        "object": "chat.completion",
        "created": unix_timestamp(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason
        }]
    });

    if let Some(ref u) = usage {
        response["usage"] = vertex_usage_to_openai_json(u);
    }

    (response, usage)
}

fn map_vertex_finish_reason(reason: &str) -> &'static str {
    match reason {
        "STOP" => "stop",
        "MAX_TOKENS" => "length",
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => "content_filter",
        _ => "stop",
    }
}

pub fn extract_vertex_usage(payload: &Value) -> Option<UsageMetadata> {
    let meta = payload.get("usageMetadata")?;
    let prompt_tokens = meta.get("promptTokenCount").and_then(Value::as_u64);
    let output_tokens = meta.get("candidatesTokenCount").and_then(Value::as_u64);
    let total_tokens = meta.get("totalTokenCount").and_then(Value::as_u64);
    let cached_content_tokens = meta.get("cachedContentTokenCount").and_then(Value::as_u64);
    let reasoning_tokens = meta.get("thoughtsTokenCount").and_then(Value::as_u64);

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

fn vertex_usage_to_openai_json(usage: &UsageMetadata) -> Value {
    let prompt = usage.prompt_tokens.unwrap_or(0);
    let completion = usage.output_tokens.unwrap_or(0) + usage.reasoning_tokens.unwrap_or(0);
    let total = usage.total_tokens.unwrap_or(prompt + completion);
    let mut obj = json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    });
    if let Some(cached) = usage.cached_content_tokens {
        obj["prompt_tokens_details"] = json!({ "cached_tokens": cached });
    }
    if let Some(reasoning) = usage.reasoning_tokens {
        obj["completion_tokens_details"] = json!({ "reasoning_tokens": reasoning });
    }
    obj
}

// ============================================================================
// 2. OpenAI Request -> Vertex AI Request Translation
// ============================================================================

pub fn build_vertex_request_from_openai(
    openai_payload: &Value,
    cache: &ThoughtSignatureCache,
) -> Result<Value, String> {
    let messages = openai_payload
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "Missing or invalid `messages` array in request.".to_string())?;

    let (system_instruction, contents) = build_vertex_contents_from_openai(messages, cache);
    if contents.is_empty() {
        return Err("Request `messages` produced no valid user/model turns.".to_string());
    }

    let mut body = json!({
        "contents": contents
    });

    if let Some(sys) = system_instruction {
        body["systemInstruction"] = serde_json::to_value(sys)
            .map_err(|e| format!("Failed to serialize systemInstruction: {e}"))?;
    }

    let mut gen_cfg = Map::new();
    if let Some(temp) = openai_payload.get("temperature").and_then(Value::as_f64) {
        gen_cfg.insert("temperature".to_string(), json!(temp));
    }
    if let Some(top_p) = openai_payload.get("top_p").and_then(Value::as_f64) {
        gen_cfg.insert("topP".to_string(), json!(top_p));
    }
    if let Some(max_tok) = openai_payload
        .get("max_completion_tokens")
        .or_else(|| openai_payload.get("max_tokens"))
        .and_then(Value::as_u64)
    {
        gen_cfg.insert("maxOutputTokens".to_string(), json!(max_tok));
    }
    if let Some(stop) = openai_payload.get("stop") {
        let stops: Vec<String> = match stop {
            Value::String(s) if !s.is_empty() => vec![s.clone()],
            Value::Array(arr) => arr
                .iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect(),
            _ => Vec::new(),
        };
        if !stops.is_empty() {
            gen_cfg.insert("stopSequences".to_string(), json!(stops));
        }
    }
    if let Some(seed) = openai_payload.get("seed").and_then(Value::as_i64) {
        gen_cfg.insert("seed".to_string(), json!(seed));
    }
    if let Some(resp_fmt) = openai_payload.get("response_format") {
        if let Some(fmt_type) = resp_fmt.get("type").and_then(Value::as_str) {
            match fmt_type {
                "json_object" => {
                    gen_cfg.insert("responseMimeType".to_string(), json!("application/json"));
                }
                "json_schema" => {
                    gen_cfg.insert("responseMimeType".to_string(), json!("application/json"));
                    if let Some(schema) = resp_fmt
                        .get("json_schema")
                        .and_then(|js| js.get("schema"))
                    {
                        gen_cfg.insert("responseSchema".to_string(), sanitize_vertex_schema(schema));
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(effort) = openai_payload
        .get("reasoning_effort")
        .and_then(Value::as_str)
    {
        let level = match effort.trim().to_ascii_lowercase().as_str() {
            "minimal" | "low" => Some("LOW"),
            "medium" => Some("MEDIUM"),
            "high" | "xhigh" => Some("HIGH"),
            _ => None,
        };
        if let Some(lvl) = level {
            gen_cfg.insert("thinkingConfig".to_string(), json!({ "thinkingLevel": lvl }));
        }
    }
    if !gen_cfg.is_empty() {
        body["generationConfig"] = Value::Object(gen_cfg);
    }

    if let Some(tools) = openai_payload.get("tools").and_then(Value::as_array) {
        let mut declarations: Vec<Value> = Vec::new();
        for tool in tools {
            if tool.get("type").and_then(Value::as_str) != Some("function") {
                continue;
            }
            let Some(func) = tool.get("function") else {
                continue;
            };
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut decl = Map::new();
            decl.insert("name".to_string(), json!(name));
            if let Some(desc) = func.get("description").and_then(Value::as_str) {
                if !desc.is_empty() {
                    decl.insert("description".to_string(), json!(desc));
                }
            }
            if let Some(params) = func.get("parameters") {
                if !params.is_null() {
                    let sanitized = sanitize_vertex_schema(params);
                    if sanitized.is_object() {
                        decl.insert("parameters".to_string(), sanitized);
                    }
                }
            }
            declarations.push(Value::Object(decl));
        }

        if !declarations.is_empty() {
            body["tools"] = json!([{ "functionDeclarations": declarations }]);
        }
    }

    if let Some(tc) = openai_payload.get("tool_choice") {
        if let Some(fc_cfg) = translate_tool_choice(tc) {
            body["toolConfig"] = json!({ "functionCallingConfig": fc_cfg });
        }
    }

    Ok(body)
}

fn translate_tool_choice(tool_choice: &Value) -> Option<Value> {
    if let Some(mode_str) = tool_choice.as_str() {
        return match mode_str {
            "auto" => Some(json!({ "mode": "AUTO" })),
            "none" => Some(json!({ "mode": "NONE" })),
            "required" => Some(json!({ "mode": "ANY" })),
            _ => None,
        };
    }
    if let Some(name) = tool_choice
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
    {
        return Some(json!({
            "mode": "ANY",
            "allowedFunctionNames": [name]
        }));
    }
    None
}

pub fn build_vertex_contents_from_openai(
    openai_messages: &[Value],
    cache: &ThoughtSignatureCache,
) -> (Option<VertexContent>, Vec<VertexContent>) {
    let mut system_texts: Vec<String> = Vec::new();
    let mut contents: Vec<VertexContent> = Vec::new();
    let mut id_to_name = HashMap::<String, String>::new();

    for msg in openai_messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");

        match role {
            "system" | "developer" => {
                if let Some(text) = extract_text_content(msg.get("content")) {
                    if !text.trim().is_empty() {
                        system_texts.push(text);
                    }
                }
            }

            "user" => {
                let parts = extract_user_parts(msg.get("content"));
                if !parts.is_empty() {
                    push_merged_turn(&mut contents, "user", parts);
                }
            }

            "assistant" => {
                let mut parts: Vec<VertexPart> = Vec::new();

                if let Some(text) = extract_text_content(msg.get("content")) {
                    if !text.is_empty() {
                        parts.push(VertexPart {
                            text: Some(text),
                            ..Default::default()
                        });
                    }
                }

                if let Some(tool_calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for (idx, tc) in tool_calls.iter().enumerate() {
                        let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("");
                        let fn_obj = tc.get("function").unwrap_or(&Value::Null);
                        let name = fn_obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown_tool")
                            .to_string();
                        let args_val = match fn_obj.get("arguments") {
                            Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
                                .ok()
                                .filter(|v| v.is_object())
                                .unwrap_or_else(|| json!({})),
                            Some(Value::Object(map)) => Value::Object(map.clone()),
                            _ => json!({}),
                        };

                        if !call_id.is_empty() {
                            id_to_name.insert(call_id.to_string(), name.clone());
                        }

                        let inline_sig = tc
                            .get("extra_content")
                            .and_then(|e| e.get("google"))
                            .and_then(|g| {
                                g.get("thought_signature")
                                    .or_else(|| g.get("thoughtSignature"))
                            })
                            .or_else(|| tc.get("thought_signature"))
                            .or_else(|| tc.get("thoughtSignature"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .map(ToString::to_string);

                        let thought_signature = if let Some(sig) = inline_sig {
                            Some(sig)
                        } else if idx == 0 {
                            Some(cache.get_or_fallback(call_id))
                        } else {
                            cache.get(call_id)
                        };

                        parts.push(VertexPart {
                            thought_signature,
                            function_call: Some(VertexFunctionCall {
                                name,
                                args: args_val,
                            }),
                            ..Default::default()
                        });
                    }
                }

                if !parts.is_empty() {
                    push_merged_turn(&mut contents, "model", parts);
                }
            }

            "tool" | "function" => {
                let call_id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let fn_name = id_to_name
                    .get(call_id)
                    .cloned()
                    .or_else(|| {
                        msg.get("name")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                    })
                    .unwrap_or_else(|| "unknown_tool".to_string());
                let output_str = extract_text_content(msg.get("content")).unwrap_or_default();

                let response_obj = serde_json::from_str::<Value>(&output_str)
                    .ok()
                    .filter(|v| v.is_object())
                    .unwrap_or_else(|| json!({ "result": output_str }));

                let part = VertexPart {
                    function_response: Some(VertexFunctionResponse {
                        name: fn_name,
                        response: response_obj,
                    }),
                    ..Default::default()
                };

                push_merged_turn(&mut contents, "user", vec![part]);
            }

            _ => {}
        }
    }

    while contents.first().is_some_and(|c| c.role != "user") {
        contents.remove(0);
    }

    let system_instruction = if system_texts.is_empty() {
        None
    } else {
        Some(VertexContent {
            role: "user".to_string(),
            parts: vec![VertexPart {
                text: Some(system_texts.join("\n\n")),
                ..Default::default()
            }],
        })
    };

    (system_instruction, contents)
}

// ============================================================================
// 3. Anthropic `/v1/messages` <-> Vertex AI Translation (for Claude Code, etc.)
// ============================================================================

/// Convert an Anthropic `/v1/messages` request into a Vertex AI request body,
/// preserving `thoughtSignature` across `tool_use` / `tool_result` blocks.
pub fn build_vertex_request_from_anthropic(
    anthropic_payload: &Value,
    cache: &ThoughtSignatureCache,
) -> Result<Value, String> {
    let messages = anthropic_payload
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "Missing or invalid `messages` array in Anthropic request.".to_string())?;

    let mut contents: Vec<VertexContent> = Vec::new();
    let mut id_to_name = HashMap::<String, String>::new();

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let vertex_role = if role == "assistant" { "model" } else { "user" };
        let content = msg.get("content");

        let mut parts: Vec<VertexPart> = Vec::new();
        let mut tool_use_idx = 0usize;

        match content {
            Some(Value::String(s)) if !s.is_empty() => {
                parts.push(VertexPart {
                    text: Some(s.clone()),
                    ..Default::default()
                });
            }
            Some(Value::Array(blocks)) => {
                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                if !t.is_empty() {
                                    parts.push(VertexPart {
                                        text: Some(t.to_string()),
                                        ..Default::default()
                                    });
                                }
                            }
                        }
                        "image" => {
                            if let Some(src) = block.get("source") {
                                if src.get("type").and_then(Value::as_str) == Some("base64") {
                                    if let (Some(mime), Some(data)) = (
                                        src.get("media_type").and_then(Value::as_str),
                                        src.get("data").and_then(Value::as_str),
                                    ) {
                                        parts.push(VertexPart {
                                            inline_data: Some(VertexInlineData {
                                                mime_type: mime.to_string(),
                                                data: data.to_string(),
                                            }),
                                            ..Default::default()
                                        });
                                    }
                                }
                            }
                        }
                        "tool_use" => {
                            let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown_tool")
                                .to_string();
                            let args = block
                                .get("input")
                                .cloned()
                                .filter(|v| v.is_object())
                                .unwrap_or_else(|| json!({}));

                            if !id.is_empty() {
                                id_to_name.insert(id.to_string(), name.clone());
                            }

                            let thought_signature = if tool_use_idx == 0 {
                                Some(cache.get_or_fallback(id))
                            } else {
                                cache.get(id)
                            };
                            tool_use_idx += 1;

                            parts.push(VertexPart {
                                thought_signature,
                                function_call: Some(VertexFunctionCall { name, args }),
                                ..Default::default()
                            });
                        }
                        "tool_result" => {
                            let id = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let fn_name = id_to_name
                                .get(id)
                                .cloned()
                                .unwrap_or_else(|| "unknown_tool".to_string());
                            let output_str = extract_text_content(block.get("content"))
                                .unwrap_or_default();
                            let response_obj = serde_json::from_str::<Value>(&output_str)
                                .ok()
                                .filter(|v| v.is_object())
                                .unwrap_or_else(|| json!({ "result": output_str }));

                            parts.push(VertexPart {
                                function_response: Some(VertexFunctionResponse {
                                    name: fn_name,
                                    response: response_obj,
                                }),
                                ..Default::default()
                            });
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if !parts.is_empty() {
            push_merged_turn(&mut contents, vertex_role, parts);
        }
    }

    while contents.first().is_some_and(|c| c.role != "user") {
        contents.remove(0);
    }
    if contents.is_empty() {
        return Err("Anthropic request produced no valid turns.".to_string());
    }

    let mut body = json!({ "contents": contents });

    if let Some(sys_text) = extract_text_content(anthropic_payload.get("system")) {
        if !sys_text.trim().is_empty() {
            body["systemInstruction"] = json!({
                "role": "user",
                "parts": [{ "text": sys_text }]
            });
        }
    }

    let mut gen_cfg = Map::new();
    if let Some(max_tok) = anthropic_payload.get("max_tokens").and_then(Value::as_u64) {
        gen_cfg.insert("maxOutputTokens".to_string(), json!(max_tok));
    }
    if let Some(temp) = anthropic_payload.get("temperature").and_then(Value::as_f64) {
        gen_cfg.insert("temperature".to_string(), json!(temp));
    }
    if let Some(top_p) = anthropic_payload.get("top_p").and_then(Value::as_f64) {
        gen_cfg.insert("topP".to_string(), json!(top_p));
    }
    if let Some(stops) = anthropic_payload
        .get("stop_sequences")
        .and_then(Value::as_array)
    {
        let list: Vec<String> = stops
            .iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect();
        if !list.is_empty() {
            gen_cfg.insert("stopSequences".to_string(), json!(list));
        }
    }
    if !gen_cfg.is_empty() {
        body["generationConfig"] = Value::Object(gen_cfg);
    }

    if let Some(tools) = anthropic_payload.get("tools").and_then(Value::as_array) {
        let mut declarations = Vec::new();
        for tool in tools {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut decl = Map::new();
            decl.insert("name".to_string(), json!(name));
            if let Some(desc) = tool.get("description").and_then(Value::as_str) {
                if !desc.is_empty() {
                    decl.insert("description".to_string(), json!(desc));
                }
            }
            if let Some(schema) = tool.get("input_schema") {
                if !schema.is_null() {
                    let clean = sanitize_vertex_schema(schema);
                    if clean.is_object() {
                        decl.insert("parameters".to_string(), clean);
                    }
                }
            }
            declarations.push(Value::Object(decl));
        }
        if !declarations.is_empty() {
            body["tools"] = json!([{ "functionDeclarations": declarations }]);
        }
    }

    Ok(body)
}

/// Convert a Vertex AI `:generateContent` JSON response into an Anthropic `/v1/messages` response.
pub fn translate_vertex_json_to_anthropic(
    payload: &Value,
    model: &str,
    cache: &ThoughtSignatureCache,
) -> (Value, Option<UsageMetadata>) {
    let usage = extract_vertex_usage(payload);
    let candidate = payload.get("candidates").and_then(|c| c.get(0));
    let parts: Vec<VertexPart> = candidate
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| serde_json::from_value(p.clone()).ok())
        .unwrap_or_default();

    let mut content_blocks: Vec<Value> = Vec::new();
    let mut had_tool_use = false;
    let mut carried_signature: Option<String> = None;

    for part in parts {
        if part.thought.unwrap_or(false) {
            if let Some(sig) = part.thought_signature.filter(|s| !s.is_empty()) {
                carried_signature = Some(sig);
            }
            continue;
        }
        if let Some(text) = part.text {
            if !text.is_empty() {
                content_blocks.push(json!({ "type": "text", "text": text }));
            }
        }
        if let Some(fc) = part.function_call {
            had_tool_use = true;
            let tool_id = format!("toolu_{}", Uuid::new_v4().simple());
            let sig = part
                .thought_signature
                .filter(|s| !s.is_empty())
                .or_else(|| carried_signature.take());
            if let Some(sig) = sig {
                cache.insert(tool_id.clone(), sig);
            }
            let input_obj = if fc.args.is_object() { fc.args } else { json!({}) };
            content_blocks.push(json!({
                "type": "tool_use",
                "id": tool_id,
                "name": fc.name,
                "input": input_obj
            }));
        }
    }

    if content_blocks.is_empty() {
        content_blocks.push(json!({ "type": "text", "text": "" }));
    }

    let raw_finish = candidate
        .and_then(|c| c.get("finishReason"))
        .and_then(Value::as_str)
        .unwrap_or("STOP");
    let stop_reason = if had_tool_use {
        "tool_use"
    } else if raw_finish == "MAX_TOKENS" {
        "max_tokens"
    } else {
        "end_turn"
    };

    let input_tokens = usage.as_ref().and_then(|u| u.prompt_tokens).unwrap_or(0);
    let output_tokens = usage
        .as_ref()
        .map(|u| u.output_tokens.unwrap_or(0) + u.reasoning_tokens.unwrap_or(0))
        .unwrap_or(0);

    let response = json!({
        "id": format!("msg_{}", Uuid::new_v4().simple()),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }
    });

    (response, usage)
}

// ============================================================================
// Helpers & Recursive JSON Schema Sanitizer
// ============================================================================

fn push_merged_turn(contents: &mut Vec<VertexContent>, role: &str, mut parts: Vec<VertexPart>) {
    if let Some(last) = contents.last_mut() {
        if last.role == role {
            last.parts.append(&mut parts);
            return;
        }
    }
    contents.push(VertexContent {
        role: role.to_string(),
        parts,
    });
}

fn extract_text_content(content: Option<&Value>) -> Option<String> {
    let val = content?;
    if let Some(s) = val.as_str() {
        return Some(s.to_string());
    }
    if let Some(arr) = val.as_array() {
        let joined: Vec<&str> = arr
            .iter()
            .filter_map(|item| item.get("text").and_then(Value::as_str))
            .collect();
        if !joined.is_empty() {
            return Some(joined.join("\n"));
        }
    }
    None
}

fn extract_user_parts(content: Option<&Value>) -> Vec<VertexPart> {
    let Some(val) = content else {
        return Vec::new();
    };
    if let Some(s) = val.as_str() {
        return vec![VertexPart {
            text: Some(s.to_string()),
            ..Default::default()
        }];
    }
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };

    let mut parts = Vec::new();
    for item in arr {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        match item_type {
            "text" | "input_text" => {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    parts.push(VertexPart {
                        text: Some(t.to_string()),
                        ..Default::default()
                    });
                }
            }
            "image_url" => {
                let url = item
                    .get("image_url")
                    .and_then(|v| v.get("url").and_then(Value::as_str).or_else(|| v.as_str()));
                if let Some(url) = url {
                    if let Some((mime, b64)) = parse_data_uri(url) {
                        parts.push(VertexPart {
                            inline_data: Some(VertexInlineData {
                                mime_type: mime,
                                data: b64,
                            }),
                            ..Default::default()
                        });
                    } else if url.starts_with("gs://") || url.starts_with("https://") {
                        parts.push(VertexPart {
                            file_data: Some(VertexFileData {
                                mime_type: "image/png".to_string(),
                                file_uri: url.to_string(),
                            }),
                            ..Default::default()
                        });
                    }
                }
            }
            _ => {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    parts.push(VertexPart {
                        text: Some(t.to_string()),
                        ..Default::default()
                    });
                }
            }
        }
    }
    parts
}

fn parse_data_uri(uri: &str) -> Option<(String, String)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    if !meta.ends_with(";base64") {
        return None;
    }
    let mime = meta.trim_end_matches(";base64").trim();
    if mime.is_empty() || data.is_empty() {
        return None;
    }
    Some((mime.to_string(), data.to_string()))
}

pub fn sanitize_vertex_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };

    for union_key in ["anyOf", "oneOf"] {
        if let Some(variants) = obj.get(union_key).and_then(Value::as_array) {
            let non_null: Vec<&Value> = variants
                .iter()
                .filter(|v| v.get("type").and_then(Value::as_str) != Some("null"))
                .collect();
            let has_null = non_null.len() < variants.len();
            if non_null.len() == 1 {
                let mut inner = sanitize_vertex_schema(non_null[0]);
                if let Some(inner_map) = inner.as_object_mut() {
                    if has_null {
                        inner_map.insert("nullable".to_string(), Value::Bool(true));
                    }
                    if let Some(desc) = obj.get("description") {
                        inner_map
                            .entry("description".to_string())
                            .or_insert_with(|| desc.clone());
                    }
                }
                return inner;
            }
        }
    }

    let mut out = Map::new();
    const UNSUPPORTED_KEYS: &[&str] = &[
        "$schema",
        "$id",
        "$ref",
        "$defs",
        "definitions",
        "$comment",
        "additionalProperties",
        "default",
        "examples",
        "const",
        "strict",
        "propertyNames",
        "minProperties",
        "maxProperties",
        "uniqueItems",
        "patternProperties",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "readOnly",
        "writeOnly",
        "anyOf",
        "oneOf",
        "allOf",
    ];

    for (key, val) in obj {
        if UNSUPPORTED_KEYS.contains(&key.as_str()) {
            continue;
        }
        match key.as_str() {
            "type" => match val {
                Value::String(s) => {
                    out.insert("type".to_string(), Value::String(s.clone()));
                }
                Value::Array(arr) => {
                    let mut chosen: Option<String> = None;
                    let mut nullable = false;
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            if s == "null" {
                                nullable = true;
                            } else if chosen.is_none() {
                                chosen = Some(s.to_string());
                            }
                        }
                    }
                    if let Some(t) = chosen {
                        out.insert("type".to_string(), Value::String(t));
                    }
                    if nullable {
                        out.insert("nullable".to_string(), Value::Bool(true));
                    }
                }
                _ => {}
            },
            "properties" => {
                if let Some(props) = val.as_object() {
                    let mut clean_props = Map::new();
                    for (pk, pv) in props {
                        clean_props.insert(pk.clone(), sanitize_vertex_schema(pv));
                    }
                    if !clean_props.is_empty() {
                        out.insert("properties".to_string(), Value::Object(clean_props));
                    }
                }
            }
            "items" => {
                out.insert("items".to_string(), sanitize_vertex_schema(val));
            }
            "required" => {
                if let Some(req) = val.as_array() {
                    if !req.is_empty() {
                        out.insert("required".to_string(), Value::Array(req.clone()));
                    }
                }
            }
            _ => {
                out.insert(key.clone(), val.clone());
            }
        }
    }

    if let Some(const_val) = obj.get("const") {
        out.insert("enum".to_string(), Value::Array(vec![const_val.clone()]));
        if !out.contains_key("type") && const_val.is_string() {
            out.insert("type".to_string(), Value::String("string".to_string()));
        }
    }

    Value::Object(out)
}
