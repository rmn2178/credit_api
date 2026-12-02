use axum::http::{header, HeaderMap, HeaderValue};
use neon_gateway::config::{CostConfig, GoogleConfig, ModelRate};
use neon_gateway::server::{
    build_vertex_native_endpoint, resolve_vertex_model_id, validate_location, validate_model_id,
    validate_project_id, verify_api_key,
};
use neon_gateway::storage::Storage;
use neon_gateway::thought_cache::{
    build_openai_usage_chunk, build_vertex_contents_from_openai,
    build_vertex_request_from_anthropic, build_vertex_request_from_openai, sanitize_vertex_schema,
    translate_vertex_json_to_anthropic, translate_vertex_json_to_openai,
    translate_vertex_sse_to_openai_chunk, StreamTranslationState, ThoughtSignatureCache,
    FALLBACK_THOUGHT_SIGNATURE,
};
use neon_gateway::usage::estimate_cost_for_model;
use serde_json::json;
use std::collections::BTreeMap;

#[test]
fn builds_global_and_regional_native_vertex_endpoints() {
    let global = GoogleConfig {
        project_id: "my-gcp-project-123".into(),
        location: "global".into(),
        default_model: "gemini-4-neon".into(),
        fallback_model: String::new(),
        extra_models: vec![],
        max_retries: 2,
    };
    assert_eq!(
        build_vertex_native_endpoint(&global, "gemini-4-neon", true).unwrap(),
        "https://aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/global/publishers/google/models/gemini-4-neon:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        build_vertex_native_endpoint(&global, "gemini-4-neon", false).unwrap(),
        "https://aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/global/publishers/google/models/gemini-4-neon:generateContent"
    );

    let regional = GoogleConfig {
        project_id: "my-gcp-project-123".into(),
        location: "us-central1".into(),
        default_model: "gemini-2.5-pro".into(),
        fallback_model: "gemini-2.5-flash".into(),
        extra_models: vec![],
        max_retries: 2,
    };
    assert_eq!(
        build_vertex_native_endpoint(&regional, "gemini-2.5-pro", true).unwrap(),
        "https://us-central1-aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
}

#[test]
fn validates_inputs_and_resolves_models() {
    assert!(validate_project_id("valid-project-1").is_ok());
    assert!(validate_project_id("short").is_err());
    assert!(validate_location("global").is_ok());
    assert!(validate_location("asia-south1").is_ok());
    assert!(validate_model_id("gemini-4-neon").is_ok());
    assert!(validate_model_id("https://bad").is_err());

    assert_eq!(
        resolve_vertex_model_id("google/gemini-2.5-flash", "gemini-4-neon").unwrap(),
        "gemini-2.5-flash"
    );
    assert_eq!(
        resolve_vertex_model_id("", "gemini-4-neon").unwrap(),
        "gemini-4-neon"
    );
}

#[test]
fn verifies_bearer_and_x_api_key_case_insensitively() {
    let mut headers = HeaderMap::new();
    assert!(!verify_api_key(&headers, "nk-secret"));

    headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("bearer nk-secret"),
    );
    assert!(verify_api_key(&headers, "nk-secret"));

    let mut x_key = HeaderMap::new();
    x_key.insert("x-api-key", HeaderValue::from_static("nk-secret"));
    assert!(verify_api_key(&x_key, "nk-secret"));
}

#[test]
fn thought_signature_persists_across_restarts_via_sqlite() {
    let storage = Storage::open_in_memory().unwrap();
    let cache1 = ThoughtSignatureCache::with_storage(storage.clone());
    cache1.insert("call_persist_1".into(), "sig_from_disk_xyz".into());

    // Simulate a fresh cache created after app restart backed by the same SQLite DB
    let cache2 = ThoughtSignatureCache::with_storage(storage);
    assert_eq!(
        cache2.get("call_persist_1").as_deref(),
        Some("sig_from_disk_xyz")
    );
    assert_eq!(
        cache2.get_or_fallback("call_unknown"),
        FALLBACK_THOUGHT_SIGNATURE
    );
}

#[test]
fn thought_signature_roundtrip_parallel_calls_and_cross_chunk_finish_reason() {
    let cache = ThoughtSignatureCache::new();
    let mut state = StreamTranslationState::new("gemini-4-neon".into(), true);

    let sse1 = json!({
        "candidates": [{
            "content": {
                "parts": [
                    { "thought": true, "text": "planning...", "thoughtSignature": "sig_abc123" },
                    { "functionCall": { "name": "glob", "args": { "pattern": "*.rs" } } },
                    { "functionCall": { "name": "read_file", "args": { "path": "Cargo.toml" } } }
                ]
            }
        }]
    });

    let chunk1 = translate_vertex_sse_to_openai_chunk(&sse1.to_string(), &cache, &mut state)
        .expect("should emit tool_calls chunk");
    assert_eq!(chunk1["choices"][0]["delta"]["role"], "assistant");
    let tcs = chunk1["choices"][0]["delta"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(tcs.len(), 2);
    let id0 = tcs[0]["id"].as_str().unwrap().to_string();
    let id1 = tcs[1]["id"].as_str().unwrap().to_string();
    assert_eq!(cache.get(&id0).as_deref(), Some("sig_abc123"));
    assert_eq!(cache.get(&id1), None);

    let sse2 = json!({
        "candidates": [{ "finishReason": "STOP" }],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 40,
            "thoughtsTokenCount": 60,
            "totalTokenCount": 200
        }
    });
    let chunk2 = translate_vertex_sse_to_openai_chunk(&sse2.to_string(), &cache, &mut state)
        .expect("should emit finish chunk");
    assert_eq!(chunk2["choices"][0]["finish_reason"], "tool_calls");

    let usage_chunk = build_openai_usage_chunk(&state).expect("should emit usage chunk");
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 100);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 100);

    let messages = vec![
        json!({ "role": "system", "content": "Rule 1" }),
        json!({ "role": "developer", "content": "Rule 2" }),
        json!({ "role": "user", "content": "Find Cargo.toml" }),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [
                { "id": id0, "type": "function", "function": { "name": "glob", "arguments": "{\"pattern\":\"*.rs\"}" } },
                { "id": id1, "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}" } }
            ]
        }),
        json!({ "role": "tool", "tool_call_id": id0, "content": "[\"src/main.rs\"]" }),
        json!({ "role": "tool", "tool_call_id": id1, "content": "[package]\nname = \"neon-gateway\"" }),
    ];

    let (sys, contents) = build_vertex_contents_from_openai(&messages, &cache);
    assert_eq!(
        sys.unwrap().parts[0].text.as_deref(),
        Some("Rule 1\n\nRule 2")
    );
    assert_eq!(contents.len(), 3);
    assert_eq!(
        contents[1].parts[0].thought_signature.as_deref(),
        Some("sig_abc123")
    );
    assert_eq!(contents[2].parts.len(), 2);
}

#[test]
fn sanitizes_openai_and_mcp_json_schemas_for_vertex() {
    let raw_schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": { "type": ["string", "null"], "default": "." },
            "mode": {
                "anyOf": [
                    { "type": "string", "enum": ["fast", "deep"] },
                    { "type": "null" }
                ]
            }
        },
        "required": ["path"]
    });

    let clean = sanitize_vertex_schema(&raw_schema);
    assert!(clean.get("$schema").is_none());
    assert!(clean.get("additionalProperties").is_none());
    assert_eq!(clean["properties"]["path"]["type"], "string");
    assert_eq!(clean["properties"]["path"]["nullable"], true);
    assert_eq!(clean["properties"]["mode"]["nullable"], true);
}

#[test]
fn translates_anthropic_messages_and_per_model_pricing() {
    let cache = ThoughtSignatureCache::new();
    cache.insert("toolu_123".into(), "sig_claude_code".into());

    let anthropic_req = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "system": "You are Claude Code.",
        "messages": [
            { "role": "user", "content": "List files" },
            {
                "role": "assistant",
                "content": [
                    { "type": "tool_use", "id": "toolu_123", "name": "glob", "input": { "pattern": "*.rs" } }
                ]
            },
            {
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "toolu_123", "content": "src/main.rs" }
                ]
            }
        ]
    });

    let vertex_body = build_vertex_request_from_anthropic(&anthropic_req, &cache).unwrap();
    assert_eq!(
        vertex_body["contents"][1]["parts"][0]["thoughtSignature"],
        "sig_claude_code"
    );
    assert_eq!(
        vertex_body["contents"][2]["parts"][0]["functionResponse"]["name"],
        "glob"
    );

    let vertex_resp = json!({
        "candidates": [{
            "finishReason": "STOP",
            "content": { "parts": [{ "text": "Found src/main.rs" }] }
        }],
        "usageMetadata": {
            "promptTokenCount": 1_000_000,
            "candidatesTokenCount": 500_000,
            "thoughtsTokenCount": 500_000
        }
    });
    let (resp, usage) = translate_vertex_json_to_anthropic(&vertex_resp, "gemini-2.5-flash", &cache);
    assert_eq!(resp["content"][0]["text"], "Found src/main.rs");
    assert_eq!(resp["stop_reason"], "end_turn");

    let mut rates = BTreeMap::new();
    rates.insert(
        "gemini-2.5-flash".to_string(),
        ModelRate {
            input_per_million_usd: 0.30,
            output_per_million_usd: 2.50,
        },
    );
    let cost_cfg = CostConfig {
        starting_credit_inr: 0.0,
        input_per_million_usd: Some(5.0),
        output_per_million_usd: Some(20.0),
        usd_to_inr: 85.0,
        model_rates: rates,
    };
    let cost = estimate_cost_for_model("gemini-2.5-flash", &usage.unwrap(), &cost_cfg).unwrap();
    // Uses per-model rate: 1M * $0.30 + 1M * $2.50 = $2.80
    assert!((cost.usd - 2.80).abs() < 1e-9);

    // Also verify OpenAI translation still works
    let openai_req = json!({
        "model": "gemini-4-neon",
        "messages": [{ "role": "user", "content": "hi" }]
    });
    let vb = build_vertex_request_from_openai(&openai_req, &cache).unwrap();
    assert_eq!(vb["contents"][0]["role"], "user");
    let (oa, _) = translate_vertex_json_to_openai(&vertex_resp, "gemini-4-neon", &cache);
    assert_eq!(oa["choices"][0]["message"]["content"], "Found src/main.rs");
}
