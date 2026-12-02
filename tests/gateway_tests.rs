use axum::http::{header, HeaderMap, HeaderValue};
use neon_gateway::config::{CostConfig, GoogleConfig};
use neon_gateway::server::{
    build_vertex_native_endpoint, resolve_vertex_model_id, validate_location, validate_model_id,
    validate_project_id, verify_api_key,
};
use neon_gateway::storage::Storage;
use neon_gateway::thought_cache::{
    build_openai_usage_chunk, build_vertex_contents_from_openai, build_vertex_request_from_openai,
    sanitize_vertex_schema, translate_vertex_json_to_openai,
    translate_vertex_sse_to_openai_chunk, StreamTranslationState, ThoughtSignatureCache,
    FALLBACK_THOUGHT_SIGNATURE,
};
use neon_gateway::usage::{estimate_cost, UsageMetadata};
use serde_json::json;

#[test]
fn builds_global_and_regional_native_vertex_endpoints() {
    let global = GoogleConfig {
        project_id: "my-gcp-project-123".into(),
        location: "global".into(),
        default_model: "gemini-4-neon".into(),
        extra_models: vec![],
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
        extra_models: vec![],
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
fn thought_signature_roundtrip_parallel_calls_and_cross_chunk_finish_reason() {
    let cache = ThoughtSignatureCache::new();
    let mut state = StreamTranslationState::new("gemini-4-neon".into(), true);

    // Chunk 1: thought part carries signature, followed by 2 parallel functionCalls (no finishReason yet)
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

    // Chunk 2: Vertex AI sends finishReason: "STOP" + usageMetadata with empty parts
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
    // Must emit "tool_calls" (NOT "stop") because earlier chunk had tool calls!
    assert_eq!(chunk2["choices"][0]["finish_reason"], "tool_calls");

    let usage_chunk = build_openai_usage_chunk(&state).expect("should emit usage chunk");
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 100);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 100);
    assert_eq!(
        usage_chunk["usage"]["completion_tokens_details"]["reasoning_tokens"],
        60
    );

    // Now simulate VS Code Copilot sending multi-turn history back with parallel tool results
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
    assert_eq!(contents.len(), 3); // user, model (2 calls), user (2 merged tool responses)
    assert_eq!(contents[1].role, "model");
    assert_eq!(
        contents[1].parts[0].thought_signature.as_deref(),
        Some("sig_abc123")
    );
    assert_eq!(contents[1].parts[1].thought_signature, None);
    assert_eq!(contents[2].role, "user");
    assert_eq!(contents[2].parts.len(), 2);
    // Non-object JSON array output must be wrapped in an object
    assert!(contents[2].parts[0]
        .function_response
        .as_ref()
        .unwrap()
        .response
        .is_object());
}

#[test]
fn falls_back_after_restart_and_merges_consecutive_turns() {
    let empty_cache = ThoughtSignatureCache::new();
    let messages = vec![
        json!({ "role": "assistant", "content": "orphan leading model turn" }),
        json!({ "role": "user", "content": "Part A" }),
        json!({ "role": "user", "content": "Part B" }),
        json!({
            "role": "assistant",
            "tool_calls": [
                { "id": "call_from_before_restart", "type": "function", "function": { "name": "glob", "arguments": "{}" } }
            ]
        }),
    ];
    let (_sys, contents) = build_vertex_contents_from_openai(&messages, &empty_cache);
    // Leading assistant turn stripped, two user turns merged -> [user, model]
    assert_eq!(contents.len(), 2);
    assert_eq!(contents[0].role, "user");
    assert_eq!(contents[0].parts.len(), 2);
    assert_eq!(
        contents[1].parts[0].thought_signature.as_deref(),
        Some(FALLBACK_THOUGHT_SIGNATURE)
    );
}

#[test]
fn sanitizes_openai_and_mcp_json_schemas_for_vertex() {
    let raw_schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": {
                "type": ["string", "null"],
                "default": ".",
                "description": "Target path"
            },
            "mode": {
                "anyOf": [
                    { "type": "string", "enum": ["fast", "deep"] },
                    { "type": "null" }
                ],
                "description": "Search mode"
            },
            "version": {
                "const": "v1"
            }
        },
        "required": ["path"]
    });

    let clean = sanitize_vertex_schema(&raw_schema);
    assert!(clean.get("$schema").is_none());
    assert!(clean.get("additionalProperties").is_none());
    assert_eq!(clean["properties"]["path"]["type"], "string");
    assert_eq!(clean["properties"]["path"]["nullable"], true);
    assert!(clean["properties"]["path"].get("default").is_none());
    assert_eq!(clean["properties"]["mode"]["type"], "string");
    assert_eq!(clean["properties"]["mode"]["nullable"], true);
    assert_eq!(clean["properties"]["version"]["enum"], json!(["v1"]));
}

#[test]
fn translates_tools_tool_choice_and_non_streaming_response() {
    let cache = ThoughtSignatureCache::new();
    let openai_req = json!({
        "model": "gemini-4-neon",
        "temperature": 0.2,
        "max_completion_tokens": 512,
        "reasoning_effort": "low",
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "Inspect this image" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
                ]
            }
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "glob",
                "description": "Find files",
                "parameters": { "type": "object", "additionalProperties": false, "properties": { "pattern": { "type": "string" } } }
            }
        }],
        "tool_choice": "required"
    });

    let vertex_body = build_vertex_request_from_openai(&openai_req, &cache).unwrap();
    assert_eq!(vertex_body["generationConfig"]["maxOutputTokens"], 512);
    assert_eq!(
        vertex_body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "LOW"
    );
    assert_eq!(
        vertex_body["toolConfig"]["functionCallingConfig"]["mode"],
        "ANY"
    );
    assert_eq!(
        vertex_body["contents"][0]["parts"][1]["inlineData"]["mimeType"],
        "image/png"
    );

    let vertex_resp = json!({
        "candidates": [{
            "finishReason": "STOP",
            "content": {
                "parts": [
                    { "thought": true, "text": "hidden" },
                    { "text": "Done!" }
                ]
            }
        }],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 20,
            "totalTokenCount": 80
        }
    });
    let (openai_resp, usage) = translate_vertex_json_to_openai(&vertex_resp, "gemini-4-neon", &cache);
    assert_eq!(openai_resp["choices"][0]["message"]["content"], "Done!");
    assert_eq!(openai_resp["choices"][0]["finish_reason"], "stop");
    let u = usage.unwrap();
    let cost = estimate_cost(
        &u,
        &CostConfig {
            starting_credit_inr: 0.0,
            input_per_million_usd: Some(2.0),
            output_per_million_usd: Some(10.0),
            usd_to_inr: 85.0,
        },
    )
    .unwrap();
    assert!(cost.usd > 0.0);

    let storage = Storage::open_in_memory().unwrap();
    storage.add_usage("gemini-4-neon", &u, Some(cost)).unwrap();
    assert_eq!(storage.usage_totals().unwrap().reasoning_tokens, 20);
}
