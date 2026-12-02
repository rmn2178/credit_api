use axum::http::{header, HeaderMap, HeaderValue};
use neon_chat::config::{AppConfig, CostConfig, GoogleConfig, ThinkingLevel};
use neon_chat::server::{extract_openai_usage, verify_api_key};
use neon_chat::storage::Storage;
use neon_chat::usage::{estimate_cost, UsageMetadata};
use neon_chat::vertex::{
    build_endpoint, build_openai_endpoint, build_request, normalize_openai_model,
    process_sse_event, validate_location, validate_model_id, validate_project_id, ChatMessage,
    ChatResult,
};
use serde_json::json;
use tokio::sync::mpsc;

#[test]
fn builds_global_and_regional_endpoints() {
    let global = GoogleConfig {
        project_id: "my-gcp-project-123".into(),
        location: "global".into(),
        model_id: Some("gemini-2.5-flash".into()),
        allowed_models: vec![],
    };
    assert_eq!(
        build_endpoint(&global).unwrap(),
        "https://aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/global/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        build_openai_endpoint(&global).unwrap(),
        "https://aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/global/endpoints/openapi/chat/completions"
    );

    let regional = GoogleConfig {
        project_id: "my-gcp-project-123".into(),
        location: "us-central1".into(),
        model_id: Some("gemini-2.5-pro".into()),
        allowed_models: vec![],
    };
    assert_eq!(
        build_endpoint(&regional).unwrap(),
        "https://us-central1-aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        build_openai_endpoint(&regional).unwrap(),
        "https://us-central1-aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/us-central1/endpoints/openapi/chat/completions"
    );
}

#[test]
fn validates_gcp_identifiers() {
    assert!(validate_project_id("valid-project-1").is_ok());
    assert!(validate_project_id("short").is_err());
    assert!(validate_project_id("1starts-with-digit").is_err());
    assert!(validate_project_id("ends-with-dash-").is_err());
    assert!(validate_project_id("HasUppercase").is_err());

    assert!(validate_location("global").is_ok());
    assert!(validate_location("asia-south1").is_ok());
    assert!(validate_location("").is_err());
    assert!(validate_location("us_central1").is_err());

    assert!(validate_model_id("gemini-2.5-flash").is_ok());
    assert!(validate_model_id("claude-sonnet-4@20250514").is_ok());
    assert!(validate_model_id("https://bad/url").is_err());
}

#[test]
fn normalizes_openai_model_names() {
    assert_eq!(
        normalize_openai_model("gemini-2.5-flash", "gemini-2.5-pro").unwrap(),
        "google/gemini-2.5-flash"
    );
    assert_eq!(
        normalize_openai_model("", "gemini-2.5-pro").unwrap(),
        "google/gemini-2.5-pro"
    );
    assert_eq!(
        normalize_openai_model("google/gemini-2.5-flash", "gemini-2.5-pro").unwrap(),
        "google/gemini-2.5-flash"
    );
    assert!(normalize_openai_model("", "").is_err());
}

#[test]
fn builds_request_and_strips_leading_assistant_turns() {
    let config = AppConfig::default();
    let history = vec![
        ChatMessage {
            role: "assistant".into(),
            text: "orphan reply".into(),
        },
        ChatMessage {
            role: "user".into(),
            text: "Hello".into(),
        },
        ChatMessage {
            role: "assistant".into(),
            text: "Hi there".into(),
        },
    ];

    let req_off = build_request(&config, &history, ThinkingLevel::Off).unwrap();
    let contents = req_off["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 2);
    assert_eq!(contents[0]["role"], "user");
    assert_eq!(contents[1]["role"], "model");
    assert!(req_off["generationConfig"].get("thinkingConfig").is_none());

    let req_high = build_request(&config, &history, ThinkingLevel::High).unwrap();
    assert_eq!(
        req_high["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "HIGH"
    );
}

#[test]
fn filters_thought_parts_and_extracts_usage_from_sse() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut result = ChatResult::default();
    let event = json!({
        "candidates": [{
            "finishReason": "STOP",
            "content": {
                "parts": [
                    {"thought": true, "text": "internal chain of thought"},
                    {"text": "Final answer."}
                ]
            }
        }],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 50,
            "thoughtsTokenCount": 200,
            "totalTokenCount": 350
        }
    });

    process_sse_event(&[event.to_string()], &mut result, &tx).unwrap();
    assert_eq!(result.text, "Final answer.");
    assert_eq!(rx.try_recv().unwrap(), "Final answer.");
    assert!(rx.try_recv().is_err());

    let usage = result.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(100));
    assert_eq!(usage.output_tokens, Some(50));
    assert_eq!(usage.thoughts_tokens, Some(200));
}

#[test]
fn estimates_cost_including_thinking_tokens() {
    let usage = UsageMetadata {
        prompt_tokens: Some(1_000_000),
        output_tokens: Some(500_000),
        thoughts_tokens: Some(500_000),
        total_tokens: Some(2_000_000),
        cached_content_tokens: None,
    };
    let cost_cfg = CostConfig {
        starting_credit_inr: 1000.0,
        input_per_million_usd: Some(2.0),
        output_per_million_usd: Some(10.0),
        usd_to_inr: 85.0,
        pricing_verified: true,
    };
    let est = estimate_cost(&usage, &cost_cfg).unwrap();
    // 1M * $2 + (0.5M + 0.5M) * $10 = $12.00
    assert!((est.usd - 12.0).abs() < 1e-9);
    assert!((est.inr - 1020.0).abs() < 1e-9);
}

#[test]
fn storage_persists_sessions_and_usage() {
    let storage = Storage::open_in_memory().unwrap();
    let s1 = storage.latest_or_create_session().unwrap();
    storage.add_message(s1, "user", "first").unwrap();
    storage.add_message(s1, "assistant", "reply").unwrap();
    assert_eq!(storage.recent_messages(s1, 10).unwrap().len(), 2);

    let s2 = storage.create_session("second").unwrap();
    assert_ne!(s1, s2);
    assert!(storage.recent_messages(s2, 10).unwrap().is_empty());

    let usage = UsageMetadata {
        prompt_tokens: Some(10),
        output_tokens: Some(20),
        thoughts_tokens: Some(5),
        total_tokens: Some(35),
        cached_content_tokens: Some(2),
    };
    storage
        .add_usage("google/gemini-2.5-flash", "api", &usage, None)
        .unwrap();
    let totals = storage.usage_totals().unwrap();
    assert_eq!(totals.requests, 1);
    assert_eq!(totals.prompt_tokens, 10);
    assert_eq!(totals.output_tokens, 20);
    assert_eq!(totals.thoughts_tokens, 5);
    assert_eq!(totals.cached_content_tokens, 2);
}

#[test]
fn verifies_local_api_keys_and_extracts_openai_usage() {
    let mut headers = HeaderMap::new();
    assert!(!verify_api_key(&headers, "nk-secret"));

    headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer nk-secret"),
    );
    assert!(verify_api_key(&headers, "nk-secret"));
    assert!(!verify_api_key(&headers, "nk-other"));

    let mut lower_headers = HeaderMap::new();
    lower_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("bearer nk-secret"),
    );
    assert!(verify_api_key(&lower_headers, "nk-secret"));

    let mut x_headers = HeaderMap::new();
    x_headers.insert("x-api-key", HeaderValue::from_static("nk-secret"));
    assert!(verify_api_key(&x_headers, "nk-secret"));

    let payload = json!({
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "completion_tokens_details": { "reasoning_tokens": 30 },
            "prompt_tokens_details": { "cached_tokens": 10 }
        }
    });
    let extracted = extract_openai_usage(&payload).unwrap();
    assert_eq!(extracted.prompt_tokens, Some(120));
    assert_eq!(extracted.output_tokens, Some(45));
    assert_eq!(extracted.thoughts_tokens, Some(30));
    assert_eq!(extracted.cached_content_tokens, Some(10));
}
