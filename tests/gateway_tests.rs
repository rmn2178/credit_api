use axum::http::{header, HeaderMap, HeaderValue};
use neon_gateway::config::{CostConfig, GoogleConfig};
use neon_gateway::server::{
    build_openai_endpoint, extract_openai_usage, normalize_openai_model, validate_location,
    validate_model_id, validate_project_id, verify_api_key,
};
use neon_gateway::storage::Storage;
use neon_gateway::usage::{estimate_cost, UsageMetadata};
use serde_json::json;

#[test]
fn builds_global_and_regional_openai_endpoints() {
    let global = GoogleConfig {
        project_id: "my-gcp-project-123".into(),
        location: "global".into(),
        default_model: "gemini-2.5-flash".into(),
        extra_models: vec![],
    };
    assert_eq!(
        build_openai_endpoint(&global).unwrap(),
        "https://aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/global/endpoints/openapi/chat/completions"
    );

    let regional = GoogleConfig {
        project_id: "my-gcp-project-123".into(),
        location: "us-central1".into(),
        default_model: "gemini-2.5-pro".into(),
        extra_models: vec![],
    };
    assert_eq!(
        build_openai_endpoint(&regional).unwrap(),
        "https://us-central1-aiplatform.googleapis.com/v1/projects/my-gcp-project-123/locations/us-central1/endpoints/openapi/chat/completions"
    );
}

#[test]
fn validates_gcp_inputs() {
    assert!(validate_project_id("valid-project-1").is_ok());
    assert!(validate_project_id("short").is_err());
    assert!(validate_project_id("1digit-start").is_err());
    assert!(validate_project_id("HasCaps").is_err());

    assert!(validate_location("global").is_ok());
    assert!(validate_location("asia-south1").is_ok());
    assert!(validate_location("").is_err());

    assert!(validate_model_id("gemini-2.5-flash").is_ok());
    assert!(validate_model_id("gemini-4-neon").is_ok());
    assert!(validate_model_id("https://invalid/url").is_err());
}

#[test]
fn normalizes_model_names_for_vertex_openai() {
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
fn verifies_bearer_and_x_api_key_case_insensitively() {
    let mut headers = HeaderMap::new();
    assert!(!verify_api_key(&headers, "nk-secret"));

    headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer nk-secret"),
    );
    assert!(verify_api_key(&headers, "nk-secret"));
    assert!(!verify_api_key(&headers, "nk-wrong"));

    let mut lower = HeaderMap::new();
    lower.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("bearer nk-secret"),
    );
    assert!(verify_api_key(&lower, "nk-secret"));

    let mut x_key = HeaderMap::new();
    x_key.insert("x-api-key", HeaderValue::from_static("nk-secret"));
    assert!(verify_api_key(&x_key, "nk-secret"));
}

#[test]
fn extracts_usage_and_calculates_cost() {
    let payload = json!({
        "usage": {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 500_000,
            "total_tokens": 2_000_000,
            "completion_tokens_details": { "reasoning_tokens": 500_000 },
            "prompt_tokens_details": { "cached_tokens": 100 }
        }
    });
    let usage = extract_openai_usage(&payload).unwrap();
    assert_eq!(usage.prompt_tokens, Some(1_000_000));
    assert_eq!(usage.output_tokens, Some(500_000));
    assert_eq!(usage.reasoning_tokens, Some(500_000));
    assert_eq!(usage.cached_content_tokens, Some(100));

    let cost_cfg = CostConfig {
        starting_credit_inr: 1000.0,
        input_per_million_usd: Some(2.0),
        output_per_million_usd: Some(10.0),
        usd_to_inr: 85.0,
    };
    let est = estimate_cost(&usage, &cost_cfg).unwrap();
    assert!((est.usd - 12.0).abs() < 1e-9);
    assert!((est.inr - 1020.0).abs() < 1e-9);
}

#[test]
fn storage_records_and_resets_usage() {
    let storage = Storage::open_in_memory().unwrap();
    let usage = UsageMetadata {
        prompt_tokens: Some(100),
        output_tokens: Some(50),
        reasoning_tokens: Some(25),
        total_tokens: Some(175),
        cached_content_tokens: Some(10),
    };
    storage
        .add_usage("google/gemini-2.5-flash", &usage, None)
        .unwrap();
    let totals = storage.usage_totals().unwrap();
    assert_eq!(totals.requests, 1);
    assert_eq!(totals.prompt_tokens, 100);
    assert_eq!(totals.output_tokens, 50);
    assert_eq!(totals.reasoning_tokens, 25);
    assert_eq!(totals.cached_content_tokens, 10);

    storage.reset_usage().unwrap();
    assert_eq!(storage.usage_totals().unwrap().requests, 0);
}
