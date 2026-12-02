use crate::config::CostConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageMetadata {
    pub prompt_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub cached_content_tokens: Option<u64>,
    pub thoughts_tokens: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostEstimate {
    pub usd: f64,
    pub inr: f64,
}

/// Estimate USD and INR cost from token counts and user-configured rates.
/// Thinking tokens (`thoughts_tokens`) are billed at the output token rate on Vertex AI.
pub fn estimate_cost(usage: &UsageMetadata, config: &CostConfig) -> Option<CostEstimate> {
    let input_rate = config.input_per_million_usd?;
    let output_rate = config.output_per_million_usd?;
    let input = usage.prompt_tokens? as f64;
    if usage.output_tokens.is_none() && usage.thoughts_tokens.is_none() {
        return None;
    }
    let billable_output =
        (usage.output_tokens.unwrap_or(0) + usage.thoughts_tokens.unwrap_or(0)) as f64;
    let usd = (input * input_rate / 1_000_000.0) + (billable_output * output_rate / 1_000_000.0);
    Some(CostEstimate {
        usd,
        inr: usd * config.usd_to_inr,
    })
}
