use crate::config::CostConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageMetadata {
    pub prompt_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub cached_content_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostEstimate {
    pub usd: f64,
    pub inr: f64,
}

/// Estimate USD and INR cost using global default rates.
pub fn estimate_cost(usage: &UsageMetadata, config: &CostConfig) -> Option<CostEstimate> {
    let input_rate = config.input_per_million_usd?;
    let output_rate = config.output_per_million_usd?;
    compute_cost(usage, input_rate, output_rate, config.usd_to_inr)
}

/// Estimate USD and INR cost checking per-model rates first, then falling back to global rates.
pub fn estimate_cost_for_model(
    model_id: &str,
    usage: &UsageMetadata,
    config: &CostConfig,
) -> Option<CostEstimate> {
    let clean = model_id.strip_prefix("google/").unwrap_or(model_id);
    if let Some(rate) = config
        .model_rates
        .get(model_id)
        .or_else(|| config.model_rates.get(clean))
    {
        return compute_cost(
            usage,
            rate.input_per_million_usd,
            rate.output_per_million_usd,
            config.usd_to_inr,
        );
    }
    estimate_cost(usage, config)
}

fn compute_cost(
    usage: &UsageMetadata,
    input_rate: f64,
    output_rate: f64,
    usd_to_inr: f64,
) -> Option<CostEstimate> {
    let input = usage.prompt_tokens? as f64;
    if usage.output_tokens.is_none() && usage.reasoning_tokens.is_none() {
        return None;
    }
    let billable_output =
        (usage.output_tokens.unwrap_or(0) + usage.reasoning_tokens.unwrap_or(0)) as f64;
    let usd = (input * input_rate / 1_000_000.0) + (billable_output * output_rate / 1_000_000.0);
    Some(CostEstimate {
        usd,
        inr: usd * usd_to_inr,
    })
}
