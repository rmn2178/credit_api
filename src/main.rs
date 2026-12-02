#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use neon_gateway::auth;
use neon_gateway::config::{generate_api_key, AppConfig, ConfigPaths};
use neon_gateway::server::{
    self, build_http_client, validate_location, validate_model_id, validate_project_id,
};
use neon_gateway::storage::{Storage, UsageTotals};
use serde_json::json;
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([920.0, 680.0])
            .with_min_inner_size([740.0, 520.0])
            .with_title("NEON GATEWAY — Local Vertex AI Endpoint for Any IDE"),
        ..Default::default()
    };

    eframe::run_native(
        "NEON GATEWAY",
        options,
        Box::new(|cc| Ok(Box::new(GatewayDesktopApp::new(cc)))),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Gateway,
    IdeSetup,
    Settings,
}

enum UiEvent {
    Log(String),
    GatewayExited(Result<(), String>),
    CheckResult(Result<String, String>),
}

struct GatewayDesktopApp {
    rt: Runtime,
    paths: Option<ConfigPaths>,
    storage: Option<Storage>,
    config: AppConfig,
    tab: Tab,

    gateway_running: bool,
    shutdown_tx: Option<oneshot::Sender<()>>,
    show_api_key: bool,
    logs: Vec<String>,

    // Settings form inputs
    project_id_input: String,
    location_input: String,
    default_model_input: String,
    extra_models_input: String,
    host_input: String,
    port_input: String,
    api_key_input: String,
    auto_start_input: bool,
    starting_credit_input: String,
    input_price_input: String,
    output_price_input: String,
    usd_to_inr_input: String,

    banner_ok: bool,
    banner_msg: String,
    usage_totals: UsageTotals,

    ui_tx: mpsc::UnboundedSender<UiEvent>,
    ui_rx: mpsc::UnboundedReceiver<UiEvent>,
}

impl GatewayDesktopApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());

        let rt = Runtime::new().expect("Failed to create Tokio runtime");
        let (ui_tx, ui_rx) = mpsc::unbounded_channel();
        let mut logs = Vec::new();

        let (paths, config, storage, usage_totals, banner_ok, banner_msg) =
            match ConfigPaths::discover() {
                Ok(p) => {
                    let cfg = match AppConfig::load_or_default(&p) {
                        Ok(c) => c,
                        Err(e) => {
                            logs.push(format!("Config load error: {e:#}"));
                            AppConfig::default()
                        }
                    };
                    match Storage::open(&p.database) {
                        Ok(st) => {
                            let totals = st.usage_totals().unwrap_or_default();
                            logs.push(format!("Config: {}", p.config_file.display()));
                            if let Some(adc) = auth::find_adc_file() {
                                logs.push(format!("ADC file detected: {}", adc.display()));
                            } else {
                                logs.push("No local ADC file found; will fall back to gcloud CLI.".to_string());
                            }
                            (
                                Some(p),
                                cfg,
                                Some(st),
                                totals,
                                true,
                                "Ready. Copy your endpoint into any IDE.".to_string(),
                            )
                        }
                        Err(e) => {
                            let msg = format!("Database error: {e:#}");
                            logs.push(msg.clone());
                            (Some(p), cfg, None, UsageTotals::default(), false, msg)
                        }
                    }
                }
                Err(e) => {
                    let msg = format!("Could not initialize app directories: {e:#}");
                    logs.push(msg.clone());
                    (
                        None,
                        AppConfig::default(),
                        None,
                        UsageTotals::default(),
                        false,
                        msg,
                    )
                }
            };

        let needs_setup = config.google.project_id.trim().is_empty()
            || config.google.default_model.trim().is_empty();

        let mut app = Self {
            rt,
            paths,
            storage,
            tab: if needs_setup {
                Tab::Settings
            } else {
                Tab::Gateway
            },
            gateway_running: false,
            shutdown_tx: None,
            show_api_key: false,
            logs,
            project_id_input: String::new(),
            location_input: String::new(),
            default_model_input: String::new(),
            extra_models_input: String::new(),
            host_input: String::new(),
            port_input: String::new(),
            api_key_input: String::new(),
            auto_start_input: config.server.auto_start,
            starting_credit_input: String::new(),
            input_price_input: String::new(),
            output_price_input: String::new(),
            usd_to_inr_input: String::new(),
            banner_ok,
            banner_msg,
            usage_totals,
            ui_tx,
            ui_rx,
            config,
        };
        app.sync_form_from_config();

        if !needs_setup && app.config.server.auto_start {
            app.start_gateway();
        }
        app
    }

    fn sync_form_from_config(&mut self) {
        self.project_id_input = self.config.google.project_id.clone();
        self.location_input = self.config.google.location.clone();
        self.default_model_input = self.config.google.default_model.clone();
        self.extra_models_input = self.config.google.extra_models.join(", ");
        self.host_input = self.config.server.host.clone();
        self.port_input = self.config.server.port.to_string();
        self.api_key_input = self.config.server.api_key.clone();
        self.auto_start_input = self.config.server.auto_start;
        self.starting_credit_input = format!("{:.2}", self.config.cost.starting_credit_inr);
        self.input_price_input = self
            .config
            .cost
            .input_per_million_usd
            .map(|v| v.to_string())
            .unwrap_or_default();
        self.output_price_input = self
            .config
            .cost
            .output_per_million_usd
            .map(|v| v.to_string())
            .unwrap_or_default();
        self.usd_to_inr_input = format!("{:.2}", self.config.cost.usd_to_inr);
    }

    fn base_url(&self) -> String {
        format!(
            "http://{}:{}/v1",
            self.config.server.host, self.config.server.port
        )
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        self.logs.push(msg.into());
        if self.logs.len() > 250 {
            let drain = self.logs.len() - 250;
            self.logs.drain(..drain);
        }
    }

    fn set_banner(&mut self, ok: bool, msg: impl Into<String>) {
        self.banner_ok = ok;
        self.banner_msg = msg.into();
    }

    fn refresh_usage(&mut self) {
        if let Some(storage) = &self.storage {
            if let Ok(totals) = storage.usage_totals() {
                self.usage_totals = totals;
            }
        }
    }

    fn save_settings(&mut self) {
        let project_id = self.project_id_input.trim().to_string();
        let location = self.location_input.trim().to_string();
        let default_model = self.default_model_input.trim().to_string();
        let host = self.host_input.trim().to_string();

        if let Err(err) = validate_project_id(&project_id) {
            self.set_banner(false, err.to_string());
            return;
        }
        if let Err(err) = validate_location(&location) {
            self.set_banner(false, err.to_string());
            return;
        }
        if let Err(err) = validate_model_id(&default_model) {
            self.set_banner(false, err.to_string());
            return;
        }
        let port: u16 = match self.port_input.trim().parse::<u16>() {
            Ok(p) if p > 0 => p,
            _ => {
                self.set_banner(false, "Port must be between 1 and 65535.");
                return;
            }
        };
        if host.is_empty() {
            self.set_banner(false, "Host cannot be empty (use 127.0.0.1).");
            return;
        }

        let starting_credit: f64 = match self.starting_credit_input.trim().parse::<f64>() {
            Ok(v) if v.is_finite() && v >= 0.0 => v,
            _ => {
                self.set_banner(false, "Starting credit must be a non-negative number.");
                return;
            }
        };
        let input_price = match parse_optional_non_neg(&self.input_price_input) {
            Ok(v) => v,
            Err(msg) => {
                self.set_banner(false, msg);
                return;
            }
        };
        let output_price = match parse_optional_non_neg(&self.output_price_input) {
            Ok(v) => v,
            Err(msg) => {
                self.set_banner(false, msg);
                return;
            }
        };
        let usd_to_inr: f64 = match self.usd_to_inr_input.trim().parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => v,
            _ => {
                self.set_banner(false, "USD-to-INR rate must be a positive number.");
                return;
            }
        };

        let extra_models: Vec<String> = self
            .extra_models_input
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let api_key = if self.api_key_input.trim().is_empty() {
            generate_api_key()
        } else {
            self.api_key_input.trim().to_string()
        };

        self.config.google.project_id = project_id;
        self.config.google.location = location;
        self.config.google.default_model = default_model;
        self.config.google.extra_models = extra_models;
        self.config.server.host = host;
        self.config.server.port = port;
        self.config.server.api_key = api_key.clone();
        self.config.server.auto_start = self.auto_start_input;
        self.api_key_input = api_key;
        self.config.cost.starting_credit_inr = starting_credit;
        self.config.cost.input_per_million_usd = input_price;
        self.config.cost.output_per_million_usd = output_price;
        self.config.cost.usd_to_inr = usd_to_inr;

        if let Some(paths) = &self.paths {
            match self.config.save(&paths.config_file) {
                Ok(()) => {
                    let msg = format!("Settings saved to {}", paths.config_file.display());
                    self.push_log(msg.clone());
                    self.set_banner(true, msg);
                }
                Err(err) => {
                    self.set_banner(false, format!("Failed to save config: {err:#}"));
                }
            }
        }
    }

    fn start_gateway(&mut self) {
        if self.gateway_running {
            return;
        }
        if let Err(err) = validate_project_id(&self.config.google.project_id) {
            self.set_banner(false, format!("Configure GCP Project ID first: {err}"));
            self.tab = Tab::Settings;
            return;
        }
        if let Err(err) = validate_model_id(&self.config.google.default_model) {
            self.set_banner(false, format!("Configure Default Model first: {err}"));
            self.tab = Tab::Settings;
            return;
        }
        let Some(storage) = self.storage.clone() else {
            self.set_banner(false, "Local SQLite database is unavailable.");
            return;
        };

        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let (log_tx, mut log_rx) = mpsc::unbounded_channel();
        let ui_tx_logs = self.ui_tx.clone();
        let ui_tx_done = self.ui_tx.clone();
        let config = self.config.clone();

        self.rt.spawn(async move {
            while let Some(line) = log_rx.recv().await {
                let _ = ui_tx_logs.send(UiEvent::Log(line));
            }
        });

        self.rt.spawn(async move {
            let res = server::run_server_with_shutdown(config, storage, shutdown_rx, Some(log_tx))
                .await
                .map_err(|e| format!("{e:#}"));
            let _ = ui_tx_done.send(UiEvent::GatewayExited(res));
        });

        self.shutdown_tx = Some(shutdown_tx);
        self.gateway_running = true;
        self.set_banner(true, format!("Gateway running at {}", self.base_url()));
    }

    fn stop_gateway(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.gateway_running = false;
        self.set_banner(true, "Stopping gateway...");
    }

    fn test_adc(&mut self) {
        let tx = self.ui_tx.clone();
        self.set_banner(true, "Testing Google Cloud ADC token refresh...");
        self.rt.spawn(async move {
            let res = async {
                let http = build_http_client().map_err(|e| format!("{e:#}"))?;
                let _token = auth::fetch_access_token(&http)
                    .await
                    .map_err(|e| format!("{e:#}"))?;
                Ok("Google Cloud ADC OK — access token refreshed.".to_string())
            }
            .await;
            let _ = tx.send(UiEvent::CheckResult(res));
        });
    }

    fn test_live_endpoint(&mut self) {
        if !self.gateway_running {
            self.set_banner(false, "Start the gateway first before testing the endpoint.");
            return;
        }
        let url = format!("{}/chat/completions", self.base_url());
        let api_key = self.config.server.api_key.clone();
        let model = self.config.google.default_model.clone();
        let tx = self.ui_tx.clone();
        self.set_banner(true, format!("Sending test request to {url}..."));

        self.rt.spawn(async move {
            let res = async {
                let http = build_http_client().map_err(|e| format!("{e:#}"))?;
                let resp = http
                    .post(&url)
                    .bearer_auth(&api_key)
                    .json(&json!({
                        "model": model,
                        "max_tokens": 24,
                        "messages": [{"role": "user", "content": "Reply with exactly: GATEWAY_OK"}]
                    }))
                    .send()
                    .await
                    .map_err(|e| format!("Local gateway request failed: {e}"))?;

                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    return Err(format!("Endpoint returned HTTP {status}: {body}"));
                }
                let reply = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| {
                        v.get("choices")?
                            .get(0)?
                            .get("message")?
                            .get("content")?
                            .as_str()
                            .map(|s| s.trim().to_string())
                    })
                    .unwrap_or_else(|| "OK".to_string());
                Ok(format!("Endpoint test passed! Reply: {reply}"))
            }
            .await;
            let _ = tx.send(UiEvent::CheckResult(res));
        });
    }

    fn drain_events(&mut self) {
        while let Ok(event) = self.ui_rx.try_recv() {
            match event {
                UiEvent::Log(line) => {
                    self.push_log(line);
                    self.refresh_usage();
                }
                UiEvent::GatewayExited(res) => {
                    self.gateway_running = false;
                    self.shutdown_tx = None;
                    match res {
                        Ok(()) => self.set_banner(true, "Gateway stopped."),
                        Err(err) => {
                            self.push_log(format!("Gateway error: {err}"));
                            self.set_banner(false, format!("Gateway stopped with error: {err}"));
                        }
                    }
                }
                UiEvent::CheckResult(res) => match res {
                    Ok(msg) => {
                        self.push_log(msg.clone());
                        self.set_banner(true, msg);
                        self.refresh_usage();
                    }
                    Err(err) => {
                        self.push_log(err.clone());
                        self.set_banner(false, err);
                    }
                },
            }
        }
    }
}

impl Drop for GatewayDesktopApp {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl eframe::App for GatewayDesktopApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        if self.gateway_running {
            ctx.request_repaint_after(Duration::from_millis(200));
        }

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("NEON GATEWAY")
                        .size(18.0)
                        .strong()
                        .color(egui::Color32::from_rgb(56, 224, 245)),
                );
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Gateway, "Gateway");
                ui.selectable_value(&mut self.tab, Tab::IdeSetup, "IDE Setup");
                if ui
                    .selectable_value(&mut self.tab, Tab::Settings, "Settings & Usage")
                    .clicked()
                {
                    self.refresh_usage();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (label, color) = if self.gateway_running {
                        ("● RUNNING", egui::Color32::from_rgb(74, 222, 128))
                    } else {
                        ("● STOPPED", egui::Color32::from_rgb(156, 163, 175))
                    };
                    ui.label(egui::RichText::new(label).strong().color(color));
                });
            });
            ui.add_space(6.0);
        });

        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            let color = if self.banner_ok {
                egui::Color32::from_rgb(134, 239, 172)
            } else {
                egui::Color32::from_rgb(252, 165, 165)
            };
            ui.label(egui::RichText::new(&self.banner_msg).color(color));
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| match self.tab {
            Tab::Gateway => self.render_gateway_tab(ui),
            Tab::IdeSetup => self.render_ide_setup_tab(ui),
            Tab::Settings => self.render_settings_tab(ui),
        });
    }
}

impl GatewayDesktopApp {
    fn render_gateway_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Local OpenAI-Compatible API Endpoint");
        ui.label("Bridges your Google Cloud Vertex AI account to any IDE using a standard OpenAI Base URL and API Key.");
        ui.add_space(10.0);

        ui.horizontal(|ui| {
            if self.gateway_running {
                if ui
                    .button(
                        egui::RichText::new("  Stop Gateway  ")
                            .strong()
                            .color(egui::Color32::from_rgb(252, 165, 165)),
                    )
                    .clicked()
                {
                    self.stop_gateway();
                }
            } else if ui
                .button(
                    egui::RichText::new("  Start Gateway  ")
                        .strong()
                        .color(egui::Color32::from_rgb(74, 222, 128)),
                )
                .clicked()
            {
                self.start_gateway();
            }

            if ui.button("Test ADC Auth").clicked() {
                self.test_adc();
            }
            if ui.button("Test Live Endpoint").clicked() {
                self.test_live_endpoint();
            }
        });

        ui.add_space(12.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(egui::RichText::new("Your Coding API Endpoint").strong());
            ui.add_space(6.0);

            let base_url = self.base_url();
            let api_key = self.config.server.api_key.clone();
            let model = self.config.google.default_model.clone();

            egui::Grid::new("endpoint_card")
                .num_columns(3)
                .spacing([12.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Base URL:");
                    ui.monospace(&base_url);
                    if ui.button("Copy").clicked() {
                        ui.output_mut(|o| o.copied_text = base_url.clone());
                        self.set_banner(true, "Copied Base URL to clipboard.");
                    }
                    ui.end_row();

                    ui.label("API Key:");
                    if self.show_api_key {
                        ui.monospace(&api_key);
                    } else {
                        ui.monospace("nk-••••••••••••••••••••••••••••");
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Copy").clicked() {
                            ui.output_mut(|o| o.copied_text = api_key.clone());
                            self.set_banner(true, "Copied API Key to clipboard.");
                        }
                        if ui
                            .button(if self.show_api_key { "Hide" } else { "Show" })
                            .clicked()
                        {
                            self.show_api_key = !self.show_api_key;
                        }
                    });
                    ui.end_row();

                    ui.label("Default Model:");
                    ui.monospace(&model);
                    if ui.button("Copy").clicked() {
                        ui.output_mut(|o| o.copied_text = model.clone());
                        self.set_banner(true, "Copied Model ID to clipboard.");
                    }
                    ui.end_row();

                    ui.label("GCP Project:");
                    ui.monospace(if self.config.google.project_id.is_empty() {
                        "<not configured>"
                    } else {
                        &self.config.google.project_id
                    });
                    ui.label(format!("Location: {}", self.config.google.location));
                    ui.end_row();
                });
        });

        ui.add_space(12.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Live Activity Log").strong());
            if ui.small_button("Clear").clicked() {
                self.logs.clear();
            }
        });
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical()
                .max_height(260.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if self.logs.is_empty() {
                        ui.label(egui::RichText::new("No activity yet.").weak());
                    } else {
                        for line in &self.logs {
                            ui.monospace(line);
                        }
                    }
                });
        });
    }

    fn render_ide_setup_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Connect Any IDE or Coding Agent");
        ui.label("Every snippet below is pre-filled with your live Base URL, API Key, and Default Model.");
        ui.add_space(8.0);

        let base_url = self.base_url();
        let api_key = self.config.server.api_key.clone();
        let model = self.config.google.default_model.clone();

        let continue_yaml = format!(
            "models:\n  - name: Vertex Gemini ({model})\n    provider: openai\n    model: {model}\n    apiBase: {base_url}\n    apiKey: {api_key}"
        );
        let aider_ps = format!(
            "$env:OPENAI_API_BASE=\"{base_url}\"\n$env:OPENAI_API_KEY=\"{api_key}\"\naider --model openai/{model}"
        );
        let python_sdk = format!(
            "from openai import OpenAI\n\nclient = OpenAI(base_url=\"{base_url}\", api_key=\"{api_key}\")\nresp = client.chat.completions.create(\n    model=\"{model}\",\n    messages=[{{\"role\": \"user\", \"content\": \"Hello!\"}}],\n)\nprint(resp.choices[0].message.content)"
        );

        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(egui::RichText::new("1. Cline / Roo Code / Kilo Code (VS Code)").strong());
                ui.label("Open extension Settings -> API Provider: OpenAI Compatible:");
                ui.monospace(format!(
                    "Base URL: {base_url}\nAPI Key:  {api_key}\nModel ID: {model}"
                ));
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("2. Continue.dev (config.yaml)").strong());
                    if ui.small_button("Copy YAML").clicked() {
                        ui.output_mut(|o| o.copied_text = continue_yaml.clone());
                        self.set_banner(true, "Copied Continue.dev YAML to clipboard.");
                    }
                });
                ui.monospace(&continue_yaml);
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("3. Aider CLI (PowerShell)").strong());
                    if ui.small_button("Copy PowerShell").clicked() {
                        ui.output_mut(|o| o.copied_text = aider_ps.clone());
                        self.set_banner(true, "Copied Aider PowerShell commands to clipboard.");
                    }
                });
                ui.monospace(&aider_ps);
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("4. Python / OpenAI SDK").strong());
                    if ui.small_button("Copy Python").clicked() {
                        ui.output_mut(|o| o.copied_text = python_sdk.clone());
                        self.set_banner(true, "Copied Python SDK snippet to clipboard.");
                    }
                });
                ui.monospace(&python_sdk);
            });
        });
    }

    fn render_settings_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Google Cloud & Gateway Settings");
            ui.add_space(6.0);

            egui::Grid::new("settings_grid")
                .num_columns(2)
                .spacing([16.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Google Cloud Project ID:");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.project_id_input)
                                .desired_width(280.0)
                                .hint_text("project-xxxx"),
                        );
                        if ui.button("Auto-detect").clicked() {
                            if let Some(detected) = auth::detect_adc_project_id() {
                                self.project_id_input = detected.clone();
                                self.set_banner(true, format!("Detected project ID: {detected}"));
                            } else {
                                self.set_banner(
                                    false,
                                    "Could not detect quota_project_id from ADC file.",
                                );
                            }
                        }
                    });
                    ui.end_row();

                    ui.label("Vertex AI Location:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.location_input)
                            .desired_width(280.0)
                            .hint_text("global or us-central1"),
                    );
                    ui.end_row();

                    ui.label("Default Model ID:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.default_model_input)
                            .desired_width(280.0)
                            .hint_text("gemini-2.5-flash"),
                    );
                    ui.end_row();

                    ui.label("Extra Models (comma-separated):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.extra_models_input)
                            .desired_width(280.0),
                    );
                    ui.end_row();

                    ui.label("Local Host / Port:");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.host_input).desired_width(140.0),
                        );
                        ui.label(":");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.port_input).desired_width(80.0),
                        );
                    });
                    ui.end_row();

                    ui.label("Local API Key:");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.api_key_input)
                                .desired_width(250.0),
                        );
                        if ui.button("Regenerate").clicked() {
                            self.api_key_input = generate_api_key();
                        }
                    });
                    ui.end_row();

                    ui.label("Auto-start Gateway:");
                    ui.checkbox(
                        &mut self.auto_start_input,
                        "Start local endpoint automatically on app launch",
                    );
                    ui.end_row();

                    ui.label("Starting Credit Tracker (INR):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.starting_credit_input)
                            .desired_width(140.0),
                    );
                    ui.end_row();

                    ui.label("Input / Output USD per 1M:");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.input_price_input)
                                .desired_width(80.0)
                                .hint_text("input"),
                        );
                        ui.label("/");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.output_price_input)
                                .desired_width(80.0)
                                .hint_text("output"),
                        );
                        ui.label("FX:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.usd_to_inr_input)
                                .desired_width(60.0),
                        );
                    });
                    ui.end_row();
                });

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.button("Save Settings").clicked() {
                    self.save_settings();
                }
                if ui.button("Save & Restart Gateway").clicked() {
                    self.save_settings();
                    if self.banner_ok {
                        self.stop_gateway();
                        self.start_gateway();
                    }
                }
            });

            ui.add_space(16.0);
            ui.separator();
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.heading("Local Usage & Cost Ledger");
                if ui.button("Refresh").clicked() {
                    self.refresh_usage();
                }
                if ui.button("Reset Ledger").clicked() {
                    if let Some(storage) = &self.storage {
                        if storage.reset_usage().is_ok() {
                            self.refresh_usage();
                            self.set_banner(true, "Local usage ledger cleared.");
                        }
                    }
                }
            });
            ui.add_space(6.0);

            let t = &self.usage_totals;
            egui::Frame::group(ui.style()).show(ui, |ui| {
                egui::Grid::new("usage_grid")
                    .num_columns(2)
                    .spacing([24.0, 6.0])
                    .striped(true)
                    .show(ui, |ui| {
                        ui.label("Requests:");
                        ui.monospace(t.requests.to_string());
                        ui.end_row();

                        ui.label("Prompt / Output / Reasoning Tokens:");
                        ui.monospace(format!(
                            "{} / {} / {}",
                            t.prompt_tokens, t.output_tokens, t.reasoning_tokens
                        ));
                        ui.end_row();

                        ui.label("Cached Tokens:");
                        ui.monospace(t.cached_content_tokens.to_string());
                        ui.end_row();

                        ui.label("Estimated Spend:");
                        ui.monospace(format!(
                            "${:.6}  /  ₹{:.4}",
                            t.cost_usd.unwrap_or(0.0),
                            t.cost_inr.unwrap_or(0.0)
                        ));
                        ui.end_row();

                        if self.config.cost.starting_credit_inr > 0.0 {
                            let rem =
                                (self.config.cost.starting_credit_inr - t.cost_inr.unwrap_or(0.0))
                                    .max(0.0);
                            ui.label("Estimated Remaining Credit:");
                            ui.monospace(format!("₹{rem:.2}"));
                            ui.end_row();
                        }
                    });
            });
        });
    }
}

fn parse_optional_non_neg(raw: &str) -> Result<Option<f64>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Ok(Some(v)),
        _ => Err("Prices must be non-negative numbers or blank.".to_string()),
    }
}
