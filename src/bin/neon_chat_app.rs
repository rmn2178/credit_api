#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use neon_chat::auth;
use neon_chat::config::{generate_local_api_key, AppConfig, ConfigPaths, ThinkingLevel};
use neon_chat::server;
use neon_chat::storage::{Storage, StoredMessage, UsageTotals};
use neon_chat::usage;
use neon_chat::vertex::{
    validate_location, validate_model_id, validate_project_id, ChatMessage, ChatResult,
    VertexClient,
};
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([920.0, 680.0])
            .with_min_inner_size([720.0, 520.0])
            .with_title("NEON CHAT — Vertex AI Coding Gateway"),
        ..Default::default()
    };

    eframe::run_native(
        "NEON CHAT",
        options,
        Box::new(|cc| Ok(Box::new(NeonDesktopApp::new(cc)))),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Gateway,
    Settings,
    Usage,
    Chat,
}

enum UiEvent {
    Log(String),
    GatewayExited(Result<(), String>),
    CheckResult(Result<String, String>),
    ChatToken(u64, String),
    ChatFinished(u64, Result<ChatResult, String>),
}

struct NeonDesktopApp {
    rt: Runtime,
    paths: Option<ConfigPaths>,
    storage: Option<Storage>,
    config: AppConfig,
    tab: Tab,

    // Gateway state
    gateway_running: bool,
    shutdown_tx: Option<oneshot::Sender<()>>,
    show_api_key: bool,
    logs: Vec<String>,

    // Settings form fields
    project_id_input: String,
    location_input: String,
    model_id_input: String,
    allowed_models_input: String,
    host_input: String,
    port_input: String,
    api_key_input: String,
    starting_credit_input: String,
    input_price_input: String,
    output_price_input: String,
    usd_to_inr_input: String,

    // Feedback banner
    banner_ok: bool,
    banner_msg: String,

    // Usage cache
    usage_totals: UsageTotals,

    // Chat tab state
    session_id: i64,
    chat_messages: Vec<StoredMessage>,
    chat_input: String,
    chat_streaming: String,
    chat_generating: bool,
    chat_thinking: ThinkingLevel,
    chat_pending_prompt: Option<String>,
    next_chat_id: u64,
    active_chat_id: Option<u64>,

    // Async event channel
    ui_tx: mpsc::UnboundedSender<UiEvent>,
    ui_rx: mpsc::UnboundedReceiver<UiEvent>,
}

impl NeonDesktopApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());

        let rt = Runtime::new().expect("Failed to create Tokio runtime");
        let (ui_tx, ui_rx) = mpsc::unbounded_channel();

        let mut logs = Vec::new();
        let (paths, config, storage, session_id, chat_messages, usage_totals, banner_ok, banner_msg) =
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
                            let sid = st.latest_or_create_session().unwrap_or(1);
                            let msgs = st.recent_messages(sid, 60).unwrap_or_default();
                            let totals = st.usage_totals().unwrap_or_default();
                            logs.push(format!("Loaded config from {}", p.config_file.display()));
                            (
                                Some(p),
                                cfg,
                                Some(st),
                                sid,
                                msgs,
                                totals,
                                true,
                                "Ready. Configure your GCP project & model, then start the gateway."
                                    .to_string(),
                            )
                        }
                        Err(e) => {
                            let msg = format!("Database error: {e:#}");
                            logs.push(msg.clone());
                            (
                                Some(p),
                                cfg,
                                None,
                                1,
                                Vec::new(),
                                UsageTotals::default(),
                                false,
                                msg,
                            )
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
                        1,
                        Vec::new(),
                        UsageTotals::default(),
                        false,
                        msg,
                    )
                }
            };

        let mut app = Self {
            rt,
            paths,
            storage,
            tab: if config.google.project_id.trim().is_empty()
                || config
                    .google
                    .model_id
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .is_empty()
            {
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
            model_id_input: String::new(),
            allowed_models_input: String::new(),
            host_input: String::new(),
            port_input: String::new(),
            api_key_input: String::new(),
            starting_credit_input: String::new(),
            input_price_input: String::new(),
            output_price_input: String::new(),
            usd_to_inr_input: String::new(),
            banner_ok,
            banner_msg,
            usage_totals,
            session_id,
            chat_messages,
            chat_input: String::new(),
            chat_streaming: String::new(),
            chat_generating: false,
            chat_thinking: config.generation.thinking_level,
            chat_pending_prompt: None,
            next_chat_id: 1,
            active_chat_id: None,
            ui_tx,
            ui_rx,
            config,
        };
        app.sync_form_from_config();
        app
    }

    fn sync_form_from_config(&mut self) {
        self.project_id_input = self.config.google.project_id.clone();
        self.location_input = self.config.google.location.clone();
        self.model_id_input = self.config.google.model_id.clone().unwrap_or_default();
        self.allowed_models_input = self.config.google.allowed_models.join(", ");
        self.host_input = self.config.server.host.clone();
        self.port_input = self.config.server.port.to_string();
        self.api_key_input = self.config.server.api_key.clone();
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
        format!("http://{}:{}/v1", self.config.server.host, self.config.server.port)
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        self.logs.push(msg.into());
        if self.logs.len() > 200 {
            let drain = self.logs.len() - 200;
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
        let model_id = self.model_id_input.trim().to_string();
        let host = self.host_input.trim().to_string();

        if let Err(err) = validate_project_id(&project_id) {
            self.set_banner(false, err.to_string());
            return;
        }
        if let Err(err) = validate_location(&location) {
            self.set_banner(false, err.to_string());
            return;
        }
        if !model_id.is_empty() {
            if let Err(err) = validate_model_id(&model_id) {
                self.set_banner(false, err.to_string());
                return;
            }
        }
        let port: u16 = match self.port_input.trim().parse::<u16>() {
            Ok(p) if p > 0 => p,
            _ => {
                self.set_banner(false, "Port must be a number between 1 and 65535.");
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

        let allowed_models: Vec<String> = self
            .allowed_models_input
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let api_key = if self.api_key_input.trim().is_empty() {
            generate_local_api_key()
        } else {
            self.api_key_input.trim().to_string()
        };

        self.config.google.project_id = project_id;
        self.config.google.location = location;
        self.config.google.model_id = if model_id.is_empty() {
            None
        } else {
            Some(model_id)
        };
        self.config.google.allowed_models = allowed_models;
        self.config.server.host = host;
        self.config.server.port = port;
        self.config.server.api_key = api_key.clone();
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
            self.set_banner(false, format!("Configure Project ID first: {err}"));
            self.tab = Tab::Settings;
            return;
        }
        if self
            .config
            .google
            .model_id
            .as_deref()
            .unwrap_or("")
            .trim()
            .is_empty()
        {
            self.set_banner(false, "Configure a Vertex AI Model ID in Settings first.");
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
            let res = server::run_server_with_shutdown(
                config,
                storage,
                None,
                None,
                shutdown_rx,
                Some(log_tx),
            )
            .await
            .map_err(|e| format!("{e:#}"));
            let _ = ui_tx_done.send(UiEvent::GatewayExited(res));
        });

        self.shutdown_tx = Some(shutdown_tx);
        self.gateway_running = true;
        self.set_banner(true, format!("Gateway started on {}", self.base_url()));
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
        self.set_banner(true, "Checking Google Cloud ADC token via gcloud...");
        self.rt.spawn(async move {
            let res = auth::get_access_token()
                .await
                .map(|_| "Google Cloud ADC OK — access token acquired.".to_string())
                .map_err(|e| format!("ADC check failed: {e:#}"));
            let _ = tx.send(UiEvent::CheckResult(res));
        });
    }

    fn test_model(&mut self) {
        let mut test_cfg = self.config.clone();
        test_cfg.generation.max_output_tokens = 32;
        let tx = self.ui_tx.clone();
        self.set_banner(true, "Sending test request to Vertex AI...");
        self.rt.spawn(async move {
            let res = async {
                let client = VertexClient::new(test_cfg).map_err(|e| format!("{e:#}"))?;
                let history = vec![ChatMessage {
                    role: "user".into(),
                    text: "Reply with exactly: NEON_OK".into(),
                }];
                let (delta_tx, _delta_rx) = mpsc::unbounded_channel();
                let out = client
                    .generate_stream(&history, ThinkingLevel::Off, delta_tx)
                    .await
                    .map_err(|e| format!("{e:#}"))?;
                Ok(format!("Model test OK — reply: {}", out.text.trim()))
            }
            .await;
            let _ = tx.send(UiEvent::CheckResult(res));
        });
    }

    fn send_chat_message(&mut self) {
        let prompt = self.chat_input.trim().to_string();
        if prompt.is_empty() || self.chat_generating {
            return;
        }
        let client = match VertexClient::new(self.config.clone()) {
            Ok(c) => c,
            Err(err) => {
                self.set_banner(false, format!("Client error: {err:#}"));
                return;
            }
        };

        self.chat_input.clear();
        let req_id = self.next_chat_id;
        self.next_chat_id = self.next_chat_id.wrapping_add(1);
        self.active_chat_id = Some(req_id);
        self.chat_pending_prompt = Some(prompt.clone());
        self.chat_messages.push(StoredMessage {
            role: "user".into(),
            content: prompt,
        });
        self.chat_streaming.clear();
        self.chat_generating = true;

        let history: Vec<ChatMessage> = self
            .chat_messages
            .iter()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|m| ChatMessage {
                role: m.role.clone(),
                text: m.content.clone(),
            })
            .collect();
        let thinking = self.chat_thinking;
        let ui_tx = self.ui_tx.clone();

        self.rt.spawn(async move {
            let (delta_tx, mut delta_rx) = mpsc::unbounded_channel::<String>();
            let fwd_tx = ui_tx.clone();
            let fwd = tokio::spawn(async move {
                while let Some(delta) = delta_rx.recv().await {
                    if fwd_tx.send(UiEvent::ChatToken(req_id, delta)).is_err() {
                        break;
                    }
                }
            });
            let res = client
                .generate_stream(&history, thinking, delta_tx)
                .await
                .map_err(|e| format!("{e:#}"));
            let _ = fwd.await;
            let _ = ui_tx.send(UiEvent::ChatFinished(req_id, res));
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
                    }
                    Err(err) => {
                        self.push_log(err.clone());
                        self.set_banner(false, err);
                    }
                },
                UiEvent::ChatToken(req_id, token) => {
                    if self.active_chat_id == Some(req_id) {
                        self.chat_streaming.push_str(&token);
                    }
                }
                UiEvent::ChatFinished(req_id, res) => {
                    if self.active_chat_id != Some(req_id) {
                        continue;
                    }
                    self.chat_generating = false;
                    self.active_chat_id = None;
                    let pending = self.chat_pending_prompt.take();
                    match res {
                        Ok(response) => {
                            if response.text.is_empty() {
                                if pending.is_some() {
                                    let _ = self.chat_messages.pop();
                                }
                                let reason = response
                                    .block_reason
                                    .or(response.finish_reason)
                                    .unwrap_or_else(|| "empty response".to_string());
                                self.set_banner(false, format!("Model returned no text ({reason})."));
                            } else {
                                if let Some(storage) = &self.storage {
                                    if let Some(prompt) = pending {
                                        let _ = storage.add_message(self.session_id, "user", &prompt);
                                    }
                                    let _ = storage.add_message(
                                        self.session_id,
                                        "assistant",
                                        &response.text,
                                    );
                                    if let Some(meta) = &response.usage {
                                        let cost = usage::estimate_cost(meta, &self.config.cost);
                                        let _ = storage.add_usage(
                                            self.config
                                                .google
                                                .model_id
                                                .as_deref()
                                                .unwrap_or("unknown"),
                                            "desktop",
                                            meta,
                                            cost,
                                        );
                                    }
                                }
                                self.chat_messages.push(StoredMessage {
                                    role: "assistant".into(),
                                    content: response.text,
                                });
                                self.refresh_usage();
                            }
                        }
                        Err(err) => {
                            if pending.is_some() {
                                let _ = self.chat_messages.pop();
                            }
                            self.set_banner(false, format!("Chat request failed: {err}"));
                        }
                    }
                    self.chat_streaming.clear();
                }
            }
        }
    }
}

impl Drop for NeonDesktopApp {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl eframe::App for NeonDesktopApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        if self.gateway_running || self.chat_generating {
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        egui::TopBottomPanel::top("top_nav").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("NEON CHAT")
                        .size(18.0)
                        .strong()
                        .color(egui::Color32::from_rgb(56, 224, 245)),
                );
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Gateway, "Gateway");
                ui.selectable_value(&mut self.tab, Tab::Settings, "Settings");
                if ui
                    .selectable_value(&mut self.tab, Tab::Usage, "Usage & Cost")
                    .clicked()
                {
                    self.refresh_usage();
                }
                ui.selectable_value(&mut self.tab, Tab::Chat, "Quick Chat");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (status_text, color) = if self.gateway_running {
                        ("● RUNNING", egui::Color32::from_rgb(74, 222, 128))
                    } else {
                        ("● STOPPED", egui::Color32::from_rgb(156, 163, 175))
                    };
                    ui.label(egui::RichText::new(status_text).strong().color(color));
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
            Tab::Settings => self.render_settings_tab(ui),
            Tab::Usage => self.render_usage_tab(ui),
            Tab::Chat => self.render_chat_tab(ui),
        });
    }
}

impl NeonDesktopApp {
    fn render_gateway_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Local Coding API Gateway");
        ui.label("Converts your Google Cloud Vertex AI plan into a local OpenAI-compatible endpoint for coding tools.");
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

            if ui.button("Check gcloud ADC").clicked() {
                self.test_adc();
            }
            if ui.button("Test Model").clicked() {
                self.test_model();
            }
        });

        ui.add_space(12.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(egui::RichText::new("Connection Details for Your Coding IDE").strong());
            ui.add_space(6.0);

            let base_url = self.base_url();
            let model = self
                .config
                .google
                .model_id
                .clone()
                .unwrap_or_else(|| "<not configured>".to_string());
            let api_key = self.config.server.api_key.clone();

            egui::Grid::new("endpoint_grid")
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

                    ui.label("Model ID:");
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

            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(
                    "Works with Cline, Roo Code, Continue.dev, Aider, OpenCode, and OpenAI SDKs (Provider: OpenAI Compatible).",
                )
                .small()
                .weak(),
            );
        });

        ui.add_space(12.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Activity Log").strong());
            if ui.small_button("Clear Log").clicked() {
                self.logs.clear();
            }
        });
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical()
                .max_height(220.0)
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

    fn render_settings_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Configuration");
        ui.add_space(6.0);

        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("settings_grid")
                .num_columns(2)
                .spacing([16.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Google Cloud Project ID:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.project_id_input)
                            .desired_width(360.0)
                            .hint_text("my-gcp-project-id"),
                    );
                    ui.end_row();

                    ui.label("Vertex AI Location:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.location_input)
                            .desired_width(360.0)
                            .hint_text("global or us-central1"),
                    );
                    ui.end_row();

                    ui.label("Vertex AI Model ID:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.model_id_input)
                            .desired_width(360.0)
                            .hint_text("gemini-2.5-flash"),
                    );
                    ui.end_row();

                    ui.label("Extra Models (comma-separated):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.allowed_models_input)
                            .desired_width(360.0)
                            .hint_text("gemini-2.5-pro, gemini-2.5-flash"),
                    );
                    ui.end_row();

                    ui.label("Local Server Host:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.host_input)
                            .desired_width(360.0)
                            .hint_text("127.0.0.1"),
                    );
                    ui.end_row();

                    ui.label("Local Server Port:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.port_input)
                            .desired_width(120.0)
                            .hint_text("8787"),
                    );
                    ui.end_row();

                    ui.label("Local API Key:");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.api_key_input)
                                .desired_width(270.0),
                        );
                        if ui.button("Regenerate").clicked() {
                            self.api_key_input = generate_local_api_key();
                        }
                    });
                    ui.end_row();

                    ui.label("Starting Trial Credit (INR):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.starting_credit_input)
                            .desired_width(160.0),
                    );
                    ui.end_row();

                    ui.label("Input Price (USD / 1M tokens):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.input_price_input)
                            .desired_width(160.0)
                            .hint_text("optional"),
                    );
                    ui.end_row();

                    ui.label("Output Price (USD / 1M tokens):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.output_price_input)
                            .desired_width(160.0)
                            .hint_text("optional"),
                    );
                    ui.end_row();

                    ui.label("USD-to-INR Rate:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.usd_to_inr_input).desired_width(160.0),
                    );
                    ui.end_row();
                });

            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if ui.button("Save Settings").clicked() {
                    self.save_settings();
                }
                if ui.button("Check gcloud ADC").clicked() {
                    self.test_adc();
                }
            });
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(
                    "Note: Restart the gateway after changing host, port, project, or API key.",
                )
                .small()
                .weak(),
            );
        });
    }

    fn render_usage_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Local Usage & Cost Ledger");
            if ui.button("Refresh").clicked() {
                self.refresh_usage();
            }
        });
        ui.add_space(10.0);

        let t = &self.usage_totals;
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::Grid::new("usage_grid")
                .num_columns(2)
                .spacing([24.0, 8.0])
                .striped(true)
                .show(ui, |ui| {
                    ui.label("Total Requests:");
                    ui.monospace(t.requests.to_string());
                    ui.end_row();

                    ui.label("Prompt Tokens:");
                    ui.monospace(t.prompt_tokens.to_string());
                    ui.end_row();

                    ui.label("Output Tokens:");
                    ui.monospace(t.output_tokens.to_string());
                    ui.end_row();

                    ui.label("Thinking Tokens:");
                    ui.monospace(t.thoughts_tokens.to_string());
                    ui.end_row();

                    ui.label("Cached Tokens:");
                    ui.monospace(t.cached_content_tokens.to_string());
                    ui.end_row();

                    ui.label("Estimated Spend (USD):");
                    ui.monospace(format!("${:.6}", t.cost_usd.unwrap_or(0.0)));
                    ui.end_row();

                    ui.label("Estimated Spend (INR):");
                    ui.monospace(format!("₹{:.4}", t.cost_inr.unwrap_or(0.0)));
                    ui.end_row();

                    if self.config.cost.starting_credit_inr > 0.0 {
                        let rem =
                            (self.config.cost.starting_credit_inr - t.cost_inr.unwrap_or(0.0))
                                .max(0.0);
                        ui.label("Estimated Remaining Credit (INR):");
                        ui.monospace(format!("₹{rem:.2}"));
                        ui.end_row();
                    }
                });
        });

        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(
                "Tracks requests sent through both the local API gateway and Quick Chat. Estimates are local and may differ from Google Cloud Billing.",
            )
            .small()
            .weak(),
        );
    }

    fn render_chat_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Quick Chat");
            ui.separator();
            ui.label("Thinking:");
            ui.selectable_value(&mut self.chat_thinking, ThinkingLevel::Off, "Off");
            ui.selectable_value(&mut self.chat_thinking, ThinkingLevel::Low, "Low");
            ui.selectable_value(&mut self.chat_thinking, ThinkingLevel::Medium, "Medium");
            ui.selectable_value(&mut self.chat_thinking, ThinkingLevel::High, "High");
            if ui.button("New Session").clicked() {
                if let Some(storage) = &self.storage {
                    if let Ok(sid) = storage.create_session("desktop") {
                        self.session_id = sid;
                    }
                }
                self.chat_messages.clear();
                self.chat_streaming.clear();
            }
        });
        ui.add_space(6.0);

        let avail_height = (ui.available_height() - 68.0).max(120.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical()
                .max_height(avail_height)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if self.chat_messages.is_empty() && !self.chat_generating {
                        ui.label(
                            egui::RichText::new("Send a message below to test your Vertex AI model.")
                                .weak(),
                        );
                    }
                    for msg in &self.chat_messages {
                        let (who, color) = if msg.role == "user" {
                            ("YOU", egui::Color32::from_rgb(250, 204, 21))
                        } else {
                            ("GEMINI", egui::Color32::from_rgb(74, 222, 128))
                        };
                        ui.label(egui::RichText::new(who).strong().color(color));
                        ui.label(&msg.content);
                        ui.add_space(6.0);
                    }
                    if self.chat_generating {
                        ui.label(
                            egui::RichText::new("GEMINI · streaming...")
                                .strong()
                                .color(egui::Color32::from_rgb(74, 222, 128)),
                        );
                        ui.label(&self.chat_streaming);
                    }
                });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let resp = ui.add_sized(
                [ui.available_width() - 90.0, 32.0],
                egui::TextEdit::singleline(&mut self.chat_input)
                    .hint_text("Type a prompt and press Enter..."),
            );
            let enter_pressed =
                resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let send_clicked = ui
                .add_enabled(!self.chat_generating, egui::Button::new("  Send  "))
                .clicked();
            if (enter_pressed || send_clicked) && !self.chat_generating {
                self.send_chat_message();
                resp.request_focus();
            }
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
