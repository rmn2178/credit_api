use anyhow::{Context, Result};
use crossterm::event::{Event, EventStream, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Terminal;
use std::io::{self, Stdout};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::config::{AppConfig, ThinkingLevel};
use crate::storage::{Storage, StoredMessage};
use crate::usage;
use crate::vertex::{ChatMessage, ChatResult, VertexClient};

/// RAII guard that always restores terminal state on exit or panic.
struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("Could not enable terminal raw mode")?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen).context("Could not enter alternate screen")?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

pub async fn run(client: VertexClient, config: AppConfig, storage: Storage) -> Result<()> {
    let mut guard = TerminalGuard::enter()?;
    run_loop(&mut guard.terminal, client, config, storage).await
}

struct App {
    session_id: i64,
    messages: Vec<StoredMessage>,
    input: String,
    cursor_char: usize,
    streaming: String,
    status: String,
    generating: bool,
    pending_user_prompt: Option<String>,
    thinking: ThinkingLevel,
    scroll_offset: u16,
    auto_scroll: bool,
    active_task: Option<JoinHandle<()>>,
    next_request_id: u64,
    active_request_id: Option<u64>,
}

impl App {
    fn byte_index(&self, char_idx: usize) -> usize {
        self.input
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.input.len())
    }

    fn insert_char(&mut self, ch: char) {
        let idx = self.byte_index(self.cursor_char);
        self.input.insert(idx, ch);
        self.cursor_char += 1;
    }

    fn backspace(&mut self) {
        if self.cursor_char > 0 {
            self.cursor_char -= 1;
            let idx = self.byte_index(self.cursor_char);
            self.input.remove(idx);
        }
    }

    fn delete_char(&mut self) {
        let len = self.input.chars().count();
        if self.cursor_char < len {
            let idx = self.byte_index(self.cursor_char);
            self.input.remove(idx);
        }
    }

    fn clear_input(&mut self) -> String {
        self.cursor_char = 0;
        std::mem::take(&mut self.input)
    }

    fn cancel_generation(&mut self) {
        if let Some(handle) = self.active_task.take() {
            handle.abort();
        }
        self.active_request_id = None;
        if self.pending_user_prompt.take().is_some() {
            let _ = self.messages.pop();
        }
        self.generating = false;
        self.streaming.clear();
        self.status = "Generation cancelled.".to_string();
    }
}

enum AppEvent {
    Token(u64, String),
    Finished(u64, Result<ChatResult, anyhow::Error>),
}

async fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    client: VertexClient,
    config: AppConfig,
    storage: Storage,
) -> Result<()> {
    let session_id = storage.latest_or_create_session()?;
    let mut app = App {
        session_id,
        messages: storage.recent_messages(session_id, 60)?,
        input: String::new(),
        cursor_char: 0,
        streaming: String::new(),
        status: format!(
            "{} · {} · thinking: {}",
            config
                .google
                .model_id
                .as_deref()
                .unwrap_or("model not set"),
            config.google.location,
            config.generation.thinking_level
        ),
        generating: false,
        pending_user_prompt: None,
        thinking: config.generation.thinking_level,
        scroll_offset: 0,
        auto_scroll: true,
        active_task: None,
        next_request_id: 1,
        active_request_id: None,
    };

    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<AppEvent>();
    let mut key_events = EventStream::new();

    loop {
        terminal.draw(|frame| draw(frame, &mut app, &config))?;

        tokio::select! {
            Some(app_event) = event_rx.recv() => {
                match app_event {
                    AppEvent::Token(req_id, token) => {
                        if app.active_request_id == Some(req_id) {
                            app.streaming.push_str(&token);
                        }
                    }
                    AppEvent::Finished(req_id, result) => {
                        if app.active_request_id != Some(req_id) {
                            continue;
                        }
                        app.generating = false;
                        app.active_task = None;
                        app.active_request_id = None;
                        let pending_prompt = app.pending_user_prompt.take();

                        match result {
                            Ok(response) => {
                                if response.text.is_empty() {
                                    // Roll back optimistic user turn so empty/blocked responses don't break alternation.
                                    if pending_prompt.is_some() {
                                        let _ = app.messages.pop();
                                    }
                                    app.status = if let Some(block) = response.block_reason {
                                        format!("Response blocked by safety filter: {block}")
                                    } else if let Some(reason) = response.finish_reason {
                                        format!("Empty response (finishReason: {reason})")
                                    } else {
                                        "Model returned an empty response.".into()
                                    };
                                    app.streaming.clear();
                                    continue;
                                }

                                if let Some(prompt) = pending_prompt {
                                    storage.add_message(app.session_id, "user", &prompt)?;
                                }
                                storage.add_message(app.session_id, "assistant", &response.text)?;
                                app.messages.push(StoredMessage {
                                    role: "assistant".into(),
                                    content: response.text,
                                });

                                if let Some(metadata) = response.usage {
                                    let cost = usage::estimate_cost(&metadata, &config.cost);
                                    storage.add_usage(
                                        config.google.model_id.as_deref().unwrap_or("unknown"),
                                        "tui",
                                        &metadata,
                                        cost,
                                    )?;
                                    app.status = if let Some(cost) = cost {
                                        format!(
                                            "Done · {} in · {} out · {} thought · ~${:.6} / ₹{:.4}",
                                            metadata.prompt_tokens.unwrap_or(0),
                                            metadata.output_tokens.unwrap_or(0),
                                            metadata.thoughts_tokens.unwrap_or(0),
                                            cost.usd,
                                            cost.inr
                                        )
                                    } else {
                                        format!(
                                            "Done · {} in · {} out · pricing not configured",
                                            metadata.prompt_tokens.unwrap_or(0),
                                            metadata.output_tokens.unwrap_or(0)
                                        )
                                    };
                                } else {
                                    app.status = "Done · model did not return usageMetadata".into();
                                }
                            }
                            Err(error) => {
                                if pending_prompt.is_some() {
                                    let _ = app.messages.pop();
                                }
                                app.status = format!("Request failed: {error:#}");
                            }
                        }
                        app.streaming.clear();
                    }
                }
            }
            maybe_event = key_events.next() => {
                let Some(event_res) = maybe_event else {
                    break;
                };
                if let Ok(Event::Key(key)) = event_res {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                        app.cancel_generation();
                        break;
                    }
                    match key.code {
                        KeyCode::Esc => {
                            if app.generating {
                                app.cancel_generation();
                            } else {
                                break;
                            }
                        }
                        KeyCode::PageUp => {
                            app.auto_scroll = false;
                            app.scroll_offset = app.scroll_offset.saturating_sub(10);
                        }
                        KeyCode::PageDown => {
                            app.scroll_offset = app.scroll_offset.saturating_add(10);
                        }
                        KeyCode::Up => {
                            app.auto_scroll = false;
                            app.scroll_offset = app.scroll_offset.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            app.scroll_offset = app.scroll_offset.saturating_add(1);
                        }
                        KeyCode::Left => {
                            app.cursor_char = app.cursor_char.saturating_sub(1);
                        }
                        KeyCode::Right => {
                            let len = app.input.chars().count();
                            if app.cursor_char < len {
                                app.cursor_char += 1;
                            }
                        }
                        KeyCode::Home => {
                            app.cursor_char = 0;
                        }
                        KeyCode::End => {
                            app.cursor_char = app.input.chars().count();
                        }
                        KeyCode::Backspace => app.backspace(),
                        KeyCode::Delete => app.delete_char(),
                        KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                            app.insert_char(ch);
                        }
                        KeyCode::Enter if !app.generating => {
                            let raw_input = app.clear_input();
                            let input = raw_input.trim().to_string();
                            if input.is_empty() {
                                continue;
                            }
                            if input == "/quit" || input == "/exit" {
                                break;
                            }
                            if input == "/clear" || input == "/new" {
                                app.session_id = storage.create_session("chat")?;
                                app.messages.clear();
                                app.scroll_offset = 0;
                                app.auto_scroll = true;
                                app.status = "Started a fresh session (previous history preserved in SQLite).".into();
                                continue;
                            }
                            if input == "/usage" || input == "/cost" {
                                let totals = storage.usage_totals()?;
                                let spent = totals.cost_inr.unwrap_or(0.0);
                                let remaining = (config.cost.starting_credit_inr - spent).max(0.0);
                                app.status = format!(
                                    "Ledger: {} req · {} in / {} out / {} thought · ~${:.6} / ₹{:.4} · rem ₹{:.2}",
                                    totals.requests,
                                    totals.prompt_tokens,
                                    totals.output_tokens,
                                    totals.thoughts_tokens,
                                    totals.cost_usd.unwrap_or(0.0),
                                    spent,
                                    remaining
                                );
                                continue;
                            }
                            if let Some(level_arg) = input.strip_prefix("/thinking ") {
                                if let Some(level) = ThinkingLevel::parse_level(level_arg) {
                                    app.thinking = level;
                                    app.status = format!("Thinking level set to {level}.");
                                } else {
                                    app.status = "Usage: /thinking off|low|medium|high".into();
                                }
                                continue;
                            }

                            let req_id = app.next_request_id;
                            app.next_request_id = app.next_request_id.wrapping_add(1);
                            app.active_request_id = Some(req_id);
                            app.pending_user_prompt = Some(input.clone());
                            app.messages.push(StoredMessage {
                                role: "user".into(),
                                content: input,
                            });
                            app.streaming.clear();
                            app.generating = true;
                            app.auto_scroll = true;
                            app.status = "Streaming from Vertex AI… (Esc to cancel)".into();

                            let history: Vec<ChatMessage> = app
                                .messages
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
                            let ui_tx = event_tx.clone();
                            let request_client = client.clone();
                            let thinking = app.thinking;

                            let handle = tokio::spawn(async move {
                                let (delta_tx, mut delta_rx) = mpsc::unbounded_channel::<String>();
                                let forward_tx = ui_tx.clone();
                                let forwarder = tokio::spawn(async move {
                                    while let Some(delta) = delta_rx.recv().await {
                                        if forward_tx.send(AppEvent::Token(req_id, delta)).is_err() {
                                            break;
                                        }
                                    }
                                });
                                let result = request_client
                                    .generate_stream(&history, thinking, delta_tx)
                                    .await;
                                let _ = forwarder.await;
                                let _ = ui_tx.send(AppEvent::Finished(req_id, result));
                            });
                            app.active_task = Some(handle);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Ok(())
}

fn draw(frame: &mut ratatui::Frame<'_>, app: &mut App, config: &AppConfig) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(3),
            Constraint::Length(2),
        ])
        .split(frame.area());

    let title = Paragraph::new(Line::from(vec![
        Span::styled(
            " NEON CHAT ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(
            " · {} · {} · thinking: {}",
            config.google.model_id.as_deref().unwrap_or("unset"),
            config.google.location,
            app.thinking
        )),
    ]))
    .block(Block::default().borders(Borders::ALL).title("Workspace"));
    frame.render_widget(title, chunks[0]);

    let mut lines: Vec<Line> = Vec::new();
    for message in &app.messages {
        let (label, color) = if message.role == "user" {
            ("YOU", Color::Yellow)
        } else {
            ("GEMINI", Color::Green)
        };
        lines.push(Line::from(Span::styled(
            label,
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        )));
        for line in message.content.lines() {
            lines.push(Line::from(line.to_string()));
        }
        lines.push(Line::from(""));
    }
    if app.generating {
        lines.push(Line::from(Span::styled(
            "GEMINI · streaming",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )));
        for line in app.streaming.lines() {
            lines.push(Line::from(line.to_string()));
        }
    }
    if lines.is_empty() {
        lines.push(Line::from("Welcome to NEON CHAT."));
        lines.push(Line::from(
            "Commands: /new, /usage, /thinking off|low|medium|high, /quit. PageUp/PageDown to scroll.",
        ));
    }

    let inner_width = chunks[1].width.saturating_sub(2).max(1) as usize;
    let inner_height = chunks[1].height.saturating_sub(2).max(1) as usize;
    let total_wrapped_lines: usize = lines
        .iter()
        .map(|line| {
            let w = line.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_width)
            }
        })
        .sum();
    let max_scroll = u16::try_from(total_wrapped_lines.saturating_sub(inner_height)).unwrap_or(u16::MAX);
    if app.auto_scroll {
        app.scroll_offset = max_scroll;
    } else if app.scroll_offset >= max_scroll {
        app.scroll_offset = max_scroll;
        app.auto_scroll = true;
    }

    let transcript = Paragraph::new(Text::from(lines))
        .block(Block::default().borders(Borders::ALL).title("Conversation"))
        .wrap(Wrap { trim: false })
        .scroll((app.scroll_offset, 0));
    frame.render_widget(transcript, chunks[1]);

    let input_title = if app.generating {
        "Message · streaming (Esc to cancel)"
    } else {
        "Message · Enter to send"
    };
    let input_inner_width = chunks[2].width.saturating_sub(2).max(1) as usize;
    let scroll_x =
        u16::try_from(app.cursor_char.saturating_sub(input_inner_width.saturating_sub(1)))
            .unwrap_or(u16::MAX);
    let input = Paragraph::new(app.input.as_str())
        .style(Style::default().fg(Color::White))
        .scroll((0, scroll_x))
        .block(Block::default().borders(Borders::ALL).title(input_title));
    frame.render_widget(input, chunks[2]);

    let cursor_offset = u16::try_from(app.cursor_char)
        .unwrap_or(u16::MAX)
        .saturating_sub(scroll_x);
    let cursor_x = chunks[2].x + 1 + cursor_offset;
    let cursor_y = chunks[2].y + 1;
    frame.set_cursor_position((
        cursor_x.min(chunks[2].x + chunks[2].width.saturating_sub(2)),
        cursor_y,
    ));

    let footer = Paragraph::new(app.status.as_str())
        .style(Style::default().fg(Color::DarkGray))
        .wrap(Wrap { trim: true });
    frame.render_widget(footer, chunks[3]);
}
