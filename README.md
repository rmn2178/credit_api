# NEON CHAT

A local Rust **OpenAI-compatible API gateway** and **terminal chat client (TUI)** for Google Cloud Vertex AI Gemini models. It uses Google Cloud Application Default Credentials (ADC) with in-memory token caching, exposes a standard `/v1/chat/completions` endpoint for coding tools, and logs token usage and cost estimates to SQLite.

## What it does

- **Cloud plan -> Coding API endpoint (`neon-chat serve`)**: Turns your Google Cloud / Vertex AI account into a local OpenAI-compatible API at `http://127.0.0.1:8787/v1` secured by a static local API key. Works with **Cline**, **Roo Code**, **Continue.dev**, **Aider**, **OpenCode**, and OpenAI SDKs.
- **Interactive TUI (`neon-chat`)**: Async streaming terminal chat with scrollback, cursor editing, `Esc` request cancellation, session management, and `/thinking` controls.
- **Automatic GitHub Builds**: Pushing to `main` runs checks/tests and compiles downloadable **Windows (`.exe`), Linux, and macOS** binaries in GitHub Actions. Pushing a tag like `v0.2.0` publishes a GitHub Release automatically.

## Prerequisites

1. **Google Cloud CLI (`gcloud`)** installed and available on `PATH`.
2. A Google Cloud project with billing and the Vertex AI API enabled:

```bash
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
gcloud services enable aiplatform.googleapis.com --project=YOUR_PROJECT_ID
```

## Quick start

```bash
# 1. Configure your GCP project ID, location, model ID, and local API port/key
neon-chat configure

# 2. Verify ADC and endpoint URLs
neon-chat doctor

# 3. Verify live model access
neon-chat test

# 4. Start the local OpenAI-compatible API endpoint for coding tools
neon-chat serve

# Or launch the terminal chat UI
neon-chat
```

## Connecting coding tools

Run `neon-chat serve` (default `http://127.0.0.1:8787/v1`) and copy the printed **API Key** into your editor/CLI:

| Setting | Value |
| --- | --- |
| Provider | OpenAI Compatible |
| Base URL | `http://127.0.0.1:8787/v1` |
| API Key | `nk-...` (printed on startup and saved in `config.toml`) |
| Model | Your Vertex AI model ID (e.g. `gemini-2.5-flash`; `google/` is auto-prefixed) |

Endpoints served:
- `GET /health` — liveness check (no auth required)
- `GET /v1/models` — lists configured model(s)
- `POST /v1/chat/completions` — proxies streaming and non-streaming requests to Vertex AI's OpenAI-compatible endpoint, including function/tool calling and usage logging

## TUI controls & commands

- `Enter` — send message
- `Left` / `Right` / `Home` / `End` / `Backspace` / `Delete` — edit input
- `Up` / `Down` / `PageUp` / `PageDown` — scroll conversation history
- `Esc` — cancel active generation while streaming, or exit when idle
- `Ctrl+C` — exit immediately
- `/new` or `/clear` — start a fresh SQLite session (previous chats remain saved)
- `/thinking off|low|medium|high` — set model `thinkingConfig`
- `/usage` or `/cost` — show local token ledger and estimated spend
- `/quit` or `/exit` — exit

## Push to GitHub to build the app

```bash
git init
git add .
git commit -m "Initial commit: neon-chat API gateway and TUI"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/neon-chat.git
git push -u origin main
```

1. **Every push to `main`**: Open the **Actions** tab in GitHub -> click the latest **CI & Build App** run -> download `neon-chat-windows-x86_64`, `neon-chat-linux-x86_64`, or `neon-chat-macos-aarch64` from **Artifacts**.
2. **Create a GitHub Release**:
   ```bash
   git tag v0.2.0
   git push origin v0.2.0
   ```
   GitHub Actions will automatically build all 4 platform archives (`linux-x86_64`, `windows-x86_64`, `macos-aarch64`, `macos-x86_64`) plus `SHA256SUMS.txt` and publish them under **Releases**.

## Build locally from source

```bash
cargo check --all-targets
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```
