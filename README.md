# NEON CHAT — Windows Desktop App & Coding API Gateway

A native **Windows desktop app (`neon-chat-app.exe`)** and CLI (`neon-chat.exe`) written in Rust that converts your Google Cloud Vertex AI plan into a local **OpenAI-compatible API endpoint** (`http://127.0.0.1:8787/v1`) for coding tools.

## Features

- **Native Windows GUI App (`neon-chat-app.exe`)**: Double-click to open (no console window). Start/stop the local API gateway, copy your Base URL & API key in one click, test `gcloud` ADC and models, track token usage & INR/USD spend, and chat directly inside the app.
- **OpenAI-Compatible Coding Endpoint**: Exposes `/v1/chat/completions` (streaming & non-streaming, tool calling) and `/v1/models` backed by cached Google Cloud ADC OAuth tokens. Works with **Cline**, **Roo Code**, **Continue.dev**, **Aider**, **OpenCode**, and OpenAI SDKs.
- **Automatic GitHub Actions Windows Build**: Every push to `main` compiles and uploads `NEON-CHAT-Windows-App` (`neon-chat-app.exe` + `neon-chat.exe`). Pushing a `v*` tag publishes a GitHub Release automatically.

## Prerequisites (One-Time Setup on Windows)

Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and sign in with Application Default Credentials:

```powershell
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
gcloud services enable aiplatform.googleapis.com --project=YOUR_PROJECT_ID
```

## Build Automatically with GitHub Actions

Push this repository to GitHub:

```powershell
git init
git add .
git commit -m "Initial commit: NEON CHAT Windows app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/neon-chat.git
git push -u origin main
```

1. Open your GitHub repo -> **Actions** tab -> click the latest **Build Windows App & CI** run.
2. Scroll to **Artifacts** and download **`NEON-CHAT-Windows-App`**.
3. Unzip it and double-click **`neon-chat-app.exe`**.
4. To publish an official GitHub Release with downloadable installers/archives:
   ```powershell
   git tag v0.2.0
   git push origin v0.2.0
   ```

## Using the Windows App with Coding Tools

1. Open **`neon-chat-app.exe`**.
2. Go to **Settings**, enter your **Google Cloud Project ID**, **Location** (`global` or a region like `us-central1`), and **Vertex AI Model ID** (e.g., `gemini-2.5-flash`), then click **Save Settings**.
3. Go to **Gateway** and click **Start Gateway**.
4. Click **Copy** next to **Base URL**, **API Key**, and **Model ID** and paste them into your coding tool (Provider: *OpenAI Compatible*).

## CLI Alternative (`neon-chat.exe`)

The bundle also includes `neon-chat.exe` for terminal users:

```powershell
neon-chat configure   # Interactive setup
neon-chat doctor      # Check ADC and endpoints
neon-chat test        # Send a small test prompt
neon-chat serve       # Run the local OpenAI-compatible API server
neon-chat usage       # View local token & cost ledger
neon-chat             # Launch the terminal chat TUI
```
