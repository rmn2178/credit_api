# NEON GATEWAY — Standalone Desktop Vertex AI Endpoint for Any IDE

A single-binary native desktop app (`neon-gateway.exe`) that turns your Google Cloud Vertex AI account into a local **OpenAI-compatible API endpoint** (`http://127.0.0.1:8787/v1`) usable in **any IDE or coding agent** (Cline, Roo Code, Continue.dev, Aider, OpenCode, VS Code extensions, and OpenAI SDKs).

## Highlights

- **Standalone Windows Desktop App (`neon-gateway.exe`)**: Double-click to open—no terminal window, no Node.js, no Python runtime needed.
- **Pure-Rust Google Cloud ADC Auth**: Reads `application_default_credentials.json` directly, auto-detects your linked `quota_project_id`, and refreshes OAuth tokens in memory with zero console flashes (falls back to `gcloud` CLI if needed).
- **Universal OpenAI-Compatible API**: Serves `GET /v1/models`, `GET /v1/models/:id`, `POST /v1/chat/completions` (streaming SSE, non-streaming JSON, tool calling), and `GET /health`.
- **Built-in IDE Setup Snippets**: One-click copy for Cline/Roo Code, Continue.dev `config.yaml`, Aider PowerShell commands, and Python OpenAI SDK.
- **Auto-start & Local Cost Ledger**: Automatically starts your local endpoint on app launch and logs tokens and INR/USD estimates to SQLite.

## Build on GitHub Actions

Push this folder to a GitHub repository:

```powershell
git init
git add .
git commit -m "Initial commit: NEON GATEWAY desktop app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/neon-gateway.git
git push -u origin main
```

1. Open **Actions** in your GitHub repo -> click **Build Windows Desktop App**.
2. Download **`NEON-GATEWAY-Windows-App`** from **Artifacts**, unzip, and double-click **`neon-gateway.exe`**.
3. To publish a GitHub Release with Windows, Linux, and macOS binaries:
   ```powershell
   git tag v1.0.0
   git push origin v1.0.0
   ```

## First-Time Usage

1. Make sure you've logged into Google Cloud ADC once (`gcloud auth application-default login`).
2. Double-click **`neon-gateway.exe`**—it auto-detects your GCP project ID from ADC and starts `http://127.0.0.1:8787/v1` automatically.
3. Click **Test Live Endpoint** in the **Gateway** tab to confirm Vertex AI responds.
4. Open the **IDE Setup** tab and copy the pre-filled Base URL, API Key, or config snippet into your IDE.
