# AI Coding & Automation Agent

A lightweight, extensible Python AI agent supporting **Google Gemini** (cloud, great for Streamlit Community Cloud) and **Ollama** (`qwen2.5:1.5b` or any local tool-calling model). It runs a ReAct tool-calling loop with workspace-scoped file tools and command execution.

## Features

- **Dual Model Backends**: Run 100% locally with **Ollama** or in the cloud with **Google Gemini**.
- **Safe Workspace Tools**:
  - `list_files` — inspect files and directories
  - `read_file` — read file contents with line numbers
  - `write_file` — create or overwrite files
  - `edit_file` — replace specific text snippets safely
  - `search_text` — search for text across workspace files
  - `run_command` — execute shell commands with timeout and optional confirmation
- **Interactive CLI & One-Shot Mode**: Run interactively or pass a single task from the command line.
- **Extensible**: Add new Python functions to `WorkspaceToolkit` and register them with the agent.

## Quickstart

1. Make sure [Ollama](https://ollama.com/) is running and a model is pulled:
   ```bash
   ollama pull qwen2.5:1.5b
   ```

2. Activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```

3. Launch the **Streamlit web UI**:
   ```bash
   streamlit run app.py
   ```

4. Or use the **CLI** (interactive or one-shot):
   ```bash
   agent --workspace ./sandbox
   agent --workspace ./sandbox --yes "Create a Python script fib.py that prints the first 10 Fibonacci numbers and run it."
   ```

## CLI Options

- `--provider` / `-p`: Model provider: `ollama` (default) or `gemini`
- `--model` / `-m`: Model name (defaults to `qwen2.5:1.5b` for Ollama or `gemini-3.5-flash-lite` for Gemini)
- `--api-key`: Gemini API key (or set `GEMINI_API_KEY`)
- `--workspace` / `-w`: Directory the agent is allowed to access (defaults to current directory)
- `--yes` / `-y`: Auto-approve `run_command` tool calls without prompting
- `--max-steps`: Maximum reasoning/tool steps per turn (default `12`)

## Streamlit Community Cloud Deployment

1. Deploy `app.py` from GitHub on [share.streamlit.io](https://share.streamlit.io).
2. Either paste your **Gemini API key** in the sidebar, or add it in **App Settings -> Secrets**:
   ```toml
   GEMINI_API_KEY = "AIza..."
   ```

## Running Tests

```bash
source .venv/bin/activate
pytest
```
