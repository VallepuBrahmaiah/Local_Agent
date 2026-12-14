"""Streamlit web UI for the AI coding and automation agent."""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import ollama
import streamlit as st
from google import genai

from agent.core import DEFAULT_SYSTEM_PROMPT, AgentConfig, CodingAgent
from agent.tools import IGNORED_DIRS, WorkspaceToolkit

DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-pro",
]
PERSONA_PROMPTS = {
    "Coding Assistant": DEFAULT_SYSTEM_PROMPT,
    "Code Reviewer": (
        "You are an expert code reviewer working inside a scoped workspace.\n"
        "Inspect files with `list_files`, `search_text`, and `read_file` before reporting findings.\n"
        "Focus on correctness bugs, edge cases, security issues, and test gaps, and apply fixes only when asked."
    ),
    "Data & Automation": (
        "You are a Python data and task automation assistant working inside a scoped workspace.\n"
        "Build clean, well-structured scripts using `write_file`, verify them with `run_command` when allowed,\n"
        "and summarize outputs and generated artifacts clearly."
    ),
}


def get_secret_or_env(key: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets first, then environment variables."""
    try:
        val = st.secrets.get(key)
        if val:
            return str(val)
    except Exception:  # noqa: BLE001 - secrets.toml may not exist locally
        pass
    return os.environ.get(key) or default


def get_default_ollama_host() -> str:
    """Resolve Ollama host from Streamlit secrets or environment variables."""
    return get_secret_or_env("OLLAMA_HOST", "http://localhost:11434")


def get_default_gemini_key() -> str:
    """Resolve Gemini API key from Streamlit secrets or environment variables."""
    return get_secret_or_env("GEMINI_API_KEY") or get_secret_or_env("GOOGLE_API_KEY")


def list_installed_models(client: Any = None, host: str | None = None) -> list[str]:
    """Return locally available Ollama model names, falling back to DEFAULT_OLLAMA_MODEL."""
    try:
        resolved_host = host if host is not None else get_default_ollama_host()
        ollama_client = client or ollama.Client(host=resolved_host)
        response = ollama_client.list()
        raw_models = (
            response.get("models", [])
            if isinstance(response, dict)
            else getattr(response, "models", [])
        )
        names: list[str] = []
        for item in raw_models:
            name = item.get("model") if isinstance(item, dict) else getattr(item, "model", None)
            if name:
                names.append(str(name))
        return names or [DEFAULT_OLLAMA_MODEL]
    except Exception:  # noqa: BLE001 - Ollama might not be running (e.g. Streamlit Cloud)
        return [DEFAULT_OLLAMA_MODEL]


def list_gemini_models(api_key: str, client: Any = None) -> list[str]:
    """Return available Gemini text-generation models for the given API key."""
    if not api_key:
        return list(GEMINI_MODELS)
    try:
        genai_client = client or genai.Client(api_key=api_key)
        names: list[str] = []
        for model in genai_client.models.list():
            raw_name = getattr(model, "name", "") or ""
            actions = getattr(model, "supported_actions", None) or []
            if "gemini" not in raw_name:
                continue
            if actions and "generateContent" not in actions:
                continue
            short_name = raw_name.removeprefix("models/")
            if short_name not in names:
                names.append(short_name)
        if DEFAULT_GEMINI_MODEL in names:
            names.remove(DEFAULT_GEMINI_MODEL)
            names.insert(0, DEFAULT_GEMINI_MODEL)
        return names or list(GEMINI_MODELS)
    except Exception:  # noqa: BLE001 - fall back cleanly if key is invalid or offline
        return list(GEMINI_MODELS)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_list_gemini_models(api_key: str) -> list[str]:
    return list_gemini_models(api_key)


def _is_ollama_reachable(host: str) -> bool:
    try:
        ollama.Client(host=host).list()
        return True
    except Exception:  # noqa: BLE001
        return False


def list_workspace_files(workspace_dir: str | Path) -> list[str]:
    """Return sorted relative file paths inside workspace_dir, skipping ignored dirs."""
    root_dir = Path(workspace_dir).expanduser().resolve()
    if not root_dir.exists() or not root_dir.is_dir():
        return []
    files: list[str] = []
    for current_root, dirs, filenames in os.walk(root_dir):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        rel_root = Path(current_root).relative_to(root_dir)
        for fname in sorted(filenames):
            rel_path = fname if str(rel_root) == "." else f"{rel_root}/{fname}"
            files.append(rel_path)
    return files


def build_workspace_zip(workspace_dir: str | Path) -> bytes:
    """Package all non-ignored files in workspace_dir into an in-memory ZIP archive."""
    root_dir = Path(workspace_dir).expanduser().resolve()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path in list_workspace_files(root_dir):
            zf.write(root_dir / rel_path, arcname=rel_path)
    return buffer.getvalue()


def build_agent(
    model: str,
    workspace_dir: str | Path,
    max_steps: int,
    temperature: float,
    allow_commands: bool,
    provider: str = "ollama",
    host: str | None = None,
    api_key: str | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    messages: list[dict[str, Any]] | None = None,
    on_tool_call: Any = None,
    on_tool_result: Any = None,
) -> CodingAgent:
    """Construct a CodingAgent configured for the Streamlit session."""
    config = AgentConfig(
        provider=provider,
        model=model,
        workspace_dir=Path(workspace_dir),
        max_steps=max_steps,
        temperature=temperature,
        host=host or None,
        api_key=api_key or None,
        system_prompt=system_prompt,
    )
    confirm_cb = None if allow_commands else (lambda _cmd: False)
    toolkit = WorkspaceToolkit(config.workspace_dir, confirm_command=confirm_cb)
    agent = CodingAgent(
        config=config,
        toolkit=toolkit,
        on_tool_call=on_tool_call,
        on_tool_result=on_tool_result,
    )
    if messages:
        agent.messages = list(messages)
        if agent.messages and agent.messages[0].get("role") == "system":
            agent.messages[0] = {"role": "system", "content": system_prompt}
    return agent


def _render_tool_events(tool_events: list[dict[str, Any]]) -> None:
    if not tool_events:
        return
    with st.expander(f"Tool activity ({len(tool_events)} calls)", expanded=False):
        for idx, event in enumerate(tool_events, start=1):
            st.markdown(f"**{idx}. `{event['name']}`**")
            st.code(json.dumps(event["args"], indent=2, ensure_ascii=False), language="json")
            if event.get("result") is not None:
                st.text(event["result"])


def render_app() -> None:
    """Render the Streamlit chat and workspace explorer interface."""
    st.set_page_config(
        page_title="AI Coding Agent",
        page_icon="🤖",
        layout="wide",
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = None
    if "default_provider" not in st.session_state:
        default_host = get_default_ollama_host()
        if get_default_gemini_key() or not _is_ollama_reachable(default_host):
            st.session_state.default_provider = "gemini"
        else:
            st.session_state.default_provider = "ollama"

    with st.sidebar:
        st.title("🤖 AI Coding Agent")
        st.caption("Powered by Google Gemini or local Ollama")

        provider_labels = {
            "gemini": "Google Gemini (Cloud)",
            "ollama": "Ollama (Local / Remote)",
        }
        provider_options = ["gemini", "ollama"]
        default_provider_idx = provider_options.index(st.session_state.default_provider)
        provider = st.selectbox(
            "Model provider",
            provider_options,
            index=default_provider_idx,
            format_func=lambda key: provider_labels[key],
        )

        ollama_host = get_default_ollama_host()
        gemini_api_key = get_default_gemini_key()

        if provider == "gemini":
            gemini_api_key = (
                st.text_input(
                    "Gemini API key",
                    value=gemini_api_key,
                    type="password",
                    placeholder="AIza...",
                    help="Get a free key at https://aistudio.google.com/apikey or set GEMINI_API_KEY in Streamlit Secrets.",
                )
                .strip()
                .strip("\"'")
            )
            available_gemini = _cached_list_gemini_models(gemini_api_key)
            gemini_default_idx = (
                available_gemini.index(DEFAULT_GEMINI_MODEL)
                if DEFAULT_GEMINI_MODEL in available_gemini
                else 0
            )
            selected_model = st.selectbox(
                "Gemini model", available_gemini, index=gemini_default_idx
            )
            custom_model = st.text_input(
                "Custom model override (optional)",
                value="",
                placeholder=f"e.g. {DEFAULT_GEMINI_MODEL}",
            ).strip()
            active_model = custom_model or selected_model
        else:
            ollama_host = st.text_input(
                "Ollama host URL",
                value=ollama_host,
                help="Use http://localhost:11434 locally, or set OLLAMA_HOST in Streamlit Secrets.",
            ).strip()
            installed_models = list_installed_models(host=ollama_host)
            default_idx = (
                installed_models.index(DEFAULT_OLLAMA_MODEL)
                if DEFAULT_OLLAMA_MODEL in installed_models
                else 0
            )
            selected_model = st.selectbox("Ollama model", installed_models, index=default_idx)
            custom_model = st.text_input(
                "Custom model override (optional)",
                value="",
                placeholder="e.g. qwen2.5-coder:7b",
            ).strip()
            active_model = custom_model or selected_model

        default_workspace = str(Path.cwd() / "workspace")
        workspace_dir = st.text_input("Workspace directory", value=default_workspace)
        max_steps = st.slider("Max steps per turn", min_value=1, max_value=25, value=12)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
        allow_commands = st.toggle(
            "Allow shell commands (run_command)",
            value=False,
            help="When disabled, the agent can inspect/edit files but cannot execute shell commands.",
        )

        with st.expander("Agent persona & prompt", expanded=False):
            persona = st.selectbox("Preset", list(PERSONA_PROMPTS.keys()), index=0)
            system_prompt = st.text_area(
                "System prompt",
                value=PERSONA_PROMPTS[persona],
                height=140,
            )

        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.agent_messages = None
            st.rerun()

        st.divider()
        col_title, col_refresh = st.columns([3, 1])
        with col_title:
            st.subheader("Workspace Files")
        with col_refresh:
            st.button("↻", help="Refresh file tree")

        preview_kit = WorkspaceToolkit(workspace_dir)
        st.code(preview_kit.list_files(), language="text")
        workspace_files = list_workspace_files(workspace_dir)
        if workspace_files:
            preview_target = st.selectbox(
                "Preview file",
                ["(none)", *workspace_files],
                index=0,
            )
            if preview_target != "(none)":
                st.code(preview_kit.read_file(preview_target), language="text")
            st.download_button(
                "Download workspace (.zip)",
                data=build_workspace_zip(workspace_dir),
                file_name="workspace.zip",
                mime="application/zip",
                use_container_width=True,
            )

    st.header("Chat with your AI Coding Agent")
    st.caption(
        f"Provider: `{provider}` | Model: `{active_model}` | "
        f"Workspace: `{Path(workspace_dir).expanduser().resolve()}`"
    )

    if provider == "gemini" and not gemini_api_key:
        st.info(
            "Enter your **Gemini API key** in the sidebar (or set `GEMINI_API_KEY` in "
            "Streamlit Secrets) to start chatting. Free keys are available at "
            "https://aistudio.google.com/apikey."
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            _render_tool_events(msg.get("tool_events", []))
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask the agent to write code, inspect files, or run tasks...")
    if not prompt:
        return

    if provider == "gemini" and not gemini_api_key:
        st.warning("Please enter your Gemini API key in the sidebar first.")
        return

    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        tool_events: list[dict[str, Any]] = []
        status = st.status("Running agent...", expanded=True)

        def on_tool_call(name: str, args: dict[str, Any]) -> None:
            tool_events.append({"name": name, "args": args, "result": None})
            with status:
                st.markdown(f"**Calling `{name}`**")
                st.code(json.dumps(args, indent=2, ensure_ascii=False), language="json")

        def on_tool_result(name: str, result: str) -> None:
            if tool_events and tool_events[-1]["name"] == name:
                tool_events[-1]["result"] = result
            with status:
                st.text(result)

        try:
            agent = build_agent(
                provider=provider,
                model=active_model,
                workspace_dir=workspace_dir,
                max_steps=max_steps,
                temperature=temperature,
                allow_commands=allow_commands,
                host=ollama_host,
                api_key=gemini_api_key,
                system_prompt=system_prompt,
                messages=st.session_state.agent_messages,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
            )
            reply = agent.run(prompt)
            status.update(
                label=f"Completed ({len(tool_events)} tool call{'s' if len(tool_events) != 1 else ''})",
                state="complete",
                expanded=False,
            )
        except Exception as exc:  # noqa: BLE001
            status.update(label="Agent error", state="error", expanded=True)
            st.error(f"Failed to run agent: {exc}")
            if "API_KEY_INVALID" in str(exc):
                st.info(
                    "Check that your Gemini API key starts with `AIza`, has no extra quotes, "
                    "and has **Generative Language API** enabled without HTTP referrer restrictions. "
                    "Create a fresh key at https://aistudio.google.com/apikey."
                )
            return

        st.markdown(reply)

    st.session_state.agent_messages = agent.messages
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": reply,
            "tool_events": tool_events,
        }
    )
    st.rerun()


if __name__ == "__main__":
    render_app()
