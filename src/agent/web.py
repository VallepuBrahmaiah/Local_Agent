"""Streamlit web UI for the local AI coding and automation agent."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import ollama
import streamlit as st

from agent.core import AgentConfig, CodingAgent
from agent.tools import WorkspaceToolkit

DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")


def get_default_ollama_host() -> str:
    """Resolve Ollama host from Streamlit secrets or environment variables."""
    try:
        secret_host = st.secrets.get("OLLAMA_HOST")
        if secret_host:
            return str(secret_host)
    except Exception:  # noqa: BLE001 - secrets file may not exist locally
        pass
    return os.environ.get("OLLAMA_HOST") or "http://localhost:11434"


def list_installed_models(client: Any = None, host: str | None = None) -> list[str]:
    """Return locally available Ollama model names, falling back to DEFAULT_MODEL."""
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
        return names or [DEFAULT_MODEL]
    except Exception:  # noqa: BLE001 - Ollama might not be running during UI load
        return [DEFAULT_MODEL]


def build_agent(
    model: str,
    workspace_dir: str | Path,
    max_steps: int,
    temperature: float,
    allow_commands: bool,
    host: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    on_tool_call: Any = None,
    on_tool_result: Any = None,
) -> CodingAgent:
    """Construct a CodingAgent configured for the Streamlit session."""
    config = AgentConfig(
        model=model,
        workspace_dir=Path(workspace_dir),
        max_steps=max_steps,
        temperature=temperature,
        host=host or None,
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
        page_title="Local Coding Agent",
        page_icon="🤖",
        layout="wide",
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = None

    with st.sidebar:
        st.title("🤖 Local Coding Agent")
        st.caption("Powered by Ollama + local workspace tools")

        ollama_host = st.text_input(
            "Ollama host URL",
            value=get_default_ollama_host(),
            help="Use http://localhost:11434 locally, or set OLLAMA_HOST in Streamlit Secrets for cloud.",
        ).strip()

        installed_models = list_installed_models(host=ollama_host)
        default_idx = (
            installed_models.index(DEFAULT_MODEL) if DEFAULT_MODEL in installed_models else 0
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

    st.header("Chat with your Local AI Agent")
    st.caption(f"Model: `{active_model}` | Workspace: `{Path(workspace_dir).expanduser().resolve()}`")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            _render_tool_events(msg.get("tool_events", []))
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask the agent to write code, inspect files, or run tasks...")
    if not prompt:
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

        agent = build_agent(
            model=active_model,
            workspace_dir=workspace_dir,
            max_steps=max_steps,
            temperature=temperature,
            allow_commands=allow_commands,
            host=ollama_host,
            messages=st.session_state.agent_messages,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
        )

        try:
            reply = agent.run(prompt)
            status.update(
                label=f"Completed ({len(tool_events)} tool call{'s' if len(tool_events) != 1 else ''})",
                state="complete",
                expanded=False,
            )
        except Exception as exc:  # noqa: BLE001
            status.update(label="Agent error", state="error", expanded=True)
            st.error(f"Failed to run agent: {exc}")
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
