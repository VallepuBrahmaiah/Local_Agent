"""Core ReAct / tool-calling agent loop backed by Ollama."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ollama

from agent.tools import WorkspaceToolkit

DEFAULT_SYSTEM_PROMPT = """You are a helpful local AI coding and task automation assistant.
You operate inside a scoped workspace directory using the tools provided to you.

Guidelines:
- Use `list_files`, `search_text`, and `read_file` to inspect existing files before editing.
- Use `write_file` to create new files and `edit_file` for targeted edits.
- Use `run_command` to run scripts, tests, or CLI tools and verify your work.
- Never fabricate command outputs or file contents—always rely on actual tool results.
- Once the task is complete and verified, provide a clear, concise summary of what you did.
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class AgentConfig:
    """Configuration for CodingAgent."""

    model: str = field(default_factory=lambda: os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b"))
    workspace_dir: Path = field(default_factory=lambda: Path("."))
    max_steps: int = 12
    temperature: float = 0.2
    host: str | None = field(default_factory=lambda: os.environ.get("OLLAMA_HOST"))
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_tool_calls(
    message: Any, known_tools: set[str]
) -> list[tuple[str, dict[str, Any]]]:
    """Extract (tool_name, arguments) pairs from native tool_calls or JSON fallback."""
    raw_calls = _extract_attr_or_key(message, "tool_calls") or []
    parsed: list[tuple[str, dict[str, Any]]] = []

    for call in raw_calls:
        fn = _extract_attr_or_key(call, "function")
        if fn is None:
            continue
        name = _extract_attr_or_key(fn, "name", "")
        args = _extract_attr_or_key(fn, "arguments", {}) or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if name:
            parsed.append((name, dict(args)))

    if parsed:
        return parsed

    # Fallback for small local models that emit a single JSON tool call in text content.
    content = (_extract_attr_or_key(message, "content") or "").strip()
    if not content:
        return []

    candidate_text = content
    match = _JSON_BLOCK_RE.search(content)
    if match:
        candidate_text = match.group(1).strip()

    if candidate_text.startswith("{") and candidate_text.endswith("}"):
        try:
            payload = json.loads(candidate_text)
        except json.JSONDecodeError:
            return []
        if isinstance(payload, dict):
            name = payload.get("name")
            args = payload.get("arguments", {})
            if isinstance(name, str) and name in known_tools and isinstance(args, dict):
                return [(name, args)]

    return []


class CodingAgent:
    """Interactive ReAct coding agent using Ollama tool calling."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        toolkit: WorkspaceToolkit | None = None,
        client: Any = None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.toolkit = toolkit or WorkspaceToolkit(self.config.workspace_dir)
        self.client = client or ollama.Client(host=self.config.host)
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt}
        ]

    def reset(self) -> None:
        """Clear conversation history while keeping the system prompt."""
        self.messages = [{"role": "system", "content": self.config.system_prompt}]

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        tool_map = self.toolkit.tool_map()
        fn = tool_map.get(name)
        if fn is None:
            available = ", ".join(sorted(tool_map))
            return f"Unknown tool '{name}'. Available tools: {available}"
        try:
            return str(fn(**arguments))
        except Exception as exc:  # noqa: BLE001 - surface error back to the model
            return f"Tool '{name}' failed: {type(exc).__name__}: {exc}"

    def run(self, user_prompt: str) -> str:
        """Run a user request through the tool-calling loop and return the final reply."""
        self.messages.append({"role": "user", "content": user_prompt})
        tools = self.toolkit.tools()
        known_tools = {fn.__name__ for fn in tools}

        for _ in range(self.config.max_steps):
            response = self.client.chat(
                model=self.config.model,
                messages=self.messages,
                tools=tools,
                options={"temperature": self.config.temperature},
            )
            message = _extract_attr_or_key(response, "message")
            content = _extract_attr_or_key(message, "content") or ""
            tool_calls = _normalize_tool_calls(message, known_tools)

            assistant_record: dict[str, Any] = {"role": "assistant", "content": content}
            raw_tool_calls = _extract_attr_or_key(message, "tool_calls")
            if raw_tool_calls:
                assistant_record["tool_calls"] = [
                    {"function": {"name": name, "arguments": args}}
                    for name, args in tool_calls
                ]
            self.messages.append(assistant_record)

            if not tool_calls:
                return content.strip()

            for name, args in tool_calls:
                if self.on_tool_call:
                    self.on_tool_call(name, args)
                result = self._execute_tool(name, args)
                if self.on_tool_result:
                    self.on_tool_result(name, result)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": result,
                    }
                )

        return (
            f"Stopped after reaching max_steps ({self.config.max_steps}). "
            "You can continue the conversation or increase --max-steps."
        )
