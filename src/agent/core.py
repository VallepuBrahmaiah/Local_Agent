"""Core ReAct / tool-calling agent loop supporting Ollama and Google Gemini."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ollama
from google import genai
from google.genai import types

from agent.tools import WorkspaceToolkit

DEFAULT_SYSTEM_PROMPT = """You are a helpful AI coding and task automation assistant.
You operate inside a scoped workspace directory using the tools provided to you.

Guidelines:
- Use `list_files`, `search_text`, and `read_file` to inspect existing files before editing.
- Use `write_file` to create new files and `edit_file` for targeted edits.
- Use `run_command` to run scripts, tests, or CLI tools and verify your work.
- Never fabricate command outputs or file contents—always rely on actual tool results.
- Once the task is complete and verified, provide a clear, concise summary of what you did.
"""

DEFAULT_MODELS = {
    "ollama": "qwen2.5:1.5b",
    "gemini": "gemini-3.5-flash-lite",
}

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class AgentConfig:
    """Configuration for CodingAgent."""

    provider: str = field(default_factory=lambda: os.environ.get("AGENT_PROVIDER", "ollama"))
    model: str = ""
    workspace_dir: Path = field(default_factory=lambda: Path("."))
    max_steps: int = 12
    temperature: float = 0.2
    host: str | None = field(default_factory=lambda: os.environ.get("OLLAMA_HOST"))
    api_key: str | None = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    )
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    def __post_init__(self) -> None:
        self.provider = self.provider.lower().strip()
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(
                f"Unsupported provider '{self.provider}'. Choose 'ollama' or 'gemini'."
            )
        if not self.model:
            if self.provider == "ollama":
                self.model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODELS["ollama"])
            else:
                self.model = os.environ.get("GEMINI_MODEL", DEFAULT_MODELS["gemini"])


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_ollama_tool_calls(
    message: Any, known_tools: set[str]
) -> list[tuple[str, dict[str, Any]]]:
    """Extract (tool_name, arguments) pairs from native Ollama tool_calls or JSON fallback."""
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


def _messages_to_gemini_contents(messages: list[dict[str, Any]]) -> list[types.Content]:
    """Convert internal chat history into Gemini Content objects."""
    contents: list[types.Content] = []
    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        role = msg.get("role")
        if role == "system":
            idx += 1
            continue
        if role == "user":
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=str(msg.get("content", "")))],
                )
            )
            idx += 1
            continue
        if role == "assistant":
            raw_content = msg.get("_gemini_content")
            if raw_content is not None:
                contents.append(raw_content)
            else:
                parts: list[types.Part] = []
                if msg.get("content"):
                    parts.append(types.Part.from_text(text=str(msg["content"])))
                for tc in msg.get("tool_calls", []):
                    fn = tc.get("function", {})
                    parts.append(
                        types.Part.from_function_call(
                            name=fn.get("name", ""),
                            args=dict(fn.get("arguments", {})),
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            idx += 1
            continue
        if role == "tool":
            # Group consecutive tool responses into one user Content message as Gemini expects.
            tool_parts: list[types.Part] = []
            while idx < len(messages) and messages[idx].get("role") == "tool":
                tmsg = messages[idx]
                tool_parts.append(
                    types.Part.from_function_response(
                        name=str(tmsg.get("tool_name", "")),
                        response={"result": str(tmsg.get("content", ""))},
                    )
                )
                idx += 1
            contents.append(types.Content(role="user", parts=tool_parts))
            continue
        idx += 1
    return contents


class CodingAgent:
    """Interactive ReAct coding agent supporting Ollama and Google Gemini."""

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
        self.client = client if client is not None else self._create_client()
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt}
        ]

    def _create_client(self) -> Any:
        if self.config.provider == "gemini":
            if not self.config.api_key:
                raise ValueError(
                    "Gemini API key is required. Set GEMINI_API_KEY or enter it in the sidebar."
                )
            return genai.Client(api_key=self.config.api_key)
        return ollama.Client(host=self.config.host)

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

    def _step_ollama(
        self, tools: list[Callable[..., str]], known_tools: set[str]
    ) -> tuple[str, list[tuple[str, dict[str, Any]]], dict[str, Any]]:
        ollama_messages = [
            {k: v for k, v in msg.items() if not k.startswith("_")}
            for msg in self.messages
        ]
        response = self.client.chat(
            model=self.config.model,
            messages=ollama_messages,
            tools=tools,
            options={"temperature": self.config.temperature},
        )
        message = _extract_attr_or_key(response, "message")
        content = _extract_attr_or_key(message, "content") or ""
        tool_calls = _normalize_ollama_tool_calls(message, known_tools)

        assistant_record: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls and _extract_attr_or_key(message, "tool_calls"):
            assistant_record["tool_calls"] = [
                {"function": {"name": name, "arguments": args}}
                for name, args in tool_calls
            ]
        return content, tool_calls, assistant_record

    def _step_gemini(
        self, tools: list[Callable[..., str]]
    ) -> tuple[str, list[tuple[str, dict[str, Any]]], dict[str, Any]]:
        contents = _messages_to_gemini_contents(self.messages)
        gen_config = types.GenerateContentConfig(
            system_instruction=self.config.system_prompt,
            tools=tools,
            temperature=self.config.temperature,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        response = self.client.models.generate_content(
            model=self.config.model,
            contents=contents,
            config=gen_config,
        )

        candidates = getattr(response, "candidates", None) or []
        raw_content = candidates[0].content if candidates else None

        text_parts: list[str] = []
        tool_calls: list[tuple[str, dict[str, Any]]] = []

        if raw_content is not None and getattr(raw_content, "parts", None):
            for part in raw_content.parts:
                if getattr(part, "text", None) and not getattr(part, "thought", False):
                    text_parts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    tool_calls.append((fc.name, dict(getattr(fc, "args", None) or {})))
        else:
            if getattr(response, "text", None):
                text_parts.append(response.text)
            for fc in getattr(response, "function_calls", None) or []:
                if getattr(fc, "name", None):
                    tool_calls.append((fc.name, dict(getattr(fc, "args", None) or {})))

        content = "\n".join(text_parts).strip()
        assistant_record: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_record["tool_calls"] = [
                {"function": {"name": name, "arguments": args}}
                for name, args in tool_calls
            ]
        if raw_content is not None:
            assistant_record["_gemini_content"] = raw_content
        return content, tool_calls, assistant_record

    def run(self, user_prompt: str) -> str:
        """Run a user request through the tool-calling loop and return the final reply."""
        self.messages.append({"role": "user", "content": user_prompt})
        tools = self.toolkit.tools()
        known_tools = {fn.__name__ for fn in tools}

        for _ in range(self.config.max_steps):
            if self.config.provider == "gemini":
                content, tool_calls, assistant_record = self._step_gemini(tools)
            else:
                content, tool_calls, assistant_record = self._step_ollama(tools, known_tools)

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
