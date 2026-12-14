"""Unit tests for CodingAgent loop with mocked Ollama and Gemini clients."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.core import AgentConfig, CodingAgent
from agent.tools import WorkspaceToolkit


class FakeOllamaClient:
    """Deterministic fake Ollama client that replays scripted responses."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self._responses.pop(0)


class FakeGeminiClient:
    """Deterministic fake Gemini client that replays scripted responses."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self._responses.pop(0)


def test_agent_executes_native_tool_calls_and_returns_reply(tmp_path: Path) -> None:
    client = FakeOllamaClient(
        [
            {
                "message": SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name="write_file",
                                arguments={"path": "note.txt", "content": "hello agent"},
                            )
                        )
                    ],
                )
            },
            {
                "message": SimpleNamespace(
                    content="Created note.txt successfully.",
                    tool_calls=[],
                )
            },
        ]
    )
    kit = WorkspaceToolkit(tmp_path)
    agent = CodingAgent(config=AgentConfig(workspace_dir=tmp_path), toolkit=kit, client=client)

    reply = agent.run("Write hello agent to note.txt")

    assert reply == "Created note.txt successfully."
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "hello agent"
    assert len(client.calls) == 2


def test_agent_handles_json_fallback_tool_call(tmp_path: Path) -> None:
    client = FakeOllamaClient(
        [
            {
                "message": {
                    "content": '```json\n{"name": "write_file", "arguments": {"path": "calc.py", "content": "print(2 + 3)"}}\n```',
                    "tool_calls": [],
                }
            },
            {
                "message": {
                    "content": '```json\n{"name": "run_command", "arguments": {"command": "python3 calc.py"}}\n```',
                    "tool_calls": [],
                }
            },
            {
                "message": {
                    "content": "calc.py printed 5.",
                    "tool_calls": [],
                }
            },
        ]
    )
    kit = WorkspaceToolkit(tmp_path)
    agent = CodingAgent(config=AgentConfig(workspace_dir=tmp_path), toolkit=kit, client=client)

    reply = agent.run("Create calc.py printing 2+3 and run it.")

    assert reply == "calc.py printed 5."
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert len(tool_messages) == 2
    assert "5" in tool_messages[1]["content"]


def test_agent_recovers_from_tool_errors(tmp_path: Path) -> None:
    client = FakeOllamaClient(
        [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "read_file", "arguments": {"path": "../bad.txt"}}}
                    ],
                }
            },
            {
                "message": {
                    "content": "Cannot read outside the workspace.",
                    "tool_calls": [],
                }
            },
        ]
    )
    kit = WorkspaceToolkit(tmp_path)
    agent = CodingAgent(config=AgentConfig(workspace_dir=tmp_path), toolkit=kit, client=client)

    reply = agent.run("Read ../bad.txt")
    assert reply == "Cannot read outside the workspace."
    tool_msg = [m for m in agent.messages if m["role"] == "tool"][0]
    assert "Access denied" in tool_msg["content"]


def test_gemini_agent_executes_tool_calls_and_replies(tmp_path: Path) -> None:
    client = FakeGeminiClient(
        [
            SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            role="model",
                            parts=[
                                SimpleNamespace(
                                    text=None,
                                    thought=False,
                                    function_call=SimpleNamespace(
                                        name="write_file",
                                        args={"path": "app.txt", "content": "gemini ok"},
                                    ),
                                )
                            ],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            role="model",
                            parts=[
                                SimpleNamespace(
                                    text="Created app.txt via Gemini.",
                                    thought=False,
                                    function_call=None,
                                )
                            ],
                        )
                    )
                ]
            ),
        ]
    )
    kit = WorkspaceToolkit(tmp_path)
    agent = CodingAgent(
        config=AgentConfig(provider="gemini", workspace_dir=tmp_path, api_key="test-key"),
        toolkit=kit,
        client=client,
    )

    reply = agent.run("Write gemini ok to app.txt")

    assert reply == "Created app.txt via Gemini."
    assert (tmp_path / "app.txt").read_text(encoding="utf-8") == "gemini ok"
    assert len(client.calls) == 2

