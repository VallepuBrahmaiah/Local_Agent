"""Unit tests for the Streamlit web UI helpers and app rendering."""

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from agent.web import (
    DEFAULT_OLLAMA_MODEL,
    build_agent,
    build_workspace_zip,
    list_gemini_models,
    list_installed_models,
    list_workspace_files,
)


class _FakeListClient:
    def __init__(self, models: list[str] | None = None, should_fail: bool = False) -> None:
        self._models = models or []
        self._should_fail = should_fail

    def list(self) -> SimpleNamespace:
        if self._should_fail:
            raise ConnectionError("Ollama unavailable")
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self._models])


def test_list_installed_models_returns_models_or_fallback() -> None:
    assert list_installed_models(_FakeListClient(["qwen2.5:1.5b", "llama3.2:3b"])) == [
        "qwen2.5:1.5b",
        "llama3.2:3b",
    ]
    assert list_installed_models(_FakeListClient(should_fail=True)) == [DEFAULT_OLLAMA_MODEL]


def test_list_gemini_models_filters_and_prioritizes_default() -> None:
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: [
                SimpleNamespace(
                    name="models/embedding-001",
                    supported_actions=["embedContent"],
                ),
                SimpleNamespace(
                    name="models/gemini-3.5-pro",
                    supported_actions=["generateContent"],
                ),
                SimpleNamespace(
                    name="models/gemini-3.5-flash-lite",
                    supported_actions=["generateContent"],
                ),
            ]
        )
    )
    models = list_gemini_models("test-key", client=fake_client)
    assert models == ["gemini-3.5-flash-lite", "gemini-3.5-pro"]


def test_build_agent_respects_allow_commands_flag(tmp_path: Path) -> None:
    locked_agent = build_agent(
        model="qwen2.5:1.5b",
        workspace_dir=tmp_path,
        max_steps=5,
        temperature=0.1,
        allow_commands=False,
    )
    assert "cancelled" in locked_agent.toolkit.run_command("echo hi").lower()

    unlocked_agent = build_agent(
        model="qwen2.5:1.5b",
        workspace_dir=tmp_path,
        max_steps=5,
        temperature=0.1,
        allow_commands=True,
    )
    assert "hi" in unlocked_agent.toolkit.run_command("echo hi")


def test_streamlit_app_renders_without_exceptions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "workspace").mkdir()
    (tmp_path / "workspace" / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr("agent.web.list_installed_models", lambda **_kwargs: ["qwen2.5:1.5b"])
    monkeypatch.setattr("agent.web._is_ollama_reachable", lambda _host: False)

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path)).run()

    assert not at.exception
    assert at.header[0].value == "Chat with your AI Coding Agent"
    assert len(at.chat_input) == 1


def test_list_workspace_files_and_build_zip(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "ignored.pyc").write_bytes(b"123")

    assert list_workspace_files(tmp_path) == ["src/main.py"]

    archive_bytes = build_workspace_zip(tmp_path)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        assert zf.namelist() == ["src/main.py"]
        assert zf.read("src/main.py") == b"print('ok')\n"
