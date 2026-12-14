"""Unit tests for WorkspaceToolkit."""

from pathlib import Path
import pytest

from agent.tools import WorkspaceToolkit


def test_write_read_edit_and_list_files(tmp_path: Path) -> None:
    kit = WorkspaceToolkit(tmp_path)

    write_msg = kit.write_file("pkg/hello.py", "print('hello')\nprint('world')\n")
    assert "pkg/hello.py" in write_msg

    listed = kit.list_files()
    assert "pkg/" in listed
    assert "pkg/hello.py" in listed

    read_out = kit.read_file("pkg/hello.py")
    assert "1: print('hello')" in read_out
    assert "2: print('world')" in read_out

    edit_msg = kit.edit_file("pkg/hello.py", "world", "agent")
    assert "Updated pkg/hello.py" == edit_msg
    assert "agent" in (tmp_path / "pkg/hello.py").read_text(encoding="utf-8")


def test_search_text(tmp_path: Path) -> None:
    kit = WorkspaceToolkit(tmp_path)
    kit.write_file("a.py", "def greet():\n    return 'hi'\n")
    kit.write_file("b.py", "x = 42\n")

    result = kit.search_text("greet")
    assert "a.py:1: def greet():" in result
    assert "b.py" not in result


def test_path_traversal_blocked(tmp_path: Path) -> None:
    kit = WorkspaceToolkit(tmp_path)
    with pytest.raises(ValueError, match="outside workspace"):
        kit.read_file("../secret.txt")
    with pytest.raises(ValueError, match="outside workspace"):
        kit.write_file("/tmp/outside.txt", "nope")


def test_run_command_respects_confirmation(tmp_path: Path) -> None:
    denied_kit = WorkspaceToolkit(tmp_path, confirm_command=lambda _cmd: False)
    assert "cancelled" in denied_kit.run_command("echo hi").lower()

    allowed_kit = WorkspaceToolkit(tmp_path, confirm_command=lambda _cmd: True)
    output = allowed_kit.run_command("python3 -c \"print('ok')\"")
    assert "exit_code=0" in output
    assert "ok" in output
