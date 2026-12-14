"""Workspace-scoped coding and automation tools for the agent."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"}
MAX_OUTPUT_CHARS = 8000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - limit
    return f"{text[:half]}\n\n... [{omitted} characters omitted] ...\n\n{text[-half:]}"


class WorkspaceToolkit:
    """Provides safe file and command execution tools bound to a workspace directory."""

    def __init__(
        self,
        workspace_dir: str | Path,
        command_timeout: int = 30,
        confirm_command: Callable[[str], bool] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.command_timeout = command_timeout
        self.confirm_command = confirm_command

    def resolve_path(self, path: str) -> Path:
        """Resolve a path and ensure it stays within the workspace directory."""
        if not path or path == ".":
            return self.workspace_dir
        candidate = Path(path)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (self.workspace_dir / candidate).resolve()
        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError as exc:
            raise ValueError(
                f"Access denied: '{path}' resolves outside workspace '{self.workspace_dir}'."
            ) from exc
        return resolved

    def list_files(self, directory: str = ".") -> str:
        """List files and subdirectories inside a workspace directory.

        Args:
            directory: Relative path inside the workspace to list (default '.').
        """
        target = self.resolve_path(directory)
        if not target.exists():
            return f"Directory not found: {directory}"
        if not target.is_dir():
            return f"Not a directory: {directory}"

        entries: list[str] = []
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            rel_root = Path(root).relative_to(self.workspace_dir)
            prefix = "" if str(rel_root) == "." else f"{rel_root}/"
            for d in dirs:
                entries.append(f"{prefix}{d}/")
            for f in sorted(files):
                entries.append(f"{prefix}{f}")
            if len(entries) >= 200:
                entries.append("... (truncated at 200 entries)")
                break

        return "\n".join(entries) if entries else "(empty workspace)"

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        """Read lines from a text file in the workspace with line numbers.

        Args:
            path: Relative path to the file inside the workspace.
            start_line: 1-based starting line number (default 1).
            end_line: 1-based ending line number inclusive (default 200).
        """
        target = self.resolve_path(path)
        if not target.exists():
            return f"File not found: {path}"
        if not target.is_file():
            return f"Not a regular file: {path}"

        start = max(1, int(start_line))
        end = max(start, int(end_line))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[start - 1 : end]
        if not selected:
            return f"(no lines in range {start}-{end}; file has {len(lines)} lines)"

        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start)]
        return _truncate("\n".join(numbered))

    def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a file inside the workspace.

        Args:
            path: Relative path to the file inside the workspace.
            content: Full text content to write to the file.
        """
        target = self.resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rel = target.relative_to(self.workspace_dir)
        return f"Wrote {len(content)} bytes to {rel}"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        """Replace an exact occurrence of text in an existing workspace file.

        Args:
            path: Relative path to the file inside the workspace.
            old_text: Exact substring to replace.
            new_text: Replacement text.
        """
        target = self.resolve_path(path)
        if not target.exists():
            return f"File not found: {path}"
        text = target.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count == 0:
            return f"Target text not found in {path}."
        if count > 1:
            return f"Target text matched {count} times in {path}; provide more context."
        updated = text.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Updated {target.relative_to(self.workspace_dir)}"

    def search_text(self, query: str, directory: str = ".") -> str:
        """Search for a text string across files in the workspace.

        Args:
            query: Substring to search for (case-sensitive).
            directory: Relative subdirectory to search (default '.').
        """
        if not query:
            return "Query must not be empty."
        target = self.resolve_path(directory)
        if not target.exists():
            return f"Directory not found: {directory}"

        matches: list[str] = []
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            for fname in sorted(files):
                fpath = Path(root) / fname
                try:
                    content = fpath.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                rel = fpath.relative_to(self.workspace_dir)
                for lineno, line in enumerate(content.splitlines(), start=1):
                    if query in line:
                        matches.append(f"{rel}:{lineno}: {line.strip()}")
                        if len(matches) >= 50:
                            matches.append("... (truncated at 50 matches)")
                            return "\n".join(matches)
        return "\n".join(matches) if matches else f"No matches found for '{query}'."

    def run_command(self, command: str) -> str:
        """Execute a shell command inside the workspace directory.

        Args:
            command: Shell command to run.
        """
        if not command.strip():
            return "Command must not be empty."
        if self.confirm_command is not None and not self.confirm_command(command):
            return "Command execution cancelled by user."

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.workspace_dir,
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {self.command_timeout}s."

        parts = [f"exit_code={proc.returncode}"]
        if proc.stdout.strip():
            parts.append(f"stdout:\n{proc.stdout.rstrip()}")
        if proc.stderr.strip():
            parts.append(f"stderr:\n{proc.stderr.rstrip()}")
        return _truncate("\n".join(parts))

    def tools(self) -> list[Callable[..., str]]:
        """Return the list of tool callables exposed to the model."""
        return [
            self.list_files,
            self.read_file,
            self.write_file,
            self.edit_file,
            self.search_text,
            self.run_command,
        ]

    def tool_map(self) -> dict[str, Callable[..., str]]:
        """Return a mapping of tool name to callable."""
        return {fn.__name__: fn for fn in self.tools()}
