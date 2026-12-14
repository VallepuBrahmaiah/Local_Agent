"""Command-line interface for the local AI coding agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent.core import AgentConfig, CodingAgent
from agent.tools import WorkspaceToolkit


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Local Python AI coding and automation agent powered by Ollama.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Optional one-shot task prompt. Omit to start an interactive session.",
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=["ollama", "gemini"],
        default="ollama",
        help="Model provider: 'ollama' (local) or 'gemini' (cloud).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model name (defaults to qwen2.5:1.5b for ollama or gemini-3.5-flash-lite for gemini).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Gemini API key (defaults to GEMINI_API_KEY or GOOGLE_API_KEY).",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        default=".",
        help="Workspace directory the agent is scoped to (default: current directory).",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Auto-approve run_command tool executions without prompting.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=12,
        help="Maximum reasoning/tool steps per user prompt (default: 12).",
    )
    return parser


def _prompt_command_approval(command: str) -> bool:
    try:
        answer = input(f"\n[approve] Run command `{command}`? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


def _print_tool_call(name: str, args: dict[str, Any]) -> None:
    formatted_args = json.dumps(args, ensure_ascii=False)
    print(f"  -> tool: {name}({formatted_args})")


def _print_tool_result(name: str, result: str) -> None:
    preview = result.splitlines()[0] if result else ""
    if len(preview) > 100 or "\n" in result:
        preview = f"{preview[:97]}..." if len(preview) > 100 else f"{preview} ..."
    print(f"  <- {name}: {preview}")


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  /help          Show this help message\n"
        "  /tools         List available agent tools\n"
        "  /model <name>  Switch the active Ollama model\n"
        "  /clear         Clear conversation history\n"
        "  /exit          Quit the interactive session\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config = AgentConfig(
        provider=args.provider,
        model=args.model or "",
        workspace_dir=Path(args.workspace),
        max_steps=args.max_steps,
        api_key=args.api_key or None,
    )

    confirm_cb = None if args.yes else _prompt_command_approval
    toolkit = WorkspaceToolkit(config.workspace_dir, confirm_command=confirm_cb)
    agent = CodingAgent(
        config=config,
        toolkit=toolkit,
        on_tool_call=_print_tool_call,
        on_tool_result=_print_tool_result,
    )

    if args.prompt:
        reply = agent.run(args.prompt)
        print(f"\n{reply}")
        return 0

    print(
        f"Local Coding Agent | model={config.model} | workspace={toolkit.workspace_dir}"
    )
    print("Type a task, or '/help' for commands.")

    while True:
        try:
            user_input = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            print("Bye.")
            return 0
        if user_input == "/help":
            _print_help()
            continue
        if user_input == "/clear":
            agent.reset()
            print("Conversation cleared.")
            continue
        if user_input == "/tools":
            print("Available tools:", ", ".join(sorted(toolkit.tool_map())))
            continue
        if user_input.startswith("/model"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print(f"Current model: {agent.config.model}")
            else:
                agent.config.model = parts[1].strip()
                print(f"Switched model to: {agent.config.model}")
            continue

        try:
            reply = agent.run(user_input)
        except Exception as exc:  # noqa: BLE001
            print(f"\nerror> {exc}", file=sys.stderr)
            continue

        print(f"\nagent>\n{reply}")


if __name__ == "__main__":
    raise SystemExit(main())
