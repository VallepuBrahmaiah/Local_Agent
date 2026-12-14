"""Streamlit entrypoint for the local AI coding agent."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

try:
    from agent.web import render_app
except ModuleNotFoundError as exc:
    venv_streamlit = ROOT_DIR / ".venv" / "bin" / "streamlit"
    raise SystemExit(
        f"Missing dependency ({exc.name}) in Python interpreter: {sys.executable}\n"
        f"Run the app using the project virtualenv instead:\n"
        f"  {venv_streamlit} run {Path(__file__).resolve()}"
    ) from exc

if __name__ == "__main__":
    render_app()
