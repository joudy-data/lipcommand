#!/usr/bin/env bash
# Project 05 setup for macOS and Linux (learner copy).
# Creates the private environment in .venv, downloads the face-landmark model
# (about 4 MB) into .cache, checks its checksum, loads it and checks the
# settings. Run it once, before you start Step 1.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it, open a new terminal, and run again:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

echo "== Creating the environment (Python 3.12 + pinned packages) =="
# --frozen: install exactly what uv.lock lists; never re-resolve versions.
uv sync --frozen

echo "== Downloading weights and loading the model =="
uv run python prefetch.py

echo "== Checking the settings =="
(cd starter && uv run python -m pytest tests/test_config.py -q)

echo "Done. Open project_05_student_guide.pdf and start Step 1 in starter/:"
echo "  cd starter"
