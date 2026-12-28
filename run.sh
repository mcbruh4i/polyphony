#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -f .venv/polyphony-ready ] || python3.11 setup_app.py
exec .venv/bin/python -m polyphony "$@"
