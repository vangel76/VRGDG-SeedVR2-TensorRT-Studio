#!/usr/bin/env bash
# Desktop launcher: start Studio, open the browser once the port answers,
# keep the terminal attached so Ctrl+C (or closing the window) stops the server.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
URL="http://127.0.0.1:7870/"

if [[ ! -x .venv/bin/python ]]; then
    echo 'The Linux virtual environment is missing. Run scripts/install.sh first.' >&2
    read -r -p 'Press Enter to close.'
    exit 1
fi

if curl -fsS -o /dev/null "$URL" 2>/dev/null; then
    echo "Studio already running at $URL"
    xdg-open "$URL" >/dev/null 2>&1 || true
    exit 0
fi

(
    for _ in $(seq 1 120); do
        sleep 1
        if curl -fsS -o /dev/null "$URL" 2>/dev/null; then
            xdg-open "$URL" >/dev/null 2>&1 || true
            exit 0
        fi
    done
) &

exec ./run.sh
