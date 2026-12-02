#!/usr/bin/env bash
# Avvia lo Studio Video CIA Marche in Codespace.
# Uso: OPENROUTER_API_KEY=sk-or-... bash codespace/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "ERRORE: esporta OPENROUTER_API_KEY prima di avviare (nei secrets del Codespace o: export OPENROUTER_API_KEY=sk-or-...)" >&2
  exit 1
fi

export PORT="${PORT:-8080}"
mkdir -p "${OUT_DIR:-$(pwd)/CIA_Video_Studio}"

exec python3 codespace/studio_codespace.py
