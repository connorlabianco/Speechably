#!/bin/bash
# Serve the worker with a model pack on this machine and run run_browser.cjs (e.g. inside a Slurm job).
#   SPEECHABLY_PACK=<unpacked pack> WHISPER_DIR=<whisper copy> run_job.sh <out.json> <audio dir> <files...>
# Env: ISOLATE=1 (threads), ROWS_JSON, TWO_PHASE, PORT. Needs node and playwright on PATH / NODE_PATH.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
public=$here/../../frontend/public
out=$1 audio=$2; shift 2
export PORT=${PORT:-$((8800 + RANDOM % 900))}
node "$here/server.cjs" "$public" "$SPEECHABLY_PACK" "$WHISPER_DIR" "$audio" &
srv=$!; trap 'kill $srv' EXIT; sleep 2
node "$here/run_browser.cjs" "$out" "$@"
