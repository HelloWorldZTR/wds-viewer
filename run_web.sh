#!/bin/zsh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: ./run_web.sh <wds_input_dir_or_tar_or_glob>"
  echo "Example: ./run_web.sh /share_data/zhangtingrui/datasets/taco_v3"
  exit 1
fi

INPUT="$1"
FRAMES_PER_EPISODE="${WDS_REVIEW_FRAMES_PER_EPISODE:-8}"
THUMB_SIZE="${WDS_REVIEW_THUMB_SIZE:-224}"
EPISODES_PER_PAGE="${WDS_REVIEW_EPISODES_PER_PAGE:-8}"
HOST="${WDS_REVIEW_HOST:-localhost}"
PORT="${WDS_REVIEW_PORT:-5000}"
ENV_NAME="${WDS_REVIEW_ENV:-egocls}"

if [[ -z "${WDS_REVIEW_AUTH_TOKEN:-}" ]]; then
  echo "[error] WDS_REVIEW_AUTH_TOKEN is not set."
  echo "Example:"
  echo "  export WDS_REVIEW_AUTH_TOKEN='your-token-here'"
  exit 1
fi

echo "[check] verifying Flask is installed in conda env $ENV_NAME"
if ! conda run --no-capture-output -n "$ENV_NAME" python -u -c "import flask" >/dev/null 2>&1; then
  echo "[error] conda env $ENV_NAME does not have Flask installed."
  echo "Install it first, for example:"
  echo "  conda run -n $ENV_NAME pip install flask"
  exit 1
fi

echo "[prepare] input=$INPUT"
prepare_args=(
  prepare
  --input "$INPUT"
  --frames-per-episode "$FRAMES_PER_EPISODE"
  --thumb-size "$THUMB_SIZE"
)

if [[ -n "${WDS_REVIEW_DB:-}" ]]; then
  prepare_args+=(--db "$WDS_REVIEW_DB")
fi

if [[ -n "${WDS_REVIEW_CACHE_DIR:-}" ]]; then
  prepare_args+=(--cache-dir "$WDS_REVIEW_CACHE_DIR")
fi

if [[ "${WDS_REVIEW_OVERWRITE_EXISTING:-0}" == "1" ]]; then
  prepare_args+=(--overwrite-existing)
fi

conda run --no-capture-output -n "$ENV_NAME" python -u "$REPO_ROOT/vis/wds_review_app.py" "${prepare_args[@]}"

echo "[serve] http://$HOST:$PORT"
serve_args=(
  serve
  --input "$INPUT"
  --episodes-per-page "$EPISODES_PER_PAGE"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "${WDS_REVIEW_DB:-}" ]]; then
  serve_args+=(--db "$WDS_REVIEW_DB")
fi

if [[ -n "${WDS_REVIEW_CACHE_DIR:-}" ]]; then
  serve_args+=(--cache-dir "$WDS_REVIEW_CACHE_DIR")
fi

conda run --no-capture-output -n "$ENV_NAME" python -u "$REPO_ROOT/vis/wds_review_app.py" "${serve_args[@]}"
