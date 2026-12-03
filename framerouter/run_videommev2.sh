#!/usr/bin/env bash
set -euo pipefail

# Example command for the paper's FrameRouter setting.
# Set these environment variables to match the machine where vLLM and Video-MME-v2 are hosted.

PARQUET="${PARQUET:?Set PARQUET to the Video-MME-v2 parquet file}"
VIDEO_DIR="${VIDEO_DIR:?Set VIDEO_DIR to the extracted video directory}"
SUBTITLE_DIR="${SUBTITLE_DIR:?Set SUBTITLE_DIR to the subtitle JSONL directory}"
OUTPUT_DIR="${OUTPUT_DIR:-results/framerouter_think_sub}"
MODEL="${MODEL:-qwen35-think}"
BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"
API_KEY="${OPENAI_API_KEY:-EMPTY}"
PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" "$(dirname "$0")/run_framerouter.py" \
  --parquet "$PARQUET" \
  --video-dir "$VIDEO_DIR" \
  --subtitle-dir "$SUBTITLE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  --api-key "$API_KEY" \
  --with-subtitle \
  --subtitle-interleave \
  --thinking \
  --low-frames 48 \
  --mid-frames 64 \
  --high-frames 96 \
  --parser-max-tokens 160 \
  --answer-max-tokens 1024 \
  --temperature 0.0 \
  --concurrency "${CONCURRENCY:-8}"
