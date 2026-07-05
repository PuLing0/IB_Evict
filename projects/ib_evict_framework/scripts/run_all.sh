#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-/mnt/sda/sijuzheng/models/qwen3_8b}"
PYTHON="${PYTHON:-python}"
DATASETS="${DATASETS:-qasper}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/results}"
SEED="${SEED:-42}"
MAX_CAPACITY="${MAX_CAPACITY:-512}"
GPU_POLL_INTERVAL="${GPU_POLL_INTERVAL:-60}"
GPU_MEMORY_IDLE_MB="${GPU_MEMORY_IDLE_MB:-1024}"
GPU_UTIL_IDLE_PCT="${GPU_UTIL_IDLE_PCT:-10}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

pick_two_idle_gpus() {
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    printf '%s\n' "$CUDA_VISIBLE_DEVICES"
    return 0
  fi

  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, -v max_mem="$GPU_MEMORY_IDLE_MB" -v max_util="$GPU_UTIL_IDLE_PCT" '
      {
        gsub(/ /, "", $1);
        gsub(/ /, "", $2);
        gsub(/ /, "", $3);
        if ($2 <= max_mem && $3 <= max_util) {
          idle[count++] = $1;
        }
      }
      END {
        if (count >= 2) {
          print idle[0] "," idle[1];
        } else {
          exit 1;
        }
      }
    '
}

wait_for_two_idle_gpus() {
  local visible
  while ! visible="$(pick_two_idle_gpus)"; do
    nvidia-smi
    printf 'Fewer than two idle GPUs found; retrying in %ss...\n' "$GPU_POLL_INTERVAL" >&2
    sleep "$GPU_POLL_INTERVAL"
  done
  nvidia-smi
  printf '%s\n' "$visible"
}

run_eval() {
  local method="$1"
  local capacity="$2"
  local visible
  visible="$(wait_for_two_idle_gpus)"

  CUDA_VISIBLE_DEVICES="$visible" \
  PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
  "$PYTHON" run_longbench.py \
    --method "$method" \
    --model_path "$MODEL" \
    --datasets "$DATASETS" \
    --max_capacity "$capacity" \
    --seed "$SEED" \
    --output_dir "$OUTPUT_DIR"
}

run_eval fullkv -1
run_eval capkv "$MAX_CAPACITY"
run_eval ibevict "$MAX_CAPACITY"
