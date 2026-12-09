#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 ]]; then
  printf 'Usage: %s RUN_ID MODEL_DIR REVISION CODE_COMMIT [model benchmark options]\n' "$0" >&2
  exit 2
fi
run_id=$1
[[ "$run_id" =~ ^[a-zA-Z0-9._-]+$ ]]
model_dir=$2
revision=$3
commit=$4
shift 4
mkdir -p results/raw results/logs
mkdir "results/logs/$run_id"
log_dir="results/logs/$run_id"
result="results/raw/$run_id.jsonl"
[[ ! -e "$result" ]]
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python="${CODEDKV_PYTHON:-.venv/bin/python}"
command=(timeout --signal=TERM --kill-after=30s 30m "$python" -m scripts.run_model
  --config configs/phase2-smoke.json --model "$model_dir" --revision "$revision"
  --code-commit "$commit" --output "$result" "$@")
printf '%q ' "${command[@]}" > "$log_dir/command.sh"
printf '\n' >> "$log_dir/command.sh"
printf '%s\n' "$$" > "$log_dir/pid"
printf '%s\n' "$CUDA_VISIBLE_DEVICES" > "$log_dir/device"
date -u +%FT%TZ > "$log_dir/start"
set +e
/usr/bin/time -v -o "$log_dir/resources.txt" "${command[@]}" > "$log_dir/console.txt" 2>&1
result_code=$?
set -e
printf '%s\n' "$result_code" > "$log_dir/exit"
date -u +%FT%TZ > "$log_dir/end"
exit "$result_code"
