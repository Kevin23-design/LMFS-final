#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL_DIR:?Set MODEL_DIR to the downloaded checkpoint directory}"
: "${CUDA_VISIBLE_DEVICES:?Select one available GPU}"
: "${VLLM_API_KEY:?Set VLLM_API_KEY in the environment}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
# Legacy Transformers needs a separate tokenizer/processor view.
model=$(python scripts/prepare.py "$MODEL_DIR")
exec vllm serve "$model" --host localhost --port "${VLLM_PORT:-8000}" \
  --served-model-name team-model --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.32}" \
  --max-model-len 32768 --max-num-seqs "${LMFS_MAX_NUM_SEQS:-48}" --max-num-batched-tokens 4096 \
  --limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-cache-gb 0 \
  --chat-template "$model/chat_template.jinja" --no-enable-log-requests \
  --enable-lora --max-lora-rank 64 --max-loras 3 --max-cpu-loras 3 \
  --lora-modules "s64-math=$MODEL_DIR/adapters/math" "s64-poem=$MODEL_DIR/adapters/poem" "r49-direct=$MODEL_DIR/adapters/chart"
