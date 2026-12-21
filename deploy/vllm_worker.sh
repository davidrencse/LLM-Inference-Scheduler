set -euo pipefail
: "${MODEL_PATH:?}" "${SCHED_SHIM_TOKEN:?}" "${PORT:?}"
VLLM_BIN="${VLLM_BIN:-vllm}"
export VLLM_NO_USAGE_STATS=1
EVENT_ARGS=()
if [ -n "${KV_EVENTS_PORT:-}" ]; then
  EVENT_ARGS=(--kv-events-config "{\"enable_kv_cache_events\": true, \"publisher\": \"zmq\", \"endpoint\": \"tcp://*:${KV_EVENTS_PORT}\", \"replay_endpoint\": \"tcp://*:$((KV_EVENTS_PORT + 1))\"}")
fi
exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name "${MODEL_NAME:?}" \
  --host "${HOST:-127.0.0.1}" --port "$PORT" \
  --api-server-count 1 \
  --middleware scheduler.workers.shim.SchedulerShim \
  --max-model-len "${CONTEXT_LIMIT:-4096}" \
  --max-num-seqs "${MAX_NUM_SEQS:-32}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-2048}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
  --block-size "${BLOCK_SIZE:-16}" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --generation-config vllm \
  "${EVENT_ARGS[@]}" \
  ${EXTRA_ARGS:-}
