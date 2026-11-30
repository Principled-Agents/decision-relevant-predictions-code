#!/usr/bin/env bash
# Serve the judge's base model on an OpenAI-compatible endpoint with vLLM.
# Usage (from the project directory): scripts/serve_judge.sh MODEL [PORT] [MEM] [MAX_SEQS]
#   MEM is the share of the GPU's memory the server takes (keep it small when the trainer shares the card);
#   MAX_SEQS the number of concurrent sequences (keep judge.concurrency at or below it).
# Environment:
#   LORA=name=path   also serve a LoRA adapter under `name`: the distilled judge of scripts/train_judge.py, which
#                    the configs request as judge.served_model `judge-lora`. Requests naming the base model get
#                    the base model (the reasoning judge of scripts/judge_data.py).
#   POLICY_LORA=1    also serve the policy as a LoRA adapter loaded at runtime (train.vllm_mode shared,
#                    eval.backend shared): the trainer or the evaluation loads each adapter through
#                    /v1/load_lora_adapter. Two adapters are active at once at most (the judge's and the policy's).
#   SLEEP=1          let the trainer put the server to sleep during the optimizer step (judge.sleep_during_update).
#   MAX_LORA_RANK    the largest adapter rank the server accepts (default 64; the adapters here have rank 16).
#   MAX_MODEL_LEN    the longest prompt plus generation the server accepts (default 8192).
MODEL="${1:?model, e.g. ibm-granite/granite-4.2-8b}"
PORT="${2:-8101}"
MEM="${3:-0.3}"
MAX_SEQS="${4:-64}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
SLEEP_ARGS=()
if [ "${SLEEP:-0}" = "1" ]; then SLEEP_ARGS=(--enable-sleep-mode); export VLLM_SERVER_DEV_MODE=1; fi
LORA_ARGS=()
if [ -n "${LORA:-}" ] || [ "${POLICY_LORA:-0}" = "1" ]; then
    LORA_ARGS=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-64}" --max-loras 2 --max-cpu-loras 4)
    if [ -n "${LORA:-}" ]; then LORA_ARGS+=(--lora-modules "$LORA"); fi
    if [ "${POLICY_LORA:-0}" = "1" ]; then export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True; fi
fi
# --enable-prefix-caching: the reasoning judge's answer stage reuses the prompt and reasoning prefix.
# --no-async-scheduling: with vLLM 0.27.1's async scheduler, a request preempted while its last prefill chunk is in
# flight comes back with stale prompt log-probabilities, which the logits judge reads, and the engine stops.
exec vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization "$MEM" --max-num-seqs "$MAX_SEQS" \
    --max-model-len "$MAX_MODEL_LEN" --dtype bfloat16 --served-model-name "$MODEL" --enable-prefix-caching \
    --no-async-scheduling "${SLEEP_ARGS[@]}" "${LORA_ARGS[@]}"
