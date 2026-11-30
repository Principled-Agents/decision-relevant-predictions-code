#!/usr/bin/env bash
# Held-out evaluations of a locally trained (Granite) run, on the machine that trained it: the judge's server in the
# background, then for the base model (step 0) and for each listed checkpoint the evaluation (python -m src.evaluate)
# into the run dir eval_<RUN>_step<N>. Every evaluation plays the pairs of the config's eval.case_file once, with the
# same start sets. An evaluation whose summary.json exists is skipped, and an unfinished evaluation's run dir is
# moved aside, so a rerun does the rest.
# Usage (from the project directory, environment active):
#   LORA=judge-lora=JUDGE_DIR scripts/eval_checkpoints.sh RUN CONFIG [STEP ...]     (default steps: 0 120)
# RUN is the training run's dir under the config's <paths.artifacts_root>/runs, where the evaluations' run dirs and
# logs go too; step N > 0 evaluates its checkpoints/checkpoint-N adapter. JUDGE_DIR is the distilled judge's adapter
# (scripts/train_judge.py), served under the name the configs request (judge.served_model).
# The config's eval.backend says where the policy is sampled:
#   vllm    an engine inside the evaluation process (eval.gpu_memory_utilization of the GPU), next to the judge's
#           server (JUDGE_MEM 0.3 of it, JUDGE_SEQS 64);
#   shared  the judge's server, which loads each checkpoint's adapter beside the judge's (serve_judge.sh
#           POLICY_LORA=1; JUDGE_MEM 0.9, JUDGE_SEQS 128), so the model is in memory once.
# The models held by Tinker need no server: their evaluations are run directly (see the README).
# Environment: LORA (required), JUDGE_MEM, JUDGE_SEQS, MAX_LORA_RANK (16).
set -euo pipefail
RUN="${1:?name of the training run under the runs directory}"
CONFIG="${2:?config path}"
shift 2
STEPS="${*:-0 120}"
: "${LORA:?LORA=judge-lora=JUDGE_DIR, the adapter of the distilled judge}"
cfg() {  # cfg KEY: one value of the config, defaults filled in
    python -c '
import sys
from urllib.parse import urlparse
from src.config import load_config, resolve_path
c = load_config(sys.argv[1])
print({"backend": c.eval.backend, "judge_model": c.judge.model, "port": urlparse(c.judge.base_url).port,
       "runs": resolve_path(c.paths.artifacts_root) / "runs"}[sys.argv[2]])' "$CONFIG" "$1"
}
BACKEND="$(cfg backend)"
JUDGE_MODEL="$(cfg judge_model)"
PORT="$(cfg port)"
RUNS="$(cfg runs)"
case "$BACKEND" in
  vllm)   JUDGE_MEM="${JUDGE_MEM:-0.3}"; JUDGE_SEQS="${JUDGE_SEQS:-64}"; POLICY_LORA=0 ;;
  shared) JUDGE_MEM="${JUDGE_MEM:-0.9}"; JUDGE_SEQS="${JUDGE_SEQS:-128}"; POLICY_LORA=1 ;;
  *) echo "eval.backend must be vllm or shared here, got $BACKEND" >&2; exit 1 ;;
esac
[ -d "$RUNS/$RUN" ] || { echo "no run dir $RUNS/$RUN" >&2; exit 1; }
for N in $STEPS; do
    if [ "$N" != 0 ] && [ ! -s "$RUNS/$RUN/checkpoints/checkpoint-$N/adapter_config.json" ]; then
        echo "no adapter in $RUNS/$RUN/checkpoints/checkpoint-$N" >&2; exit 1
    fi
done

SERVER_LOG="$RUNS/eval_${RUN}_judge_server.log"
echo "$(date -u +%T) judge server: $JUDGE_MODEL with $LORA (mem $JUDGE_MEM), port $PORT;" \
     "policy: $([ "$BACKEND" = shared ] && echo "on this server" || echo "its own engine")"
env LORA="$LORA" MAX_LORA_RANK="${MAX_LORA_RANK:-16}" POLICY_LORA="$POLICY_LORA" \
    scripts/serve_judge.sh "$JUDGE_MODEL" "$PORT" "$JUDGE_MEM" "$JUDGE_SEQS" > "$SERVER_LOG" 2>&1 &
JPID=$!
trap 'kill $JPID 2>/dev/null || true' EXIT
until curl -sf "http://localhost:$PORT/v1/models" >/dev/null; do
    kill -0 $JPID 2>/dev/null || { echo "the judge server exited; see $SERVER_LOG" >&2; exit 1; }
    sleep 10
done

for N in $STEPS; do
    NAME="eval_${RUN}_step$N"
    DIR="$RUNS/$NAME"
    AD=""
    if [ "$N" != 0 ]; then AD="$RUNS/$RUN/checkpoints/checkpoint-$N"; fi
    if [ -s "$DIR/eval/summary.json" ]; then
        echo "$(date -u +%T) $NAME: played before, skipped"
    else
        if [ -e "$DIR" ]; then mv "$DIR" "$DIR.unfinished.$(date -u +%Y%m%dT%H%M%S)"; fi
        echo "$(date -u +%T) $NAME: ${AD:-the base model}"
        python -m src.evaluate --config "$CONFIG" --set "eval.adapter='$AD'" --set "paths.run_name=$NAME" \
            > "$RUNS/$NAME.log" 2>&1 || { echo "$(date -u +%T) $NAME failed; see $RUNS/$NAME.log" >&2; exit 1; }
    fi
    echo "$(date -u +%T) $NAME: finished"
done
echo "$(date -u +%T) all evals finished"
