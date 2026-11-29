#!/bin/bash
# reb_eval_gpu5.sh — the remaining CRONOS_Reb standalone evals, one after another on one GPU.
#
#   bash /mnt/lab-home/ChengDian/CRONOS_CodeRefactoring/V0.93/CRONOS/history/stack_cube_rebuttal/reb_eval_gpu5.sh        # GPU 5
#   bash /mnt/lab-home/ChengDian/CRONOS_CodeRefactoring/V0.93/CRONOS/history/stack_cube_rebuttal/reb_eval_gpu5.sh 3      # another GPU
#
# Run in the training conda env (CE_SpVLA), e.g. inside tmux. Order:
#   gy_T80_327K   (matched reset count, checkpoint exists)
#   gy_T80_1310K  (checkpoint exists)
#   gy_T320_1310K, rb_T80_1310K, rb_T320_1310K  (wait until training writes the final checkpoint)
# A job whose eval dir already holds a complete eval is skipped, so re-running is safe.
# Each eval: single-task, 4 domains x 4 pose sets x 64 envs = 1,024 trials (temperature 0).
# Log per eval: <eval dir>/<tag>.log. Afterwards: python history/stack_cube_rebuttal/reb_results.py

set -u
GPU=${1:-1}
CRONOS=/mnt/lab-home/ChengDian/CRONOS_CodeRefactoring/V0.93/CRONOS
R=/mnt/scratch/AutoRL_Dian/CRONOS_Reb
EVAL=$R/eval
FLAGS="--eval-mode single --eval-pose-sets 4 --eval-rounds 0-3 --eval-domains in_domain,out_of_domain,stacked,close"

# tag | checkpoint glob (newest match is used, so a run relaunched into a new dir is found)
JOBS=(
  # "gy_T80_327K|$R/T80/wandb/run-20261114_104556-ulvrxeqy/glob/episode_0064"
  # "gy_T80_1310K|$R/T80/wandb/run-*/glob/episode_0256"
  # "gy_T320_1310K|$R/T320/wandb/run-*/glob/episode_0064"
  # "rb_T80_1310K|$R/red_blue/T80/wandb/run-*/glob/episode_0256"
  "rb_T320_1310K|$R/red_blue/T320/wandb/run-*/glob/episode_0064"
)

[ -n "${CONDA_DEFAULT_ENV:-}" ] || echo "WARNING: no conda env active (training used CE_SpVLA)"
cd "$CRONOS" || exit 1
ts() { date '+%m-%d %H:%M'; }

complete_ckpt() {        # newest checkpoint matching the glob that has all its files
  local d
  for d in $(ls -d $1 2>/dev/null | sort -r); do
    [ -f "$d/adapter_model.safetensors" ] && [ -f "$d/training_state.pt" ] && [ -f "$d/scheduler_state.json" ] && { echo "$d"; return; }
  done
}

eval_done() {            # a complete eval already in this eval dir?
  local s
  for s in "$1"/wandb/offline-run-*/glob/eval_status.json; do
    [ -f "$s" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$s')).get('complete') else 1)" && return 0
  done
  return 1
}

for j in "${JOBS[@]}"; do
  tag=${j%%|*}; pat=${j#*|}; out=$EVAL/$tag
  if eval_done "$out"; then echo "[$(ts)] $tag: already complete, skip"; continue; fi
  ck=$(complete_ckpt "$pat")
  if [ -z "$ck" ]; then
    echo "[$(ts)] $tag: waiting for checkpoint $pat"
    until ck=$(complete_ckpt "$pat"); [ -n "$ck" ]; do sleep 600; done
    sleep 120            # let the run finish writing its last files
  fi
  mkdir -p "$out"
  echo "[$(ts)] $tag: start on GPU $GPU  ($ck)"
  RUN_OUT_DIR=$out bash scripts/eval.sh "$ck" - "$GPU" 4 $FLAGS > "$out/$tag.log" 2>&1
  rc=$?
  echo "[$(ts)] $tag: exited with $rc  (log: $out/$tag.log)"
done
echo "[$(ts)] queue finished. Results: cd $CRONOS && python history/stack_cube_rebuttal/reb_results.py"
