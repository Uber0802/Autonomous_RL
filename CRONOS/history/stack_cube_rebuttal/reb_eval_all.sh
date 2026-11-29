#!/bin/bash
# reb_eval_all.sh — all 24 CRONOS_Reb standalone evals (12 checkpoints x 2 eval seeds), spread over GPUs.
#
#   bash /mnt/lab-home/ChengDian/CRONOS_CodeRefactoring/V0.93/CRONOS/history/stack_cube_rebuttal/reb_eval_all.sh 0 2        # queues on GPU 0 and GPU 2
#   bash /mnt/lab-home/ChengDian/CRONOS_CodeRefactoring/V0.93/CRONOS/history/stack_cube_rebuttal/reb_eval_all.sh 0 2 5      # three queues
#
# Run in the training conda env (CE_SpVLA), inside tmux. Every queue walks the same job list and
# takes the next job nobody holds (a lock dir per job), so several GPUs never run the same eval.
# A job is skipped when its eval dir already holds a complete eval, or an eval_only.py is already
# writing into that dir (e.g. one started by another script). A job whose checkpoint does not
# exist yet is passed over and retried later, so a queue never idles while other work is ready.
#
# Checkpoints per colour pair: T80 @ 327K / 655K / 1147K / 1310K and T320 @ 655K / 1310K.
# Eval seed s: --eval-layout-seed s --eval-policy-seed s. The seed picks the start poses; the
# policy seed does nothing at temperature 0 (greedy). Seed 0 dirs: eval/<tag>, seed 1: eval/<tag>_s1.
# Each eval: single-task, 4 domains x 4 pose sets x 64 envs = 1,024 trials, 81,920 steps.
# An eval that ends incomplete is retried once; after two failures it is skipped
# (eval/.locks/<dir>.fail holds the count — delete it to retry). A lock left by a killed queue
# (its pid no longer alive) is taken over.
# Afterwards: cd /mnt/lab-home/ChengDian/CRONOS_CodeRefactoring/V0.93/CRONOS && python history/stack_cube_rebuttal/reb_results.py

set -u
CRONOS=/mnt/lab-home/ChengDian/CRONOS_CodeRefactoring/V0.93/CRONOS
R=/mnt/scratch/AutoRL_Dian/CRONOS_Reb
EVAL=${REB_EVAL_ROOT:-$R/eval}
FLAGS="--eval-mode single --eval-pose-sets 4 --eval-rounds 0-3 --eval-domains in_domain,out_of_domain,stacked,close"

# tag | checkpoint glob (newest complete match is used)
CKPTS=(
  "gy_T80_327K|$R/T80/wandb/run-20261114_104556-ulvrxeqy/glob/episode_0064"
  "gy_T80_655K|$R/T80/wandb/run-20261114_104556-ulvrxeqy/glob/episode_0128"
  "gy_T80_1147K|$R/T80/wandb/run-*/glob/episode_0224"
  "gy_T80_1310K|$R/T80/wandb/run-*/glob/episode_0256"
  "gy_T320_655K|$R/T320/wandb/run-20261115_110137-tfmf3k9s/glob/episode_0032"
  "gy_T320_1310K|$R/T320/wandb/run-*/glob/episode_0064"
  "rb_T80_327K|$R/red_blue/T80/wandb/run-20261114_145248-gqsan2or/glob/episode_0064"
  "rb_T80_655K|$R/red_blue/T80/wandb/run-20261114_145248-gqsan2or/glob/episode_0128"
  "rb_T80_1147K|$R/red_blue/T80/wandb/run-*/glob/episode_0224"
  "rb_T80_1310K|$R/red_blue/T80/wandb/run-*/glob/episode_0256"
  "rb_T320_655K|$R/red_blue/T320/wandb/run-20261114_145302-110mm1tv/glob/episode_0032"
  "rb_T320_1310K|$R/red_blue/T320/wandb/run-*/glob/episode_0064"
)
JOBS=()
for seed in 0 1; do for c in "${CKPTS[@]}"; do JOBS+=("$seed|$c"); done; done

[ $# -ge 1 ] || { echo "usage: bash $0 <gpu> [<gpu> ...]"; exit 1; }
[ -n "${CONDA_DEFAULT_ENV:-}" ] || echo "WARNING: no conda env active (training used CE_SpVLA)"
cd "$CRONOS" || exit 1
ts() { date '+%m-%d %H:%M'; }

complete_ckpt() {
  local d
  for d in $(ls -d $1 2>/dev/null | sort -r); do
    [ -f "$d/adapter_model.safetensors" ] && [ -f "$d/training_state.pt" ] && [ -f "$d/scheduler_state.json" ] && { echo "$d"; return; }
  done
}
eval_done() {
  local s
  for s in "$1"/wandb/offline-run-*/glob/eval_status.json; do
    [ -f "$s" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$s')).get('complete') else 1)" && return 0
  done
  return 1
}
eval_running() {         # an eval_only.py of this user writing into this dir right now
  pgrep -u "$(id -u)" -f "eval_only.py.*--wandb-dir $1( |\$)" >/dev/null
}

queue() {                # $1 = gpu
  local gpu=$1 progress pending j seed rest tag pat out ck lock fails owner rc
  while :; do
    progress=0; pending=0
    for j in "${JOBS[@]}"; do
      seed=${j%%|*}; rest=${j#*|}; tag=${rest%%|*}; pat=${rest#*|}
      [ "$seed" = 0 ] && out=$EVAL/$tag || out=$EVAL/${tag}_s$seed
      eval_done "$out" && continue
      lock=$EVAL/.locks/$(basename "$out")
      fails=$(cat "$lock.fail" 2>/dev/null || echo 0)
      [ "$fails" -ge 2 ] && continue                  # failed twice: leave it for a human (not pending)
      pending=1
      eval_running "$out" && continue
      ck=$(complete_ckpt "$pat"); [ -z "$ck" ] && continue
      mkdir -p "$EVAL/.locks"
      if ! mkdir "$lock" 2>/dev/null; then            # held: by a live queue, or stale?
        owner=$(cat "$lock/pid" 2>/dev/null)
        if [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null; then continue; fi
        echo "[$(ts)] GPU $gpu: taking over stale lock of $(basename "$out") (pid ${owner:-?} gone)"
      fi
      echo $BASHPID > "$lock/pid"
      # re-check under the lock: another queue may have finished or failed it meanwhile
      fails=$(cat "$lock.fail" 2>/dev/null || echo 0)
      if eval_done "$out" || [ "$fails" -ge 2 ]; then rm -rf "$lock"; progress=1; break; fi
      mkdir -p "$out"
      echo "[$(ts)] GPU $gpu: start $(basename "$out")  ($ck, seed $seed)"
      RUN_OUT_DIR=$out bash scripts/eval.sh "$ck" - "$gpu" 4 $FLAGS \
          --eval-layout-seed "$seed" --eval-policy-seed "$seed" > "$out/$(basename "$out").log" 2>&1
      rc=$?
      echo "[$(ts)] GPU $gpu: $(basename "$out") exited with $rc  (log: $out/$(basename "$out").log)"
      eval_done "$out" || echo $((fails + 1)) > "$lock.fail"
      rm -rf "$lock"
      progress=1
      break                                           # rescan from the top
    done
    [ $pending = 0 ] && { echo "[$(ts)] GPU $gpu: nothing left"; return; }
    [ $progress = 0 ] && sleep ${REB_POLL:-600}                    # only waiting jobs (checkpoint / held by others)
  done
}

for g in "$@"; do queue "$g" & sleep 5; done
wait
echo "[$(ts)] all queues finished. Results: cd $CRONOS && python history/stack_cube_rebuttal/reb_results.py"
