#!/bin/bash
# train.sh - CRONOS training launcher.
#
# Usage: bash scripts/train.sh <mode> [seed] [cuda] [reset] [config] [vla] [eer] [algo] [perturb]
#
#   mode:   t80a|t80b|t80c | t320a|t320b|t320c | t1280a|t1280b|t1280c | t2560a|t2560b|t2560c
#           T<n> = scene reset interval in steps; a/b/c = three chained runs
#   seed:   random seed (default: 0)
#   cuda:   GPU device (default: 3)
#   reset:  normal|LSR|HSR|HSR+LSR|noep|noep+LSR (default: normal)
#   config: YAML experiment config (default: configs/one_group_seq_random_2x2.yaml)
#   vla:    openvla|spatialvla (default: openvla)
#   eer:    on|off — End-Effector Reset (default: on)
#   algo:   ppo|grpo|grpo-scene|grpo-task (default: ppo)
#             ppo         actor-critic + GAE
#             grpo        critic-free, one group per segment (all envs)
#             grpo-scene  critic-free, one group per (segment, YAML group)
#             grpo-task   critic-free, one group per (segment, fan-out sub-block)
#           GRPO_STD_SCOPE=group|global|none overrides the std term (see the
#           algorithm block below).
#   perturb: off|recep|mixed (default: off) — needs a reset mode with LSR
#             off    the LSR reset goal is always "put X on table"
#             recep  the reset goal is another receptacle, != the forward task's
#             mixed  per-env draw between the two; ratio via PERTURB_RECEP_PROB
#
# Reset modes (see README "Reset-mode legend"):
#   normal    — periodic reset: the scene is reset every episode (every T steps)
#   LSR       — Learned Scene Reset: an auxiliary reset task ("put X on table")
#               alternates with the forward tasks
#   HSR       — Heuristic Scene Reset: at every task switch, respawn objects
#               that fell off the table or left the workspace
#   HSR+LSR   — both (`LSR+HSR` is also accepted)
#   noep      — HSR without the periodic reset (HSR-only). No LSR.
#   noep+LSR  — HSR + LSR without the periodic reset
#
# EER (End-Effector Reset) is independent of the reset mode: `on` returns the
# gripper to its initial pose at every segment boundary; `off` (--no-reset-robot)
# lets the arm carry its pose across segments and adds `-noEER` to the run tag.
#
# VLA policies:
#   openvla    — OpenVLA-7B + bridge_orig unnorm key
#   spatialvla — SpatialVLA-4B-224-SFT-Bridge + bridge_orig/1.0.0
#
# Next segment: set CKPT to the previous segment's checkpoint dir:
#   CKPT=.../glob/episode_0128 bash scripts/train.sh t80b 0 3
#   CKPT=.../glob/episode_0032 bash scripts/train.sh t320b 0 3 LSR
#
# Optional environment variables (defaults leave every mode unchanged):
#   ENV_ID=StackCubeBridge-v1  env (default PickPlaceNxM-v1); with StackCubeBridge-v1
#                              the YAML `obj` / `recep` are cube colours and only
#                              reset `normal` is supported (configs/stack_cube_1x1.yaml)
#   EVAL_INTERVAL=N            training-time eval every N episodes (mode default: 4,
#                              or 1 for T1280 / T2560)
#   MAX_EPISODES=N             episodes to run, instead of the mode's count
#   RESUME=<glob>/episode_XXXX continue an INTERRUPTED run of the same mode from that
#                              checkpoint (counters and task-schedule cursor included);
#                              set MAX_EPISODES to the episodes that remain
#   RESUME_SCENE=1             with RESUME, reset `noep` only: also put every
#                              object back where the interrupted run left it (from its
#                              segment_pose.csv; RESUME_SCENE_POSE=<csv> overrides)
#   LEGACY_RNG=1               draw scenes and tasks from the global generators
#   tools/resume_watchdog.py relaunches stopped runs with RESUME / MAX_EPISODES.
#
# Output directory: ./$RUN_TAG by default, or RUN_OUT_DIR=<dir>. The run writes
# to $RUN_OUT_DIR/wandb/run-<ts>-<id>/{files,glob}.
#
# Run this script from the CRONOS directory.
#
# Budgets are per run. max_reset = episodes × num_envs without HSR; with HSR it
# is episodes × segments_per_episode × num_envs (every env flagged at every
# boundary). "Resets (HSR)" below is that bound for a 64-env config.
#
# ┌──────────┬──────────┬───────────────┬─────────────────┬─────────────┬──────────────┐
# │ Segment  │ Episodes │ Steps (this)  │ Steps (cumul.)  │ Resets (ex) │ Resets (HSR) │
# ├──────────┼──────────┼───────────────┼─────────────────┼─────────────┼──────────────┤
# │ T80  a   │  128     │   655,360     │     655,360     │   8,192     │  40,960      │
# │ T80  b   │  128     │   655,360     │   1,310,720     │   8,192     │  40,960      │
# │ T80  c   │  320     │ 1,638,400     │   2,949,120     │  20,480     │ 102,400      │
# ├──────────┼──────────┼───────────────┼─────────────────┼─────────────┼──────────────┤
# │ T320 a   │   32     │   655,360     │     655,360     │   2,048     │  10,240      │
# │ T320 b   │   32     │   655,360     │   1,310,720     │   2,048     │  10,240      │
# │ T320 c   │   80     │ 1,638,400     │   2,949,120     │   5,120     │  25,600      │
# ├──────────┼──────────┼───────────────┼─────────────────┼─────────────┼──────────────┤
# │ T1280 a  │    8     │   655,360     │     655,360     │     512     │   2,560      │
# │ T1280 b  │    8     │   655,360     │   1,310,720     │     512     │   2,560      │
# │ T1280 c  │   20     │ 1,638,400     │   2,949,120     │   1,280     │   6,400      │
# ├──────────┼──────────┼───────────────┼─────────────────┼─────────────┼──────────────┤
# │ T2560 a  │    4     │   655,360     │     655,360     │     256     │   1,280      │
# │ T2560 b  │    4     │   655,360     │   1,310,720     │     256     │   1,280      │
# │ T2560 c  │   10     │ 1,638,400     │   2,949,120     │     640     │   3,200      │
# └──────────┴──────────┴───────────────┴─────────────────┴─────────────┴──────────────┘

set -e

# Every path below is relative to the CRONOS directory.
if [ ! -f "main.py" ] || [ ! -d "configs" ]; then
  echo "ERROR: run this from the CRONOS directory (main.py and configs/ must be in \$PWD)."
  echo "       currently in: $(pwd)"
  echo "       try: cd \"$(cd "$(dirname "$0")/.." && pwd)\" && bash scripts/train.sh $*"
  exit 1
fi

MODE=${1:-t80a}
SEED=${2:-0}
CUDA=${3:-3}
RESET=${4:-normal}
CONFIG=${5:-configs/one_group_seq_random_2x2.yaml}
VLA=${6:-openvla}
EER=${7:-on}
ALGO=${8:-ppo}
PERTURB=${9:-off}

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PYTHONPATH:$(pwd)"

# --- VLA → policy + checkpoint + unnorm key ---
case $VLA in
  openvla)
    VLA_TAG="openvla"
    VLA_ARGS="--policy openvla --vla-path openvla/openvla-7b --vla-unnorm-key bridge_orig"
    ;;
  spatialvla)
    # The SFT-bridge checkpoint needs the `bridge_orig/1.0.0` unnorm key.
    VLA_TAG="spatialvla"
    VLA_ARGS="--policy spatialvla --vla-path IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge --vla-unnorm-key bridge_orig/1.0.0 --vla-temperature-eval 0.0"
    ;;
  *) echo "Unknown vla: $VLA"; echo "Valid: openvla|spatialvla"; exit 1 ;;
esac

# ENV_ID: PickPlaceNxM-v1 (default) or StackCubeBridge-v1 (the YAML obj / recep
# are then cube colours, envs/stack_cube.py).
ENV_ID="${ENV_ID:-PickPlaceNxM-v1}"
ENV_ARGS="--env-id $ENV_ID $VLA_ARGS"

# --- Horizon tag ---
case $MODE in
  t80a|t80b|t80c)       HORIZON_TAG="T80"   ;;
  t320a|t320b|t320c)     HORIZON_TAG="T320"  ;;
  t1280a|t1280b|t1280c)  HORIZON_TAG="T1280" ;;
  t2560a|t2560b|t2560c)  HORIZON_TAG="T2560" ;;
  *) echo "Unknown mode: $MODE"; echo "Usage: bash scripts/train.sh [t80a|...|t2560c] [seed] [cuda] [reset]"; exit 1 ;;
esac

# --- Reset mode → CLI flags ---
# Each branch sets the flags, the tag and `_hsr_on` / `_lsr_on`; the reset
# budget and the perturbation check below read those two.
_LSR_ARGS="--enable-backward --backward-interval 1"
_HSR_ARGS="--reset-unsuitable"
_NOEP_ARGS="--reset-mode none"
_hsr_on=0
_lsr_on=0
case $RESET in
  normal)
    RESET_TAG="normal"
    RESET_ARGS=""
    ;;
  LSR)
    RESET_TAG="LSR"
    # The policy alternates the forward task with a reset task at each task
    # switch (backward_interval=1). The gripper reset is a separate switch (EER).
    RESET_ARGS="$_LSR_ARGS"
    _lsr_on=1
    ;;
  HSR)
    RESET_TAG="HSR"
    # Respawn unsuitable objects at every task boundary.
    RESET_ARGS="$_HSR_ARGS"
    _hsr_on=1
    ;;
  HSR+LSR|LSR+HSR)
    RESET_TAG="HSRLSR"
    RESET_ARGS="$_HSR_ARGS $_LSR_ARGS"
    _hsr_on=1
    _lsr_on=1
    ;;
  noep)
    RESET_TAG="HSRnoep"
    # HSR without the periodic reset, and no LSR. HSR only respawns what its
    # detector flags, so nothing returns a successfully placed object to its
    # initial state (main.py warns at startup).
    RESET_ARGS="$_HSR_ARGS $_NOEP_ARGS"
    _hsr_on=1
    ;;
  noep+LSR)
    RESET_TAG="HSRLSRnoep"
    # HSR + LSR without the periodic reset.
    RESET_ARGS="$_HSR_ARGS $_LSR_ARGS $_NOEP_ARGS"
    _hsr_on=1
    _lsr_on=1
    ;;
  *) echo "Unknown reset mode: $RESET"
     echo "Valid: normal|LSR|HSR|HSR+LSR|noep|noep+LSR  (LSR+HSR = HSR+LSR)"
     echo "Note: noep means HSR without episodic reset and does NOT include"
     echo "      LSR; use noep+LSR for that (see README 'Reset-mode legend')."
     exit 1 ;;
esac

# --- EER (End-Effector Reset) → --reset-robot toggle ---
# `on` needs no flag: --reset-robot is main.py's default.
case $EER in
  on)
    EER_TAG=""
    EER_ARGS=""
    ;;
  off)
    EER_TAG="-noEER"
    EER_ARGS="--no-reset-robot"
    ;;
  *) echo "Unknown eer: $EER"; echo "Valid: on|off"; exit 1 ;;
esac

# --- Algorithm (PPO / GRPO) ---
# `ppo` emits no flag and no tag.
#
# The GRPO modes differ in what counts as one group, always within one
# segment. Sizes for four_group_sequential_2x2 (64 envs = 4 YAML groups x 16
# envs, 4 unique tasks per group):
#   grpo        [64] every env of the segment
#   grpo-scene  [16] (segment, YAML group): same objects, receptacles and
#                    background; tasks may differ within the group
#   grpo-task   [4]  (segment, fan-out sub-block): envs that ran the same
#                    (object, receptacle) in the same segment
# Task-scope width is group_num_envs / n_unique_tasks: 4 here, 8 for
# two_group_sequential_2x2, 16 for the one_group configs. main.py prints the
# sizes at startup and warns below 8.
#
# --grpo-std-scope default per mode:
#   grpo        -> group   one batch-wide group, so its std is a global scale
#   grpo-scene  -> global  with small groups a per-group std acts as a noisy
#   grpo-task   -> global  per-group weight; `global` centres per group and
#                          scales by the whole update's std
# GRPO_STD_SCOPE=group|global|none overrides it (and is added to the run tag
# when it differs from the mode's default).
case $ALGO in
  ppo)
    ALGO_TAG=""
    ALGO_ARGS=""
    _std_default=""
    ;;
  grpo)
    ALGO_TAG="-grpo"
    ALGO_ARGS="--alg-name grpo --grpo-group-scope batch"
    _std_default="group"
    ;;
  grpo-scene)
    ALGO_TAG="-grpoScene"
    ALGO_ARGS="--alg-name grpo --grpo-group-scope scene"
    _std_default="global"
    ;;
  grpo-task)
    ALGO_TAG="-grpoTask"
    ALGO_ARGS="--alg-name grpo --grpo-group-scope task"
    _std_default="global"
    ;;
  *) echo "Unknown algo: $ALGO"; echo "Valid: ppo|grpo|grpo-scene|grpo-task"; exit 1 ;;
esac

# --- Perturbation, via the LSR reset goal ---
#   off    always "put X on table"; emits no flag and no tag
#   recep  always another receptacle, chosen != the forward task's
#   mixed  per-env, per-reset-segment draw between the two
# Needs LSR (--enable-backward): reset = LSR | HSR+LSR | noep+LSR. Envs with one
# receptacle fall back to the table goal. PERTURB_RECEP_PROB sets the mixed
# ratio (default 0.5).
case $PERTURB in
  off)
    PTB_TAG=""
    PTB_ARGS=""
    ;;
  recep)
    PTB_TAG="-PTBrecep"
    PTB_ARGS="--backward-goal recep"
    ;;
  mixed)
    _p="${PERTURB_RECEP_PROB:-0.5}"
    PTB_TAG="-PTBmixed${_p}"
    PTB_ARGS="--backward-goal mixed --backward-recep-prob $_p"
    ;;
  *) echo "Unknown perturb: $PERTURB"; echo "Valid: off|recep|mixed"; exit 1 ;;
esac

# main.py rejects --backward-goal without --enable-backward, but only after
# the model has loaded; check it here first.
if [ "$PERTURB" != "off" ] && [ "$_lsr_on" -eq 0 ]; then
  echo "perturb=$PERTURB needs LSR (the reset segment it perturbs), and"
  echo "reset='$RESET' does not include it."
  echo "Use reset = LSR | HSR+LSR | noep+LSR."
  echo "Note: plain 'noep' has no LSR segment to perturb — you want noep+LSR."
  exit 1
fi

if [ -n "$_std_default" ]; then
  _std="${GRPO_STD_SCOPE:-$_std_default}"
  case $_std in
    group|global|none) ;;
    *) echo "Unknown GRPO_STD_SCOPE: $_std"; echo "Valid: group|global|none"; exit 1 ;;
  esac
  ALGO_ARGS="$ALGO_ARGS --grpo-std-scope $_std"
  [ "$_std" != "$_std_default" ] && ALGO_TAG="${ALGO_TAG}-std${_std}"
fi

# Config name from the file name (configs/one_group_sequential_3x3.yaml -> one_group_sequential_3x3)
CONFIG_NAME=$(basename "$CONFIG" .yaml)
# RNG: scenes and tasks draw from separate keyed streams. LEGACY_RNG=1 draws
# them from the global generators instead (tagged in the run name).
RNG_ARGS=""
RNG_TAG=""
if [ "${LEGACY_RNG:-0}" = "1" ]; then
  RNG_ARGS="--legacy-rng"
  RNG_TAG="-legacyRNG"
fi

RUN_TAG="CRONOS-${VLA_TAG}-${CONFIG_NAME}-${HORIZON_TAG}-${RESET_TAG}${EER_TAG}${ALGO_TAG}${PTB_TAG}${RNG_TAG}-seed${SEED}"
CKPT="${CKPT:-}"
# RESUME=<glob>/episode_XXXX continues an interrupted run from that checkpoint
# (`--resume-from`: weights, optimizers, episode / step / reset counters and
# the task-schedule cursor). Use it with the SAME mode the run started with and
# MAX_EPISODES = remaining episodes, e.g. a t320a run that died after
# episode_0008: RESUME=.../episode_0008 MAX_EPISODES=24 ... t320a.
# (CKPT is different: it starts the NEXT segment, b/c, from a checkpoint.)
RESUME="${RESUME:-}"
RESUME_ARGS=""
if [ -n "$RESUME" ]; then
  [ -d "$RESUME" ] || { echo "RESUME not found: $RESUME"; exit 1; }
  RESUME_ARGS="--resume-from \"$RESUME\""
  # A resumed b / c run loads RESUME itself, so it needs no separate CKPT.
  [ -n "$CKPT" ] || CKPT="$RESUME"
fi
# RESUME_SCENE=1 (reset=noep only): also put every object back where the
# checkpoint's run left it (from <RESUME>/../segment_pose.csv) instead of the
# fresh env.reset() a new process would do; that reset is then not counted.
# RESUME_SCENE_POSE=<csv> overrides the pose file.
if [ "${RESUME_SCENE:-0}" = "1" ]; then
  [ -n "$RESUME" ] || { echo "RESUME_SCENE=1 needs RESUME=<glob>/episode_XXXX"; exit 1; }
  RESUME_ARGS="$RESUME_ARGS --resume-scene"
  if [ -n "${RESUME_SCENE_POSE:-}" ]; then
    RESUME_ARGS="$RESUME_ARGS --resume-scene-pose \"$RESUME_SCENE_POSE\""
  fi
fi

# --- Run output directory ---
# RUN_OUT_DIR=... overrides it (WANDB_DIR is also read).
RUN_OUT_DIR="${RUN_OUT_DIR:-${WANDB_DIR:-${RUN_TAG}}}"

# Absolute, and created before python starts: wandb redirects a run to the
# temp dir when its root does not exist or is not writable (see run_paths.py).
case "$RUN_OUT_DIR" in
  /*) ;;
  *)  RUN_OUT_DIR="$(pwd)/$RUN_OUT_DIR" ;;
esac
mkdir -p "$RUN_OUT_DIR"
echo "[train.sh] run output dir: $RUN_OUT_DIR"

# --- max_reset for this run ---
# Without HSR: one reset per env per episode. With HSR: the upper bound where
# every env is flagged at every segment boundary.
# num_envs = sum of the config's per-group num_envs.
_num_envs=$(python3 -c "
import yaml, sys
cfg = yaml.safe_load(open('$CONFIG'))
groups = cfg.get('groups', [])
total = sum(g.get('num_envs', 0) for g in groups)
if total == 0: total = cfg.get('num_envs', 64)
print(total)
")

case $MODE in
  t80a|t80b) _max_ep=128 ;;
  t80c)      _max_ep=320 ;;
  t320a|t320b) _max_ep=32 ;;
  t320c)     _max_ep=80 ;;
  t1280a|t1280b) _max_ep=8 ;;
  t1280c)    _max_ep=20 ;;
  t2560a|t2560b) _max_ep=4 ;;
  t2560c)    _max_ep=10 ;;
esac
# MAX_EPISODES overrides the mode's episode count (default unchanged). The
# reset budget below follows it; main.py adds that budget to the resets already
# recorded in a resumed checkpoint.
_max_ep="${MAX_EPISODES:-$_max_ep}"

# Segments per episode = episode_len / segment_len (segment_len = 80 throughout).
case $HORIZON_TAG in
  T80)   _segs_per_ep=1   ;;
  T320)  _segs_per_ep=4   ;;
  T1280) _segs_per_ep=16  ;;
  T2560) _segs_per_ep=32  ;;
esac

_exact_resets=$(( _max_ep * _num_envs ))
# Worst-case HSR budget: every env flagged at every segment boundary.
_worst_hsr_resets=$(( _max_ep * _segs_per_ep * _num_envs ))

if [ "$_hsr_on" -eq 1 ]; then
  MAX_RESET=$_worst_hsr_resets
else
  MAX_RESET=$_exact_resets
fi

_require_ckpt() {
  if [ -z "$CKPT" ] || [ ! -d "$CKPT" ]; then
    echo "CKPT not found: '${CKPT:-<not set>}'"
    echo "Set CKPT=.../glob/episode_XXXX before running ${MODE}."
    exit 1
  fi
}

COMMON="python main.py --name \"$RUN_TAG\" --seed $SEED $ENV_ARGS --config-path \"$CONFIG\" --num-eval-episode 4 $RESET_ARGS $EER_ARGS $ALGO_ARGS $PTB_ARGS $RNG_ARGS $RESUME_ARGS --record-video --wandb-dir \"$RUN_OUT_DIR\""

case $MODE in
  # ── T80 ───────────────────────────────────────────────────────────────
  t80a)
    eval $COMMON \
        --segment-len 80 --episode-len 80 --task-len 80 --ppo-update-len 80 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-4} --vla-checkpoint-interval 32
    ;;
  t80b)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 80 --task-len 80 --ppo-update-len 80 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-4} --vla-checkpoint-interval 32 \
        --vla-load-path "$CKPT"
    ;;
  t80c)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 80 --task-len 80 --ppo-update-len 80 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-4} --vla-checkpoint-interval 32 \
        --vla-load-path "$CKPT"
    ;;

  # ── T320 ──────────────────────────────────────────────────────────────
  t320a)
    eval $COMMON \
        --segment-len 80 --episode-len 320 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-4} --vla-checkpoint-interval 8
    ;;
  t320b)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 320 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-4} --vla-checkpoint-interval 8 \
        --vla-load-path "$CKPT"
    ;;
  t320c)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 320 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-4} --vla-checkpoint-interval 8 \
        --vla-load-path "$CKPT"
    ;;

  # ── T1280 ─────────────────────────────────────────────────────────────
  t1280a)
    eval $COMMON \
        --segment-len 80 --episode-len 1280 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-1} --vla-checkpoint-interval 2
    ;;
  t1280b)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 1280 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-1} --vla-checkpoint-interval 2 \
        --vla-load-path "$CKPT"
    ;;
  t1280c)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 1280 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-1} --vla-checkpoint-interval 2 \
        --vla-load-path "$CKPT"
    ;;

  # ── T2560 ─────────────────────────────────────────────────────────────
  t2560a)
    eval $COMMON \
        --segment-len 80 --episode-len 2560 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-1} --vla-checkpoint-interval 1
    ;;
  t2560b)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 2560 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-1} --vla-checkpoint-interval 1 \
        --vla-load-path "$CKPT"
    ;;
  t2560c)
    _require_ckpt
    eval $COMMON \
        --segment-len 80 --episode-len 2560 --task-len 80 --ppo-update-len 160 \
        --max-episodes $_max_ep --max-reset $MAX_RESET \
        --eval-interval ${EVAL_INTERVAL:-1} --vla-checkpoint-interval 1 \
        --vla-load-path "$CKPT"
    ;;
esac
