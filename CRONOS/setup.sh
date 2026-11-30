#!/bin/bash
# setup.sh - install Python dependencies for CRONOS + one or both VLA policies.
#
# Usage:
#   bash setup.sh [policy] [gpu]
#
#   [policy]: openvla | spatialvla | all | openvla_v01    (default: all)
#   [gpu]:    default | blackwell                          (default: default)
#
# Policy — which VLA(s) to install and which LM stack to pin:
#   * all          — tf447 stack, OpenVLA and SpatialVLA
#   * openvla      — tf447 stack, OpenVLA only
#   * spatialvla   — tf447 stack, SpatialVLA only
#   * openvla_v01  — tf440 stack, OpenVLA only (cannot run --policy spatialvla)
#
# GPU — the torch wheel channel and version:
#   * default      — cu121 wheels (Ampere / Ada / Hopper):
#                    torch 2.5.1 on tf447, torch 2.2.0 on tf440
#   * blackwell    — cu128 wheels, torch 2.7.0 on both stacks (the cu128 channel
#                    starts at torch 2.7)
#
# Conda envs, one per (LM stack, torch channel):
#
#       cronos_<lm-stack>_<torch-channel>
#         lm-stack       tf447 = transformers 4.47 / peft 0.14  (both VLAs)
#                        tf440 = transformers 4.40.1 / peft 0.11.1 (OpenVLA only)
#         torch-channel  cu121 = Ampere/Ada/Hopper   cu128 = Blackwell
#
#   cronos_tf447_cu121 — both VLAs, Ampere/Ada/Hopper:
#       conda create -n cronos_tf447_cu121 python=3.10 -y
#       conda activate cronos_tf447_cu121
#       cd CRONOS && bash setup.sh all
#
#   cronos_tf447_cu128 — both VLAs, Blackwell:
#       conda create -n cronos_tf447_cu128 python=3.10 -y
#       conda activate cronos_tf447_cu128
#       cd CRONOS && bash setup.sh all blackwell
#
#   SpatialVLA only — the same two envs without the OpenVLA package:
#       cd CRONOS && bash setup.sh spatialvla              # cronos_tf447_cu121
#       cd CRONOS && bash setup.sh spatialvla blackwell    # cronos_tf447_cu128
#
#   cronos_tf440_cu121 — OpenVLA only, Ampere/Ada/Hopper:
#       conda create -n cronos_tf440_cu121 python=3.10 -y
#       conda activate cronos_tf440_cu121
#       cd CRONOS && bash setup.sh openvla_v01
#
#   cronos_tf440_cu128 — OpenVLA only, Blackwell:
#       conda create -n cronos_tf440_cu128 python=3.10 -y
#       conda activate cronos_tf440_cu128
#       cd CRONOS && bash setup.sh openvla_v01 blackwell
#
# The tf440 stack exists because the transformers version SpatialVLA needs
# raises OpenVLA-7B's PPO peak memory from ~40 GB to ~55 GB, more than a 48 GB
# card holds. `tools/bench_rollout.py` measures throughput and peak memory per
# stack.
#
# The script changes to its own directory, so the editable installs of
# `../ManiSkill`, `../SimplerEnv`, `../openvla` and `../SpatialVLA` resolve to
# the tree that contains this setup.sh.
#
# Pins:
#
#   tf447 — SpatialVLA needs transformers >= 4.43.
#     * transformers==4.47.0      — SpatialVLA's model files use 4.47 APIs; < 4.50.
#     * peft==0.14.0              — required by SpatialVLA's adapter layer types.
#     * tokenizers==0.21.0        — matches transformers 4.47.
#     * torch                     — 2.5.1 (cu121, SpatialVLA's pin) / 2.7.0 (cu128).
#
#   tf440 (openvla_v01) — OpenVLA's own pins; SpatialVLA is not installed.
#     * transformers==4.40.1, peft==0.11.1, tokenizers==0.19.1
#     * torch                     — 2.2.0 (cu121) / 2.7.0 (cu128).
#
#   Both stacks:
#     * tensorflow==2.15.0 + tensorflow-datasets==4.9.3 (OpenVLA's action stats).
#     * tensorflow-metadata<1.21  — 1.21+ needs protobuf >= 5.26, which
#                                    tensorflow 2.15 does not allow.
#
# OpenVLA's setup.py declares the tf440 pins; on tf447 pip prints a dependency
# conflict warning, which is expected (the sanity check at the end of this
# script verifies the install).

set -e

# Work from this script's directory, so the `../*` editable installs are unambiguous.
cd "$(dirname "$(readlink -f "$0")")"
echo "[setup.sh] Working from: $(pwd)"

POLICY=${1:-all}
GPU=${2:-default}

case $POLICY in
  openvla|spatialvla|all|openvla_v01) ;;
  *) echo "Unknown policy: $POLICY"
     echo "Valid: openvla | spatialvla | all | openvla_v01"
     exit 1
     ;;
esac
case $GPU in
  default|blackwell) ;;
  *) echo "Unknown gpu: $GPU"
     echo "Valid: default | blackwell"
     exit 1
     ;;
esac

# LM pins by POLICY, torch pin by GPU class (default = cu121, blackwell = cu128).

# ----- LM stack (transformers / peft / tokenizers / accelerate) ----------
case $POLICY in
  openvla_v01)
    LM_STACK="tf440"
    LM_PINS=("transformers==4.40.1" "accelerate==0.32.1" "peft==0.11.1" "tokenizers==0.19.1")
    INSTALL_OPENVLA=1
    INSTALL_SPATIALVLA=0
    ;;
  openvla)
    LM_STACK="tf447"
    LM_PINS=("transformers==4.47.0" "accelerate==1.0.1" "peft==0.14.0" "tokenizers==0.21.0")
    INSTALL_OPENVLA=1
    INSTALL_SPATIALVLA=0
    ;;
  spatialvla)
    LM_STACK="tf447"
    LM_PINS=("transformers==4.47.0" "accelerate==1.0.1" "peft==0.14.0" "tokenizers==0.21.0")
    INSTALL_OPENVLA=0
    INSTALL_SPATIALVLA=1
    ;;
  all)
    LM_STACK="tf447"
    LM_PINS=("transformers==4.47.0" "accelerate==1.0.1" "peft==0.14.0" "tokenizers==0.21.0")
    INSTALL_OPENVLA=1
    INSTALL_SPATIALVLA=1
    ;;
esac

# ----- torch wheel (depends on both POLICY and GPU) ----------------------
# cu121: torch 2.2.0 (tf440) / 2.5.1 (tf447). cu128: torch 2.7.0 for both.
if [ "$GPU" = "blackwell" ]; then
    TORCH_PKGS="torch==2.7.0 torchvision"
    TORCH_INDEX="https://download.pytorch.org/whl/cu128"
    GPU_NOTE="Blackwell (sm_120, cu128)"
elif [ "$LM_STACK" = "tf440" ]; then
    TORCH_PKGS="torch==2.2.0 torchvision==0.17.0"
    TORCH_INDEX="https://download.pytorch.org/whl/cu121"
    GPU_NOTE="Ampere/Ada/Hopper (sm_80..sm_90, cu121)"
else  # tf447 + default
    TORCH_PKGS="torch==2.5.1 torchvision==0.20.1"
    TORCH_INDEX="https://download.pytorch.org/whl/cu121"
    GPU_NOTE="Ampere/Ada/Hopper (sm_80..sm_90, cu121)"
fi

STACK_LABEL="LM=$LM_STACK / GPU=$GPU_NOTE / policy=$POLICY"
echo "[setup.sh] Stack: $STACK_LABEL"

# Stop if no conda env is active (pip would install into the base interpreter).
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" = "base" ]; then
    # Suggested env name: cronos_<lm-stack>_<torch-channel>.
    LM_TAG="$LM_STACK"
    if [ "$GPU" = "blackwell" ]; then CU_TAG="cu128"; else CU_TAG="cu121"; fi
    SUGGESTED_ENV="cronos_${LM_TAG}_${CU_TAG}"
    echo "[setup.sh] WARNING: no non-base conda env is active."
    echo "                  Activate the target env first, e.g."
    echo "                    conda create -n $SUGGESTED_ENV python=3.10 -y"
    echo "                    conda activate $SUGGESTED_ENV"
    echo "                  Continuing in 5 s — Ctrl-C to abort."
    sleep 5
fi

echo "[setup.sh] Installing CRONOS core dependencies (policy=$POLICY, gpu=$GPU) …"

# 1. Core dependencies (torch + LM pins chosen above).
pip install "setuptools<70.0.0"
pip install $TORCH_PKGS --index-url $TORCH_INDEX
pip install "numpy<2.0.0" \
    "${LM_PINS[@]}" \
    einops==0.8.0 scipy==1.14.1 \
    "timm>=0.9.10,<1.0.0" draccus rich \
    gymnasium==0.29.1 tyro wandb tqdm transforms3d sapien==3.0.0.b1 \
    dacite h5py tabulate trimesh imageio "imageio[ffmpeg]" \
    "mplib==0.1.1" "fast_kinematics==0.2.2" IPython \
    "pytorch_kinematics==0.7.5" pynvml
pip install tensorflow==2.15.0 tensorflow-datasets==4.9.3 tensorflow-graphics \
    "tensorflow-metadata<1.21" "protobuf>=3.20,<5"

# 2. Plotting dependencies (tools/plot_run_trends.py, plotting/).
pip install -r scripts/requirements_plot.txt

# 3. Packages used by every policy (simulator, env, policy adapters).
pip install --no-deps -e ../ManiSkill
pip install --no-deps -e ../SimplerEnv

# 4. Policy-specific backbones.
if [ "$INSTALL_OPENVLA" = "1" ]; then
    echo "[setup.sh] Installing OpenVLA backbone …"
    pip install --no-deps "dlimp @ git+https://github.com/moojink/dlimp_openvla"
    pip install --no-deps -e ../openvla
fi

if [ "$INSTALL_SPATIALVLA" = "1" ]; then
    echo "[setup.sh] Installing SpatialVLA backbone …"
    # SpatialVLA is installed editable from the sibling dir. `--no-deps`:
    # section 1 covers its runtime deps, and its own torch pin would override
    # the torch chosen above.
    pip install --no-deps -e ../SpatialVLA
fi

# 5. Post-install sanity check.
echo "[setup.sh] Verifying core imports …"
INSTALL_OPENVLA=$INSTALL_OPENVLA INSTALL_SPATIALVLA=$INSTALL_SPATIALVLA python - <<'PY'
import importlib
import os
import sys

print(f"  python      {sys.version.split()[0]}")

import torch
print(f"  torch       {torch.__version__}  CUDA={torch.version.cuda}")
assert torch.cuda.is_available(), "CUDA not visible from python — bad driver / wrong CUDA env"

import tensorflow as _tf
print(f"  tensorflow  {_tf.__version__}")
import tensorflow_datasets as _tfds
print(f"  tfds        {_tfds.__version__}  (protobuf import path OK)")

import simpler_env
print(f"  simpler_env {simpler_env.__path__[0]}")


def check_adapter(label, module, name):
    policy = getattr(importlib.import_module(module), name)
    assert hasattr(policy, "act_token_len"), \
        f"{name} has no act_token_len — simpler_env is not the copy shipped in this repository"
    print(f"  {label:<11} act_token_len={policy.act_token_len}")


# An adapter imports its backbone, so only the installed ones are checked.
if os.environ["INSTALL_OPENVLA"] == "1":
    check_adapter("OpenVLA", "simpler_env.policies.openvla.openvla_train", "OpenVLAPolicy")
if os.environ["INSTALL_SPATIALVLA"] == "1":
    check_adapter("SpatialVLA", "simpler_env.policies.spatialvla.spatialvla_train", "SpatialVLAPolicy")

print("[setup.sh] All core imports OK.")
PY

echo "[setup.sh] Done (policy=$POLICY, gpu=$GPU)."
