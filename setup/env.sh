# Environment for everything that runs on the training machine; train.sh loads it by itself.
# To run a module by hand:  source setup/env.sh && envs/sim/bin/python -m motion.plant_feet --help
# SM_ROOT is the project root, so the project can be moved or copied freely.
SM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export SM_ROOT
export HOME="$SM_ROOT/private-home" XDG_CACHE_HOME="$SM_ROOT/cache/xdg" XDG_CONFIG_HOME="$SM_ROOT/private-home/.config"
export TMPDIR="$SM_ROOT/tmp" HF_HOME="$SM_ROOT/cache/huggingface" TORCH_HOME="$SM_ROOT/cache/torch"
export WARP_CACHE_PATH="$SM_ROOT/cache/warp" NUMBA_CACHE_DIR="$SM_ROOT/cache/numba" MPLCONFIGDIR="$SM_ROOT/cache/matplotlib"
export CUDA_CACHE_PATH="$SM_ROOT/cache/cuda" MUJOCO_GL=egl WANDB_MODE=offline PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
