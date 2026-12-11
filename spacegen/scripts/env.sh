# GPU environment for spacegen on this machine: source before `uv run spacegen ...`.
# gsplat compiles its CUDA kernels on first use; it needs a CUDA toolkit matching torch
# (12.x) and a writable, project-specific extensions folder.
export CUDA_HOME=${CUDA_HOME:-/home/utkarsh/namma-space-iitb-vyas/outputs/runtime/cuda-12.1}
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_spacegen}
# COLMAP mapping on the GPU (Ceres 2.3 + cuDSS), built by scripts/colmap_gpu/build_env.sh.
# spacegen.sfm.mapping.run_mapper uses it when set and falls back to the CPU pycolmap otherwise.
if [ -x "${MAMBA_ROOT_PREFIX:-$HOME/micromamba}/envs/colmap-build/bin/python" ]; then
  export SPACEGEN_COLMAP_PYTHON=${SPACEGEN_COLMAP_PYTHON:-${MAMBA_ROOT_PREFIX:-$HOME/micromamba}/envs/colmap-build/bin/python}
fi
