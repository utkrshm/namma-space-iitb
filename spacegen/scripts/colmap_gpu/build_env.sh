#!/usr/bin/env bash
# Build pycolmap 4.2.1 with GPU bundle adjustment (Ceres 2.3 + cuDSS) in a micromamba env.
# No sudo. ~40 min on 32 cores. Result: $MAMBA_ROOT_PREFIX/envs/colmap-build/bin/python.
#
# Why from source: pip's pycolmap-cuda12 and conda-forge's CUDA pycolmap link a Ceres without
# cuDSS (or without CUDA), so the global mapper's sparse solves still run on the CPU
# ("Requested to use GPU ... Falling back to CPU-based sparse solvers"). conda-forge's Ceres 2.3
# with cuDSS is on a dev label, and conda-forge's pycolmap pins Ceres < 2.3.
#
# Driver 535 reports CUDA 12.2; the CUDA 12.9 runtime runs on it through minor-version
# compatibility (code is built for sm_86, no PTX JIT). CONDA_OVERRIDE_CUDA lets conda install it.
set -euo pipefail
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/micromamba}
export CONDA_OVERRIDE_CUDA=12.9
MM=${MM:-$HOME/.local/bin/micromamba}
SRC=${SRC:-$HOME/r2-tools/colmap-src}
ARCH=${CUDA_ARCH:-86}   # RTX A4000

$MM create -y -n colmap-build -c conda-forge/label/ceres_solver_dev -c conda-forge \
  python=3.11 cuda-version=12.9 "conda-forge/label/ceres_solver_dev::ceres-solver=2.3.0dev1=gpugpl*" \
  libcudss "libcudss-dev=0.8.0.10" cuda-nvcc cuda-cudart-dev libcurand-dev libcublas-dev libcusparse-dev \
  libcusolver-dev "gxx_linux-64=13" "gcc_linux-64=13" cmake ninja make libboost-devel eigen cgal-cpp \
  sqlite flann glog gflags metis libopenimageio lz4-c fmt libfaiss glew pybind11 pybind11-stubgen \
  scikit-build-core numpy libgl-devel suitesparse libblas libcblas pip

mkdir -p "$SRC" && cd "$SRC"
curl -sL -o colmap-4.2.1.zip https://github.com/colmap/colmap/archive/4.2.1.zip
echo "62c7fbdd87641581d38c9f4b0a8993daeb243b7585fc95572f68471164efeacc  colmap-4.2.1.zip" | sha256sum -c
unzip -q -o colmap-4.2.1.zip && mkdir -p colmap-4.2.1/build && cd colmap-4.2.1/build

$MM run -n colmap-build bash -c "cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=\$CONDA_PREFIX -DCMAKE_PREFIX_PATH=\$CONDA_PREFIX \
  -DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DCMAKE_CUDA_COMPILER=\$CONDA_PREFIX/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=\$CXX -DCASPAR_ENABLED=ON -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF \
  -DMVS_ENABLED=OFF -DONNX_ENABLED=OFF -DFETCH_FAISS=OFF -DDOWNLOAD_ENABLED=OFF -DCCACHE_ENABLED=OFF \
  -DTESTS_ENABLED=OFF && ninja -j 24 && ninja install"
cd ..
$MM run -n colmap-build bash -c 'CMAKE_ARGS="-DCMAKE_PREFIX_PATH=$CONDA_PREFIX -GNinja -DGENERATE_STUBS=OFF" \
  CMAKE_BUILD_PARALLEL_LEVEL=24 python -m pip install . --no-build-isolation --no-deps'
"$MAMBA_ROOT_PREFIX/envs/colmap-build/bin/python" -I -c "import pycolmap; assert pycolmap.has_cuda; print('ok', pycolmap.__version__)"
