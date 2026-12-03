#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT_DIR/mosaic-p40}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
TORCH_VERSION="${TORCH_VERSION:-2.5.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.1}"
TORCH_CUDA_ARCH_LIST_VALUE="${TORCH_CUDA_ARCH_LIST_VALUE:-6.1}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
TOOLCHAIN_PREFIX="${TOOLCHAIN_PREFIX:-/gpfs/cdsi_ess/home/limr/.conda/envs/gcc-11/bin}"
CC="${CC:-$TOOLCHAIN_PREFIX/x86_64-conda-linux-gnu-gcc}"
CXX="${CXX:-$TOOLCHAIN_PREFIX/x86_64-conda-linux-gnu-g++}"
AR="${AR:-$TOOLCHAIN_PREFIX/x86_64-conda-linux-gnu-gcc-ar}"
NM="${NM:-$TOOLCHAIN_PREFIX/x86_64-conda-linux-gnu-gcc-nm}"
RANLIB="${RANLIB:-$TOOLCHAIN_PREFIX/x86_64-conda-linux-gnu-gcc-ranlib}"
BUILD_ROOT="${BUILD_ROOT:-$ROOT_DIR/.build/mosaic-p40}"
WHEEL_DIR="${WHEEL_DIR:-$BUILD_ROOT/wheels}"
MAX_JOBS="${MAX_JOBS:-$(nproc)}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--env-dir PATH]

Create a dedicated Mosaic environment for Tesla P40 GPUs by building PyTorch
and Torchvision from source with TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST_VALUE}.

Environment variables:
  ENV_DIR                     Target virtualenv path (default: $ENV_DIR)
  PYTHON_BIN                  Python interpreter to use (default: $PYTHON_BIN)
  TORCH_VERSION               PyTorch version to build (default: $TORCH_VERSION)
  TORCHVISION_VERSION         Torchvision version to build (default: $TORCHVISION_VERSION)
  TORCH_CUDA_ARCH_LIST_VALUE  CUDA arch list (default: $TORCH_CUDA_ARCH_LIST_VALUE)
  CUDA_HOME                   CUDA toolkit root (default: $CUDA_HOME)
  TOOLCHAIN_PREFIX            Compiler toolchain bin dir (default: $TOOLCHAIN_PREFIX)
  CC                          C compiler path (default: $CC)
  CXX                         C++ compiler path (default: $CXX)
  BUILD_ROOT                  Source/build workspace (default: $BUILD_ROOT)
  WHEEL_DIR                   Wheel output directory (default: $WHEEL_DIR)
  MAX_JOBS                    Parallel build jobs (default: $MAX_JOBS)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-dir)
            ENV_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

require_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Missing required command: $1" >&2
        exit 1
    fi
}

require_cmd "$PYTHON_BIN"
require_cmd git
require_cmd cmake
require_cmd uv

if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    echo "nvcc not found at $CUDA_HOME/bin/nvcc" >&2
    exit 1
fi

CUDA_LIB_DIR="$CUDA_HOME/lib64"
if [[ -d "$CUDA_HOME/targets/x86_64-linux/lib" ]]; then
    CUDA_LIB_DIR="$CUDA_HOME/targets/x86_64-linux/lib"
fi
CUPTI_LIB_DIR="$CUDA_HOME/extras/CUPTI/lib64"
if [[ ! -d "$CUPTI_LIB_DIR" && -d "$CUDA_HOME/targets/x86_64-linux/lib" ]]; then
    CUPTI_LIB_DIR="$CUDA_HOME/targets/x86_64-linux/lib"
fi

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_LIB_DIR:$CUPTI_LIB_DIR:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_LIB_DIR:$CUPTI_LIB_DIR:${LD_LIBRARY_PATH:-}"
export LDFLAGS="-L$CUDA_LIB_DIR -L$CUPTI_LIB_DIR -Wl,-rpath,$CUDA_LIB_DIR -Wl,-rpath,$CUPTI_LIB_DIR ${LDFLAGS:-}"

require_cmd nvcc

if [[ ! -x "$CC" || ! -x "$CXX" ]]; then
    echo "Compiler toolchain not found: CC=$CC CXX=$CXX" >&2
    exit 1
fi

export CC CXX AR NM RANLIB
export PATH="$(dirname "$CC"):$PATH"
export CUDAHOSTCXX="$CXX"

mkdir -p "$BUILD_ROOT" "$WHEEL_DIR"

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    echo "Creating virtual environment at $ENV_DIR"
    uv venv "$ENV_DIR" --python "$PYTHON_BIN"
else
    echo "Reusing existing virtual environment at $ENV_DIR"
fi

source "$ENV_DIR/bin/activate"
PYTHON_IN_ENV="$ENV_DIR/bin/python"

echo "Installing build tooling"
uv pip install --python "$PYTHON_IN_ENV" --upgrade pip setuptools wheel "cmake<4" ninja typing_extensions pyyaml

echo "Using compiler toolchain:"
"$CC" --version | head -n 1
"$CXX" --version | head -n 1

build_torch() {
    local src_dir="$BUILD_ROOT/pytorch"
    if [[ ! -d "$src_dir" ]]; then
        git clone --recursive --branch "v$TORCH_VERSION" https://github.com/pytorch/pytorch.git "$src_dir"
    fi
    cd "$src_dir"
    git submodule sync --recursive
    git submodule update --init --recursive

    export MAX_JOBS
    export TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST_VALUE"
    export USE_CUDA=1
    export USE_NINJA=1
    export USE_DISTRIBUTED=0
    export USE_MPI=0
    export USE_GLOO=0
    export USE_TENSORPIPE=0
    export USE_KINETO=0
    export USE_CUPTI_SO=0
    export CMAKE_ARGS="-DUSE_DISTRIBUTED=OFF -DUSE_MPI=OFF -DUSE_GLOO=OFF -DUSE_TENSORPIPE=OFF -DUSE_KINETO=OFF -DUSE_CUPTI_SO=OFF"

    rm -rf build
    "$PYTHON_IN_ENV" -m pip wheel --no-deps --no-build-isolation -w "$WHEEL_DIR" .
    "$PYTHON_IN_ENV" -m pip install "$WHEEL_DIR"/torch-"$TORCH_VERSION"*.whl
}

build_torchvision() {
    local src_dir="$BUILD_ROOT/vision"
    if [[ ! -d "$src_dir" ]]; then
        git clone --recursive --branch "v$TORCHVISION_VERSION" https://github.com/pytorch/vision.git "$src_dir"
    fi
    cd "$src_dir"
    git submodule sync --recursive
    git submodule update --init --recursive

    export MAX_JOBS
    export TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST_VALUE"
    export FORCE_CUDA=1
    export USE_NINJA=1

    rm -rf build
    "$PYTHON_IN_ENV" -m pip wheel --no-deps --no-build-isolation -w "$WHEEL_DIR" .
    "$PYTHON_IN_ENV" -m pip install "$WHEEL_DIR"/torchvision-"$TORCHVISION_VERSION"*.whl
}

echo "Building PyTorch $TORCH_VERSION for sm_${TORCH_CUDA_ARCH_LIST_VALUE/./}"
build_torch

echo "Building Torchvision $TORCHVISION_VERSION for sm_${TORCH_CUDA_ARCH_LIST_VALUE/./}"
build_torchvision

echo "Installing Mosaic runtime dependencies"
uv pip install \
    "gradio[oauth]>=5.49.0,<6.0.0" \
    "lightning>=2.6.0" \
    "loguru>=0.7.3" \
    "memory-profiler>=0.61.0" \
    "nn-template-core==0.4.0" \
    "numpy>=1.24.0,<2.0" \
    "seaborn>=0.13.2" \
    "setuptools>=65.0.0,<70.0.0" \
    "spaces>=0.30.0" \
    "statsmodels>=0.14.6"
uv pip install --no-deps "git+https://github.com/kmboehm/paladin.git@main"
uv pip install --no-deps "git+https://github.com/pathology-data-mining/Mussel.git@v1.3.2"
uv pip install --no-deps -e "$ROOT_DIR"

echo
echo "mosaic-p40 environment created at: $ENV_DIR"
echo "Activate with:"
echo "  source \"$ENV_DIR/bin/activate\""
echo "Suggested validation:"
echo "  pytest tests/test_hardware.py -v"
