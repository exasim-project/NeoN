#!/usr/bin/env bash
#----------------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2023 - 2025 NeoN authors
#
# SPDX-License-Identifier: Unlicense
#----------------------------------------------------------------------------------------

set -euo pipefail

# Check required environment variables
GPU_VENDOR=${GPU_VENDOR:?Error: Must set GPU vendor (nvidia|amd|intel)}
PRESET="develop"

echo "Selected GPU type: $GPU_VENDOR"

# The runner sets its own PATH, so the PATH entries of the image are lost: add the
# GPU-aware MPICH of the Ginkgo images and the CUDA toolkit back (missing dirs are harmless).
export PATH="/opt/mpich/bin:/usr/local/cuda/bin:${PATH}"

# Launch the MPI tests with MPICH's own mpiexec, matching the libmpi NeoN links, and start
# the ranks locally: inside the Slurm allocation hydra would otherwise bootstrap through
# srun, and every rank comes up as a singleton.
export HYDRA_BOOTSTRAP=fork
MPIEXEC="$(command -v mpiexec.mpich || command -v mpiexec || true)"
echo "=== MPI launcher: ${MPIEXEC} ==="
[ -n "${MPIEXEC}" ] && { "${MPIEXEC}" --version | head -4 || true; }

# Use the Ginkgo of the image unless cmake/Versions.cmake requests a commit it lacks.
GINKGO_ARGS="$(./ci/ginkgo-cmake-args.sh)"
# The images put their Ginkgo on LD_LIBRARY_PATH, which the loader searches before the RUNPATH of
# the build tree. A Ginkgo built with CPM has the same soname, so drop the image's from the path,
# or the tests load it instead.
if [ -n "${GINKGO_ARGS}" ]; then
    LD_LIBRARY_PATH="$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' |
        { grep -vx "${Ginkgo_ROOT:-/opt/ginkgo}/lib\(64\)\?/\?" || true; } | paste -sd: -)"
    export LD_LIBRARY_PATH
    echo "LD_LIBRARY_PATH without the image's Ginkgo: ${LD_LIBRARY_PATH}"
fi

echo "=== Tool versions ==="
cmake --version
g++ --version || clang++ --version

if [ "$GPU_VENDOR" == "nvidia" ]; then
    echo "=== NVIDIA GPU and compiler driver info ==="
    nvidia-smi --query-gpu=gpu_name,memory.total,driver_version --format=csv
    nvcc --version

    echo "=== Configuring, building, and testing NeoN on NVIDIA ==="
    export CUDA_VISIBLE_DEVICES=0
    cmake --preset develop ${GINKGO_ARGS} \
        -DNeoN_DEVEL_TOOLS=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=89 \
        -DNeoN_WITH_THREADS=OFF \
        -DNeoN_WITH_MPI=ON \
        -DMPIEXEC_EXECUTABLE="${MPIEXEC}" \
        -DNeoN_BUILD_BENCHMARKS=ON
    cmake --build --preset develop
    # The CI OpenMPI uses the shared-memory transport (mca_btl_vader) which is
    # not CUDA-aware.  Force staging through host buffers to avoid a SIGSEGV
    # when device pointers are passed to MPI_Isend.
    export NEON_FORCE_HOST_BUFFER=1
    ctest --preset develop -E bench --output-on-failure

elif [ "$GPU_VENDOR" == "amd" ]; then
    # Set up environment
    export CXX_COMPILER_PATH="$(which g++)"
    export CXX_SOURCE="${CXX_COMPILER_PATH%/*/*}"
    export CXX_LIBDIR="${CXX_SOURCE}/lib64"
    export LD_LIBRARY_PATH=${CXX_LIBDIR}:${LD_LIBRARY_PATH}

    echo "=== AMD GPU and compiler driver info ==="
    rocminfo | grep "AMD"
    hipcc --version
    which mpirun

    echo "=== Configuring, building, and testing NeoN on AMD ==="
    cmake --preset develop ${GINKGO_ARGS} \
        -DNeoN_DEVEL_TOOLS=OFF \
        -DCMAKE_PREFIX_PATH=/opt/rocm \
        -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
        -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
        -DCMAKE_CXX_FLAGS="--gcc-toolchain=${CXX_SOURCE}" \
        -DCMAKE_EXE_LINKER_FLAGS="-L${CXX_LIBDIR}" \
        -DCMAKE_HIP_ARCHITECTURES=gfx90a \
        -DKokkos_ARCH_AMD_GFX90A=ON \
        -DNeoN_WITH_THREADS=OFF \
        -DNeoN_WITH_MPI=ON \
        -DMPIEXEC_EXECUTABLE="${MPIEXEC}" \
        -DNeoN_BUILD_BENCHMARKS=ON
    cmake --build --preset develop
    # See NVIDIA comment above — same rationale for AMD ROCm MPI.
    export NEON_FORCE_HOST_BUFFER=1
    ctest --preset develop -E bench --output-on-failure

elif [ "$GPU_VENDOR" == "intel" ]; then
    SYCL_PI_TRACE=1
    sycl-ls 2>/dev/null | grep '^\[level_zero:gpu\]'

    # Compiler info (non-fatal)
    icpx --version 2>/dev/null | head -1 || echo "icpx not found"

    # A Ginkgo built with CPM looks up oneMKL, whose default tbb_thread SYCL threading needs
    # a TBB the image lacks; the sequential threading only affects MKL on the host.

    # Intel PVC has two tiles and implicit scaling routes work across them;
    # sycl::queue::wait() only drains the root-device queue and misses
    # in-flight work on tile 1, causing GPU page faults on freed USM memory.
    # COMPOSITE hierarchy exposes each tile as a separate L0 device so Kokkos
    # selects a single tile — all work and synchronisation stay on one tile.
    export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE

    echo "=== Configuring, building, and testing NeoN on Intel ==="
    cmake --preset develop ${GINKGO_ARGS} \
        -DNeoN_DEVEL_TOOLS=OFF \
        -DCMAKE_CXX_COMPILER=icpx \
        -DMKL_SYCL_THREADING=sequential \
        -DCMAKE_CXX_FLAGS="-Wno-deprecated-declarations -Wno-sycl-2020-compat" \
        -DKokkos_ENABLE_SYCL=ON \
        -DKokkos_ARCH_INTEL_PVC=ON \
        -DNeoN_WITH_THREADS=OFF \
        -DNeoN_WITH_MPI=OFF \
        -DNeoN_BUILD_BENCHMARKS=ON \
        -DCMAKE_BUILD_TYPE="release"
    cmake --build --preset develop
    ctest --preset develop -E bench --output-on-failure

else
    echo "Unknown GPU type: $GPU_VENDOR"
    exit 1
fi
