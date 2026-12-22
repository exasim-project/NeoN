# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Instructions

- project skills live in `.agents/skills/` (e.g. `.agents/skills/review/SKILL.md` for PR reviews); read the matching `SKILL.md` before doing that kind of task
- keep changes as concise as possible

## Build

NeoN uses CMake with Ninja and cmake presets. Three presets are available: `develop` (Debug + tests), `production` (Release), and `profiling` (RelWithDebInfo + benchmarks).

```bash
# Configure and build
cmake --preset develop
cmake --build --preset develop

# Run all tests
ctest --preset develop

# Run a single test by name pattern
cd build/develop && ctest -R array -V

# Run a test binary directly (faster, no ctest overhead)
# Test binaries are named neon_test_<name> (e.g. neon_test_linear, neon_test_gaussGreenDiv)
./build/develop/bin/neon_test_array

# Build and run benchmarks
cmake --preset profiling && cmake --build --preset profiling
./build/profiling/bin/benchmarks/bench_field
```

Key cmake options: `NeoN_BUILD_TESTS`, `NeoN_BUILD_BENCHMARKS`, `NeoN_WITH_KOKKOS`, `NeoN_WITH_GINKGO`, `NeoN_WITH_MPI`, `NeoN_ENABLE_CLANG_TIDY`.

Pre-commit hooks are installed automatically when using the `develop` preset (`NeoN_DEVEL_TOOLS=ON`).

## Architecture

NeoN is a C++20 header-and-source library providing portable CFD primitives for frameworks like [NeoFOAM](https://github.com/exasim-project/NeoFOAM). It is not a standalone solver.

### Executor model

`Executor` (`include/NeoN/core/executor/executor.hpp`) is a `std::variant<SerialExecutor, CPUExecutor, GPUExecutor>`. Every data container and algorithm takes an `Executor` to select the target device. Use `std::visit` or `createDefaultExecutor()` to work with executors generically. Kokkos kernels must use `NEON_LAMBDA` (maps to `KOKKOS_LAMBDA`) and `NEON_INLINE_FUNCTION`.

**Note:** inside kernels use the wrappers from `include/NeoN/core/deviceFunctions.hpp` (`NeoN::min`, `NeoN::max`, `NeoN::abs`, `NeoN::sqrt`, the `NeoN::Sum`/`Min`/`Max` reducers, `NeoN::abort`, `NeoN::pair`, ...), never the `Kokkos::` versions. For concurrent updates of the same element use `atomicOps` (`include/NeoN/core/atomicOps.hpp`: `atomic(x) += v`), not raw atomics. The wrappers are thin forwarders to Kokkos for now; if a needed function is missing, add it to that header instead of calling `Kokkos::` directly. `deviceFunctions.hpp` also defines `NEON_LAMBDA`, `NEON_INLINE_FUNCTION` and `NEON_IF_ON_DEVICE`. Only the backend layer (executors, memory, `parallelAlgorithms.hpp`, `atomics.hpp`) uses Kokkos directly.

### Core data containers

- **`Vector<T>`** (`core/vector/`) — owning device-portable array; fundamental storage primitive.
- **`Array<T>`** (`core/array.hpp`) — similar owning container with slightly different semantics.
- **`View<T>`** (`core/view.hpp`) — non-owning span over device data, used inside kernels.
- **`Field<T>`** (`fields/field.hpp`) — pairs an internal `Vector<T>` with `BoundaryData<T>` for PDE fields.

Parallel primitives (`parallelFor`, `parallelReduce`) live in `core/parallelAlgorithms.hpp` and dispatch through the executor.

### Finite-volume layer

Cell-centred finite-volume abstractions live under `include/NeoN/finiteVolume/cellCentred/`:

| Sub-path | Purpose |
|---|---|
| `fields/volumeField.hpp` | `VolumeField<T>` — cell-centred field with BCs |
| `fields/surfaceField.hpp` | `SurfaceField<T>` — face-centred field |
| `operators/` | `GaussGreenDiv`, `GaussGreenGrad`, `GaussGreenLaplacian`, `DdtOperator` |
| `interpolation/` | `Linear`, `Upwind` face interpolation |
| `boundary/volume/` + `boundary/surface/` | Boundary condition implementations registered via `VolumeBoundaryFactory` / `SurfaceBoundaryFactory` |

`UnstructuredMesh` (`mesh/unstructured/unstructuredMesh.hpp`) stores face/cell topology and connectivity. `BoundaryMesh` holds patch data.

`SurfaceInterpolation<T>` (`interpolation/surfaceInterpolation.hpp`) is a type-erased wrapper over a `SurfaceInterpolationKernel<T>` virtual interface. Concrete schemes (Linear, Upwind, LinearUpwind) implement `interpolate()` and `weight()` on the kernel. The factory selects a scheme by string key via `RuntimeSelectionFactory`; operators receive a `SurfaceInterpolation<T>` instance and call through it.

### DSL

`include/NeoN/dsl/` provides PDE expression syntax:

- `SpatialOperator<T>` — type-erased wrapper (type erasure pattern) over any class satisfying `HasExplicitOperator` or `HasImplicitOperator` concepts.
- `TemporalOperator<T>` — wrapper for time-derivative terms.
- `Expression` — assembled collection of operators forming a PDE residual or linear system.
- `OperatorMixin` — CRTP-style base that concrete operators inherit to gain executor, coefficient, and field accessors.

### Linear algebra

`include/NeoN/linearAlgebra/`:
- `LinearSystem<ValueType, MatrixType>` — sparse system container.
- CSR (`csrSparsityPattern.hpp`) and COO (`cooSparsityPattern.hpp`) sparse matrix formats.
- Solver backends: Ginkgo (`ginkgo.hpp`) and PETSc (`petsc.hpp`), selected at configure time.

### Time integration

`include/NeoN/timeIntegration/`: `ForwardEuler`, `BackwardEuler`, `RungeKutta`, and optional SUNDIALS integration.

### Runtime selection factory

`core/runtimeSelectionFactory.hpp` — OpenFOAM-style string-keyed runtime polymorphism. Concrete classes self-register via static booleans. Used throughout boundary conditions, solvers, and operators.

### Database / field lifecycle

`core/database/`: `Database` → `Collection` → `Document` hierarchy. `FieldCollection` and `FieldDatabase` manage named fields and their old-time levels across time steps.

### Distributed / MPI

`core/mpi/` provides `Environment`, `FullDuplexCommBuffer`, `HalfDuplexCommBuffer`. `distributed/` adds `CommunicationPattern` and mesh `partitioning`. Distributed tests use `NeoN_catch_main_mpi` with `mpirun`.

Processor faces (MPI partition boundaries) follow two conventions (NeoFOAM vs NeoN synthetic: weight, delta, deltaCoeffs, flux orientation). Read the "Distributed meshes and processor faces" section in `doc/datastructures/unstructuredMesh.rst` and the `BoundaryMesh` class comment before touching any operator, interpolation or snGrad scheme on processor faces. Distributed tests need `mpirun -np 3`, they fail on a single rank.
