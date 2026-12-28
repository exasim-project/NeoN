# Version 0.4.0 (unreleased)
## Features
- Add the compressible form of the `totalPressure` volume boundary condition: with the dictionary entries `psi` (name of the compressibility field) and `gamma`, inflow faces impose the isentropic stagnation relation p = p0/(1 + 0.5 psi (gamma - 1)/gamma |U|^2)^(gamma/(gamma - 1)), or p = p0/(1 + 0.5 psi |U|^2) for gamma = 1 [#767](https://github.com/exasim-project/NeoN/pull/767)
### Misc
- Add `mpi::allReduce(value, op)` and `mpi::allReduce(span, op)`, declared in every build (a no-op without MPI), so `coNum` and the matrix relaxation reduce over ranks without `#ifdef NF_WITH_MPI_SUPPORT` [#806](https://github.com/exasim-project/NeoN/pull/806)
- Select how the finite-volume operators accumulate the internal faces into the cells: `faceBased` (one thread per face, atomic updates) or `cellBased` (one thread per cell over the cached cell-to-face stencil, no atomics, the default), globally by a top-level `loopStrategy faceBased;` in fvSchemes and per operator by a trailing keyword of the scheme entry, e.g. `grad(U) Gauss linear faceBased;` or `laplacian(nu,U) Gauss linear corrected cellBased;`. It covers the explicit Gauss `grad` (scalar and vector), the cellLimited gradients, `div`, `bounded` div, `laplacian`, `surfaceIntegrate` (global entry), `reconstruct` and `computeCoNum` (new `LoopStrategy` argument), and the implicit assembly of `div`, `bounded` div, `laplacian`, their deferred corrections and the fused div+Laplacian and ddt+div+Laplacian (the strategy of the div entry, else of the laplacian entry), all through one helper, `accumulateFaceContributions`; the implicit operators no longer choose their loop from the `CellBasedIterator` of the linear system, and the fused ddt+div+Laplacian now also assembles face by face
- Document the clean-room rule for implementations (no code derived from OpenFOAM or other GPL source, cite a paper instead) in `CONTRIBUTING.md` and the contributing guide, and add a review skill (`.agents/skills/review`) that checks PRs against it, referenced from `.github/copilot-instructions.md` for Copilot code review
- Add `atomicOps(exec)`: `atomic(res[i]) += value` in a kernel (also `-=`, `max` and `min`, per component for `Vec3` and `Tensor`) is atomic on the GPU and on several CPU threads and a plain update on the `SerialExecutor`. The face loops of the operators, `coNum`, `reconstruct`, the cellLimited gradients and the linear-system boundary and relaxation kernels use it; the explicit Gauss `div` is 28 % (scalar) and 53 % (`Vec3`) faster on the `SerialExecutor` [#790](https://github.com/exasim-project/NeoN/pull/790)
- Add `NeoN/core/deviceFunctions.hpp`, which wraps the Kokkos functions used inside kernels (`NeoN::min`, `NeoN::max`, `NeoN::abs`, `NeoN::sqrt`, `NeoN::atomic_add`/`sub`/`max`/`min` (used by `atomicOps`), the `NeoN::Sum`/`Min`/`Max` reducers, `NeoN::abort` and `NeoN::pair`); for now these are aliases of the Kokkos versions, and NeoN code calls them instead of `Kokkos::`
- Add the `vanLeer` TVD interpolation scheme for scalar fields, which shares its face loop with `limitedLinear`: `computeLimitedLinearWeights` becomes `computeTVDWeights`, templated on the limiter
- Compute the linear interpolation on internal faces as `w*(P - N) + N`, as OpenFOAM does, instead of `w*P + (1 - w)*N`: it returns equal cell values exactly, and other values may differ in the last digit
- Add `CellToFaceStencil::computeStencil()`, the cell-to-face stencil with the boundary faces after the internal ones, and `readOrCreateCellFaces(mesh)`, which caches it per mesh; the Gauss-Green gradient reads the same cached stencil
- Python bindings: `correct_boundary_conditions(phi)` on volume fields passes the face flux to flux-dependent boundary conditions such as `inletOutlet` and `outletInlet`
- Link the Doxygen API reference from the README, the docs landing page and a new API Reference page in the docs sidebar; per-class links in the user guide now point to the Doxygen pages of the same docs version [#787](https://github.com/exasim-project/NeoN/issues/787)
- Add an fvm/fvc-style Python field API: in-place operators and `f[:] = ...` on volume and surface fields, `field.boundary_field[i]` live patch views (by patch index), `nn.sqr`/`nn.mag`/`nn.min`/`nn.max`, `nn.exp.interpolate`, `nn.exp.reconstruct`, `nn.imp.sp`, Vec3 volume-field subtraction and per-face Dirichlet values on a patch; `nn.exp.interpolate` raises `ValueError` for an unknown or flux-dependent scheme instead of exiting the process [#755](https://github.com/exasim-project/NeoN/pull/755)
- Accumulate `Vec3` values component by component in the Laplacian, `div`, `boundedDiv`, `grad`, `surfaceIntegrate` and the fused div+Laplacian (`atomicAdd`/`atomicSub` in `core/atomics.hpp`): `Kokkos::atomic_add` on a `Vec3` takes a lock per update on a GPU; on an MI300A at 3.68M cells the implicit `div` of a vector field with `linearUpwind` goes from 67 to 8.5 ms and the deferred correction of a vector Laplacian is 35 times faster [#777](https://github.com/exasim-project/NeoN/pull/777)
- Python bindings: add `Dictionary.isDict(key)`, `Dictionary.entryType(key)` and `TokenList.type_name(idx)`, which name the stored type (`"int"`, `"double"`, `"string"`, `"bool"`, `"Vec3"`, `"TokenList"`, `"Dictionary"`), and, named as in pybFoam, `Dictionary.get[T](key)` (`KeyError` if missing) and `Dictionary.getOrDefault[T](key, default_value)` for `T` in `int`, `float`, `str`, `bool` (a bool, or a Switch word such as `yes`/`off` stored as a string), `Vec3`, `TokenList`, `Dictionary` and `list[str]`; a wrong-typed `get_*` raises `TypeError`, a missing key `KeyError` and a token index out of range `IndexError`, without writing to stderr. Add `TokenList::isType<T>(idx)` [#756](https://github.com/exasim-project/NeoN/pull/756)
- Add `operator==` to the DSL: `lhs == rhs` builds an `Equation` that keeps both sides as separate expressions and converts to `lhs - rhs`, so a momentum equation can be written as `ddt(U) + div(phi, U) - laplacian(nu, U) == -grad(p)` while its left-hand side is still available on its own, e.g. for the H operator of PISO/SIMPLE
- Add the `outletInlet` volume boundary condition, the counterpart of `inletOutlet`: fixed `outletValue` on outflow faces (phi >= 0), zero gradient on inflow faces [#750](https://github.com/exasim-project/NeoN/pull/750)
- Compute the Gauss gradient of a vector field cell by cell, without atomics, as the scalar gradient already does [#791](https://github.com/exasim-project/NeoN/pull/791)
- Keep the explicit instantiations of the boundary conditions, interpolation and face-normal gradient schemes and heavy includes out of public headers, which cuts NeoN's compile time by 25 % in a CUDA build [#746](https://github.com/exasim-project/NeoN/pull/746)
- Run the build-and-test jobs of stacked pull requests one stack member at a time, through per-stack job concurrency groups that queue, instead of a full set of runners per pull request
- Add an `osx-arm64` Open MPI flavour of the `neon-pde` conda package, built against conda-forge's Open MPI 5.0 as bundled by OpenFOAM for macOS
- Skip the build-and-test jobs, on GitHub and LRZ, for PRs that only change documentation [#390](https://github.com/exasim-project/NeoN/issues/390)
- When a PR is closed, cancel its GitHub Actions runs and LRZ GitLab pipelines and delete the LRZ copy of its branch and the mirror branches of fork PRs [#449](https://github.com/exasim-project/NeoN/issues/449)
- Accept an optional `name` for the result of the Python `SurfaceInterpolation*.interpolate`: operators such as `laplacian` look up their scheme by the field name, and the default `interpolated_<src>` (`interpolated_tmp` for an arithmetic source) matches no declared key [#704](https://github.com/exasim-project/NeoN/pull/704)
- Release a merged PR labelled `patch-release` as the next patch version: apply it to `release/vX.Y.x`, tag, and publish the GitHub release, conda packages, wheels and Zenodo record
- Label PRs automatically by area (`type:*`) and kind of change [#725](https://github.com/exasim-project/NeoN/pull/725)
- Consolidate the GitHub CI workflows into a single `ci.yaml` with a label gate [#613](https://github.com/exasim-project/NeoN/pull/613)
- Bump Kokkos to 5.3.0 [#658](https://github.com/exasim-project/NeoN/pull/658)
- Publish nightly `neon-pde` conda packages of develop to the prefix.dev `exasim-project/nightlies` channel when develop changed [#735](https://github.com/exasim-project/NeoN/pull/735)
- Add Open MPI flavours of the `neon-pde` conda package, built with GCC and with clang, for downstream MPI codes such as NeoFOAM [#736](https://github.com/exasim-project/NeoN/pull/736)
## Fixes
- The face-by-face assembly of the fused implicit div+Laplacian (`dsl::optimize`) scaled the diagonal of the owner cell by the operator coefficients of the neighbour cell and vice versa; with a coefficient that varies in space it now matches the un-fused operators
- An explicit source whose field does not have one value per cell of the assembled system (`exp.source`, or `eqn + field` in Python) raises `std::invalid_argument` at assembly instead of reading out of bounds, and Python `eqn ± field` with a field on another executor raises `ValueError` [#755](https://github.com/exasim-project/NeoN/pull/755)
- Run the unit tests of the address-sanitizer CI job under ASan again: the step runs with `sh` in the Ginkgo container, where `[[` does not exist, so `libasan.so` was never preloaded and every test aborted at startup [#752](https://github.com/exasim-project/NeoN/pull/752)
- Fix CI workflows: sanitizer runs on push/schedule, a skipped Ubuntu build step, broken cache conditions and keys; remove unused AWS workflow [#612](https://github.com/exasim-project/NeoN/pull/612)

# Version 0.3.1 (2026/12/13)
## Fixes
- **Breaking:** adapt the Ginkgo backend to the Ginkgo 2.0 separation of operators and vectors ([ginkgo#1888](https://github.com/ginkgo-project/ginkgo/issues/1888)) and bump the pinned Ginkgo to `986fa9f`: the vectors NeoN hands to Ginkgo are `matrix::MultiVector` instead of `matrix::Dense`, `LinOp::apply_impl` of `MergedPgm` and its transfer operators takes `AbstractMultiVector`, the L1-scaled residual criterion returns `stopping_indicators` from `check_impl`, and `gko::experimental::distributed`/`mpi` are now `gko::distributed`/`gko::mpi`, and `Executor::get_master` is now `get_host`. NeoN 0.3.1 requires this Ginkgo, and code that uses NeoN's Ginkgo types directly has to follow the same changes. NeoN did not build against the nightly Ginkgo image the CI jobs run in [#786](https://github.com/exasim-project/NeoN/pull/786)
- Fix a null-pointer call (segfault) with nvcc when `fill`, `map`, `setContainer` or the container `parallelFor` are used from several translation units of one library: their kernels are now named functors instead of extended lambdas. The other kernels that were defined in headers (boundary conditions, `ddtFluxCorr`, `removeBoundaryContributions`, the diagonal solver, the merged Pgm helpers, `SetReference`, `FixedValueConstraints`, the explicit source subtraction, matrix and field relaxation) move into source files, and a pre-commit hook rejects `NEON_LAMBDA` and `KOKKOS_LAMBDA` in headers [#676](https://github.com/exasim-project/NeoN/pull/676)
- Record the boundary-face diagonal of the fused div+Laplacian operator (`GaussGreenDivLaplacian`, selected by `dsl::optimize`) in `boundaryMatrix` with the same sign as the un-fused operators and accumulate it, and its `boundaryRhs`, instead of overwriting them: `removeBoundaryContributions` left the fused diagonal off by twice the boundary coefficient, and the contribution of an earlier operator on the same face was lost. On a physical boundary face with inflow, the fused operator also dropped the convective diagonal term of a fixedGradient or zeroGradient patch, because it used the upwind boundary weight 0 instead of 1. In both the fused and the un-fused implicit div, the right-hand-side term of a fixedGradient patch, `refGradient/deltaCoeffs`, is now multiplied by the face flux and the operator coefficient; it was added without them, so a nonzero fixedGradient was convected with the wrong magnitude, and with the wrong sign for a negative coefficient [#765](https://github.com/exasim-project/NeoN/pull/765)
- Apply gamma in the explicit Gauss-Green laplacian; `exp::laplacian(gamma, phi)` returned `laplacian(phi)` for any gamma [#763](https://github.com/exasim-project/NeoN/pull/763)
- Fix processor faces in MPI runs: include them in the explicit Gauss `div` and laplacian, apply the deferred non-orthogonal correction of the `corrected` and `limitedCorrected` laplacian on them, select the upwind cell of `upwind`, `linearUpwind` and `limitedLinear` from the flux leaving the local cell, compute the distances of `linearUpwind` and `limitedLinear` from the face and cell centres, include the processor couplings in the matrix relaxation, and keep the boundary geometry of the last rank of `create1DUniformMeshPart` in the order of its boundary faces [#758](https://github.com/exasim-project/NeoN/pull/758)
- Apply `SetReference` on the MPI rank that owns the reference cell: the owning rank passes its local cell index and all other ranks pass `std::nullopt`, as `SetReference` now takes a `std::optional<localIdx>`; it was always applied on rank 0 [#758](https://github.com/exasim-project/NeoN/pull/758)
- Pass a `bool` entry of a solver dictionary to Ginkgo as a boolean, so switches such as Gmres `flexible` or Pgm `deterministic` can be set from a dictionary; `NeoN::la::ginkgo::parse` threw `unsupported type: b` [#753](https://github.com/exasim-project/NeoN/pull/753)
- Build the `neon-pde` conda packages without conda-forge's `-fvisibility-inlines-hidden`, which gave every library linking libNeoN its own runtime-selection tables, so downstream codes did not see NeoN's boundary conditions and operators [#743](https://github.com/exasim-project/NeoN/pull/743)
- Build the CUDA code of Ginkgo and Umpire for the architectures Kokkos targets, unless `CMAKE_CUDA_ARCHITECTURES` is set: Umpire enabled the CUDA language first, so `CMAKE_CUDA_ARCHITECTURES` defaulted to the nvcc default (sm_52) and Ginkgo and Umpire were built for sm_52 only (e.g. instead of sm_90 on H200) [#738](https://github.com/exasim-project/NeoN/pull/738)

# Version 0.3.0 (2026/11/23)
## Features
- Require Python 3.11 and `nanobind>=3,<4`, and always link nanobind statically, so `_neon` shares its ABI with pybFoam and NeoFOAM [#693](https://github.com/exasim-project/NeoN/pull/693)
- Compute the scalar Gauss gradient cell by cell, without atomics, using a cell-to-face stencil cached in `mesh.stencilDB()` [#547](https://github.com/exasim-project/NeoN/pull/547)
- Add `TrackingMesh`, mesh walk (`pointInCell`, `locateCell`) and cellPoint interpolation (`pointToBarycentric`, `interpolateCellPoint`) for locating points in a mesh [#670](https://github.com/exasim-project/NeoN/pull/670)
- Add `slip` and `inletOutlet` volume boundary conditions [#565](https://github.com/exasim-project/NeoN/pull/565)
- Add corrected and limited-corrected face-normal gradient schemes [#514](https://github.com/exasim-project/NeoN/pull/514)
- Add experimental support for cell based assembly strategies [#471](https://github.com/exasim-project/NeoN/pull/471),[#517](https://github.com/exasim-project/NeoN/pull/517), [#473](https://github.com/exasim-project/NeoN/pull/473)
- Add experimental support for COO and CSR Matrices [#486](https://github.com/exasim-project/NeoN/pull/486)
- Add experimental umpire support [#455](https://github.com/exasim-project/NeoN/pull/455)
- Add experimental MPI support [#519](https://github.com/exasim-project/NeoN/pull/519), [#520](https://github.com/exasim-project/NeoN/pull/520), [#512](https://github.com/exasim-project/NeoN/pull/512), [#525](https://github.com/exasim-project/NeoN/pull/525), [#531](https://github.com/exasim-project/NeoN/pull/531), [#522](https://github.com/exasim-project/NeoN/pull/522)
- Add scalar-scalar `ddt(rho, phi)` overloads to the explicit DSL (`dsl::exp::ddt`) and to the Python `imp`/`exp` bindings, for density-weighted terms such as `ddt(rho, he)` and `ddt(psi, p)` [#618](https://github.com/exasim-project/NeoN/pull/618)
- Add python bindings via nanobind [#382](https://github.com/exasim-project/NeoN/pull/382)
- Correct the Ginkgo version to 2.0.0 (unreleased) [#493](https://github.com/exasim-project/NeoN/pull/493)
- Add `mag_sqr` for Vec3 `VolumeField` to the Python bindings [#619](https://github.com/exasim-project/NeoN/pull/619)
- Add tensor and symmTensor primitives, Su type sourceTerm and passing of fields to BCs [#428](https://github.com/exasim-project/NeoN/pull/428)
- Add arithmetic between scalar and Vec3 `SurfaceField`s (`scalar * Vec3`, `Vec3 + Vec3`, `Vec3 - Vec3`) in C++ and the Python bindings [#623](https://github.com/exasim-project/NeoN/pull/623)
- Add Python bindings to create volume and surface boundary conditions from a dictionary, `Dictionary.insert_vec3`/`get_vec3`, `boundary_data_value` for Vec3 fields and `__has_ginkgo__` [#677](https://github.com/exasim-project/NeoN/pull/677)
- Add uniform mesh generator [#475](https://github.com/exasim-project/NeoN/pull/475)
- Add distributed (processor-boundary) support: exact processor-face geometry and non-orthogonal corrected/limited snGrad correction, plus a one-time `set()` / per-iteration `update()` boundary-condition interface [#528](https://github.com/exasim-project/NeoN/pull/528)
- Add DSL expression optimizer infrastructure for operator fusing [#452](https://github.com/exasim-project/NeoN/pull/452)
- Add L1-norm stopping criterion [#538](https://github.com/exasim-project/NeoN/pull/538)
- Add `MergedPgm` multigrid coarsening, which merges several Pgm steps into one level and is selectable from a solver `configFile` as `neon::pgmMerge1`..`neon::pgmMerge4` or `{"type": "neon::MergedPgm", ...}`. It supports `generate_reuse`, which the Ginkgo solver now uses to reuse the multigrid setup across solves (`reuseSetup`, default on), and an OpenFOAM-style `scale_correction` of the coarse correction [#602](https://github.com/exasim-project/NeoN/pull/602)
- With `UmpirePool`, Ginkgo allocates device memory from NeoN's Umpire pool, so both share one pool (shared builds only) [#634](https://github.com/exasim-project/NeoN/pull/634)

### Misc
- Add a steady diffusion example in C++ and Python showcasing the basic workflow, enabled with `NeoN_BUILD_EXAMPLES` [#675](https://github.com/exasim-project/NeoN/pull/675)
- Added linearUpwind scheme [#548](https://github.com/exasim-project/NeoN/pull/548)
- Include RHS / explicit source assembly [#539](https://github.com/exasim-project/NeoN/pull/539)
- Build the distributed off-diagonal matrix with local row indices and widen non-local columns on the executor, removing host round-trips in the Ginkgo distributed matrix assembly
- Cache the Ginkgo distributed matrix across solves while the local value buffer is unchanged [#635](https://github.com/exasim-project/NeoN/pull/635)
- Remove stencilDataBase [#416](https://github.com/exasim-project/NeoN/pull/416)
- Added backward ddtScheme and scheme selection mechanism [#419](https://github.com/exasim-project/NeoN/pull/419)
- Support AssemblyType != ValueType for Vec3 fields [#536](https://github.com/exasim-project/NeoN/pull/536)
- Build shared libraries when `NeoN_WITH_UMPIRE=ON`, so that Ginkgo shares NeoN's Umpire pool [#672](https://github.com/exasim-project/NeoN/pull/672)
- Bump Kokkos to 5.0.2 [#476](https://github.com/exasim-project/NeoN/pull/476)
- Bump Ginkgo to 1.11  [#409](https://github.com/exasim-project/NeoN/pull/409)

## Fixes
- Apply the per-component implicit slip/symmetry diagonal (`diagCmpt`) in the fused div+Laplacian operator built by `optimize true`, as the un-fused Laplacian does: optimized momentum equations lost the normal damping of implicit `slip`/`symmetry` patches entirely, since the implicit mode leaves the boundary gradient zero [#692](https://github.com/exasim-project/NeoN/pull/692)
- Accept short-form stopping criteria (`{iteration: .., initial_residual_norm: ..}`) for Ginkgo's `solver::Ir`, which itself only parses the typed form; `parse()` translates them with Ginkgo's own mapping, so dictionary-mapped solvers (e.g. NeoFOAM's `smoothSolver`) can use Ir [#689](https://github.com/exasim-project/NeoN/pull/689)
- Report the L1-scaled initial and final residual of the `neon::l1ScaledResidual` criterion when a Ginkgo `configFile` names it: the scalar solves reported the unscaled L2 norm of the generic solve path instead (e.g. 9.0 instead of 1 for the first pressure solve from p = 0); the final residual is recomputed when another criterion of the config stops the solve between the L1 criterion's checks; convergence was not affected [#690](https://github.com/exasim-project/NeoN/pull/690)
- Fence around the device receive buffer of the GPU-aware halo exchange in `BoundaryData`: its asynchronous zero-fill could overwrite halo data that already arrived through `MPI_Irecv`, and `waitAll()` freed the buffers while the copy kernels still read them; multi-node GPU runs got corrupted processor-boundary values [#687](https://github.com/exasim-project/NeoN/pull/687)
- Take the normal derivative of the Gauss gradient's boundary correction from the patch value, deltaCoeffs*(value - cell value), as OpenFOAM's `fvPatchField::snGrad()` does, for every patch type: it used `refGrad` unless the BC fixes the value, which dropped the normal derivative on symmetry planes (implicit mode) and on the inflow faces of `inletOutlet`; through grad(U) this put a spurious explicit viscous stress next to such patches [#678](https://github.com/exasim-project/NeoN/pull/678)
- Relax every row of an equation with the system's sign, as `fvMatrix::relax()` does (D = max(|D|, sumOff), positive for an OpenFOAM-convention system): a row whose diagonal came out negative -- e.g. a bounded-convection cell with more outflow than inflow -- was relaxed as a negative one, i.e. a different equation [#678](https://github.com/exasim-project/NeoN/pull/678)
- Register fields in the database without deep copies: document validators take the `Dictionary` by reference, `VolumeField` and `SurfaceField` have move constructors, and documents are moved into the collection (a field was copied 14 times per registration, now at most twice from the caller's initializer list) [#680](https://github.com/exasim-project/NeoN/pull/680)
- Allow Ginkgo's `solver::Ir` in solver dictionaries: a nested Ir's `solver` sub-dictionary no longer crashes the parsing of the backend key, and a top-level Ir takes its inner solver from `preconditioner` [#683](https://github.com/exasim-project/NeoN/pull/683)
- Fix the Python `solve`, which raised a `TypeError` after every solve, and the `VolumeField` and `SurfaceField` constructors taking boundary conditions, which could not be called. Volume and surface boundaries now throw on an invalid patch id or an unknown or missing `type` instead of crashing, and fields and boundaries created from Python keep their mesh alive [#677](https://github.com/exasim-project/NeoN/pull/677)
- Fix citation metadata and publish releases on Zenodo automatically [#610](https://github.com/exasim-project/NeoN/pull/610)
- Fix an intermittent segfault in the MPI unit tests: the IO serialization thread called MPI concurrently with the main thread even when the library only provided `MPI_THREAD_SINGLE` [#602](https://github.com/exasim-project/NeoN/pull/602)
- Fix umpire/camp RPATH and macOS install names so wheels stay relocatable, and check relocatability on the unrepaired wheel in CI [#559](https://github.com/exasim-project/NeoN/pull/559)
- Fix distributed processor-face correctness: multi-patch (scotch) halo exchange, ddtFluxCorr proc-face correction, processor BC on coupled patches, and row-sorted non-local COO for correct CUDA distributed apply [#528](https://github.com/exasim-project/NeoN/pull/528)

# Version 0.2.0 (2025/12/03)
## Features
- Add basic logging functionality [#396](https://github.com/exasim-project/NeoN/pull/396)
- Improved support for assembling and solving expression of Field<Vec3>. [#370](https://github.com/exasim-project/NeoN/pull/370),[#374](https://github.com/exasim-project/NeoN/pull/374), [#379](https://github.com/exasim-project/NeoN/pull/379)
### Refactoring
- Vector split into an generic container class, Array, and the Vector class specialized for as a mathematical operations.  [#318](https://github.com/exasim-project/NeoN/pull/318)
- General refactor of span and spans to view and views.  [#311](https://github.com/exasim-project/NeoN/pull/311)
- View replaces std::span and Field uses view() rather than span() and returns a view [#298](https://github.com/exasim-project/NeoN/pull/298)
### Implicit Capabilities
- Implicit BCs and Laplacian operator [#262](https://github.com/exasim-project/NeoN/pull/262)
- Support for implicit operators in the DSL [#246](https://github.com/exasim-project/NeoN/pull/246)
### Linear Algebra Capabilities
- Adds a minimal implementation linear algebra functionality [#219](https://github.com/exasim-project/NeoN/pull/219)
- Add Ginkgo solver interface and config solver support [#250](https://github.com/exasim-project/NeoN/pull/250), [#272]
(https://github.com/exasim-project/NeoN/pull/272)
- Add Ginkgo SYCL support [#384](https://github.com/exasim-project/NeoN/pull/384)
### Misc
- Use current Ginkgo develop version [#362](https://github.com/exasim-project/NeoN/pull/362)
- Removed subscript operators from Field for improved safety. [#225](https://github.com/exasim-project/NeoN/pull/285)
- Templated Expression and Operator on ValueType [#268](https://github.com/exasim-project/NeoN/pull/268)
- Ability to solve poisson equation similar required in the PISO algorithm [#267](https://github.com/exasim-project/NeoN/pull/267)
- Add basic vectorField implementation  [#260](https://github.com/exasim-project/NeoN/pull/260)
- Add temporal operators inside expressions and the ability to solve linear system [#259 ](https://github.com/exasim-project/NeoN/pull/259)
- Add segmentedField to represent vector of vectors [#202](https://github.com/exasim-project/NeoN/pull/202)
- Add courant number calculation based on parallelFor [#224](https://github.com/exasim-project/NeoN/pull/224)
- Add license automation [#343](https://github.com/exasim-project/NeoN/pull/343)
## Fixes
# Version 0.1.0
- Improve build with MSVC and Clang on Windows [#163](https://github.com/exasim-project/NeoN/pull/163)
- Add document based database [#155](https://github.com/exasim-project/NeoN/pull/155)
- Implement a DSL interface [#121](https://github.com/exasim-project/NeoN/pull/121)
- Implement a basic DSL interface [#102](https://github.com/exasim-project/NeoN/pull/102)
- Faster project configuration [#179](https://github.com/exasim-project/NeoN/pull/179)
- Improved error handling and addition of tokenList and Input [#134](https://github.com/exasim-project/NeoN/pull/134)
- Disable span from temporary objects and simplification related to fields [#139](https://github.com/exasim-project/NeoN/pull/139)
- Added launch json to debug unit test in vscode [#135](https://github.com/exasim-project/NeoN/pull/135)
- Add a basic implementation of operators [#100](https://github.com/exasim-project/NeoN/pull/100)
- Changes executor meanings, the CPUExecutor was renamed to SerialExecutor and  the OMPExecutor was renamed to CPUExecutor. [PR #120](https://github.com/exasim-project/NeoN/pull/120)
- Minor cleanup of MPI operator names, added vector version of allReduce, and updates mpi and thread support operations. [PR #105](https://github.com/exasim-project/NeoN/pull/105)
- Implementation of surface BCs and improvements to volume BCs  [PR #104](https://github.com/exasim-project/NeoN/pull/104)
- Improvements to vector and dictionary; fix of the hanging issue with cuda  [PR #108](https://github.com/exasim-project/NeoN/pull/108)
- Field update: A number of operators and functions added, some bug fixes, and improved testing. [PR #34](https://github.com/exasim-project/NeoN/pull/34)
- Provide wrapper for Catch2 that handles tests running with MPI [#82](https://github.com/exasim-project/NeoN/pull/82)
- Added parallelFor and parallelReduce [#62](https://github.com/exasim-project/NeoN/pull/62)
- Add runtimeselectionFactory to simplify the usage of the runtime selection mechanism  [#95](https://github.com/exasim-project/NeoN/pull/95)
- Implementation of boundary conditions and finite volume fields [#74](https://github.com/exasim-project/NeoN/pull/74)
- Initial MPI support and infrastructure added, specifically focusing on not blocking communication [#79](https://github.com/exasim-project/NeoN/pull/79).
- Inject the boundaryconditionsstrategy with compile discovery into the boundary condition  [#83](https://github.com/exasim-project/NeoN/pull/83)
- Add compile time derived class discovery [#80](https://github.com/exasim-project/NeoN/pull/80)
- Basic introduction macros for console printouts to screen (Debug, Info, and Error), as well as assert checking and throwing [#63](https://github.com/exasim-project/NeoN/pull/63)
- Added boundaryField and domainField [#54](https://github.com/exasim-project/NeoN/pull/54)
- Basic implementation of an unstructuredMesh [#53](https://github.com/exasim-project/NeoN/pull/53)
- Enforce 80 characters limit [#59](https://github.com/exasim-project/NeoN/pull/59)
- Improved and documented the workflow with vscode [#58](https://github.com/exasim-project/NeoN/pull/58)
- Added dictionary class [#52](https://github.com/exasim-project/NeoN/pull/52)
- Applied changes proposed by clang-tidy [#57](https://github.com/exasim-project/NeoN/pull/57)
- Compiles with cuda support and gcc: Kokkos is now downloaded with CPM [#50](https://github.com/exasim-project/NeoN/pull/50)
- Use clang-tidy check to enforce consistent naming scheme [#46](https://github.com/exasim-project/NeoN/pull/46)
- Added equality operators for executors [#45](https://github.com/exasim-project/NeoN/pull/45)
- Added pre-commit hooks, see [PR #38](https://github.com/exasim-project/NeoN/pull/38)
- Added CPM package manager [PR #37](https://github.com/exasim-project/NeoN/pull/37)
- Corrected/streamlined includes for Field.hpp. [PR #33](https://github.com/exasim-project/NeoN/pull/33)
- Add basic field implementation, [PR #17](https://github.com/exasim-project/NeoN/pull/17), [PR #22](https://github.com/exasim-project/NeoN/pull/22)
- Check if Kokkos present or build it [PR #10](https://github.com/exasim-project/NeoN/pull/10)
- Build documentation via Sphinx and Doxygen [PR #11](https://github.com/exasim-project/NeoN/pull/11), [PR #22](https://github.com/exasim-project/NeoN/pull/22)
- Add basic cmake setup [PR #4](https://github.com/exasim-project/NeoN/pull/4), [PR #21](https://github.com/exasim-project/NeoN/pull/21)
