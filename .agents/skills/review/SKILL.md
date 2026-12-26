---
name: review
description: Review a NeoN pull request, branch or diff for clean-room provenance (code, comments, commit messages and PR text that derive from or reference OpenFOAM or other GPL source; asks for a literature citation instead) for DRY, concise code (duplicated logic, existing helpers not reused, needless verbosity) and for isolation of third-party components (MPI, Kokkos, Ginkgo, PETSc, SUNDIALS, ...) behind NeoN wrappers. Use when reviewing any PR or change set in NeoN.
---

# NeoN review: clean-room provenance, DRY and concise code, third-party isolation

A review covers three checks: clean-room provenance, DRY and concise code, and isolation of
third-party components. Report all three.

## Scope

Review everything the change adds, not only code:

1. the diff: `git diff <base>...<head>` (`<base>` is usually `origin/develop`)
2. the commit messages: `git log --format='%h %an%n%B' <base>..<head>`
3. the PR title and description: `gh pr view <n> --json title,body`

## Clean-room provenance

NeoN is MIT licensed; OpenFOAM is GPL-3.0. Code copied, translated or paraphrased from GPL source
cannot be distributed under MIT. Every implementation must be clean room and, ideally, cite a paper.
The policy is in `CONTRIBUTING.md` and `doc/contributing.rst` ("Clean-Room Implementations").
Report findings; do not give legal advice.

### Search

Run on the added lines and on the messages:

```bash
git diff <base>...<head> | grep -nE '^\+' | grep -inE \
  'openfoam|\bOF\b|\bfoam\b|\.[CH]\b|\.[CH]:[0-9]|VSMALL|Ptr_\b|::(correction|limiter|weights|relax|setValuesFromList|snGrad)\b|mirror|port(ed)? (from|of)|re-?implement|translat|verbatim|as upstream|upstream exactly'
git log --format='%h %an%n%B' <base>..<head> | grep -inE \
  'openfoam|\bOF\b|\.[CH]\b|\.[CH]:[0-9]|source|line[s]? [0-9]|mirror|port|re-?implement|verbatim'
```

The patterns only find candidates. Read each hit in context, and also read new numerical kernels
(interpolation, limiters, operators, solvers, boundary conditions) in full even without a hit:
variable names and code structure identical to OpenFOAM's (e.g. `sfCorrs`, `maxCorrs`) are a
signal on their own.

### Classify each finding

**Block - derived from source.** The text states or shows that the code was written from
GPL source:
- cites a source file or line numbers (`linearUpwindV.C:90-125`, `GAMGSolverScale.C`, `PCG.C`)
- "reimplement / port / translate / mirror OpenFOAM's X", "mirrors upstream exactly",
  "inspired by <URL to GPL source file>"
- describes internal control flow of a GPL function step by step, or reuses its local variable
  names or internal constants (`VSMALL`, `faceFluxCorrectionPtr_` "analogue")

Ask for: removal of the derived code or a clean-room rewrite by someone who has not read that
source, from a paper or a written mathematical specification. A commit message already on
`develop` cannot be changed without rewriting history; flag it for the maintainers instead.

**Rewrite - references source internals.** The code may be independent, but the comment explains
it through OpenFOAM internals (`OpenFOAM's (Cf - C) & gradVf`, `gaussGrad::correctBoundaryConditions`,
`fvMatrix::relax`). Ask for the formula itself plus a literature reference, e.g.

- before: `// OpenFOAM's linearUpwindV limiter of one face correction.`
- after: `// Directional limiter of the face correction: c -> 0 if c.m < 0, c (c.m)/|c|^2 if |c|^2 > c.m, with m the jump to the central-differencing face value. Ref: <paper>.`

**OK - interoperability or black-box.**
- user-facing names: scheme names (`linearUpwindV`), boundary condition names (`inletOutlet`),
  dictionary keywords (`mergeLevels`)
- results compared by running OpenFOAM: "agrees with OpenFOAM's linearUpwindV to 1e-12 on <case>"
- published user documentation (user guide, release notes), cited as such

### Citation

For each new numerical method, check that the Doxygen comment cites a paper, textbook or standard
reference (author, title, journal, year, DOI). If none is given, ask the author for one. Examples
for this code base: Sweby 1984 (doi:10.1137/0721062) for flux-limiter TVD regions, Darwish &
Moukalled 2003 (doi:10.1016/S0017-9310(02)00330-7) for TVD schemes on unstructured grids.
Never invent a reference: verify the DOI before suggesting it.

## DRY and concise

Read the added code against what already exists. Search before claiming something is new:
`git grep -n '<name or distinctive expression>' origin/develop -- include src`.

Flag:
- **Duplicated logic.** The same computation in two places of the diff, or a copy of code that
  already exists in NeoN (e.g. a second Gauss-Green face loop, limiter or TVD ratio, or a second
  scheme-coefficient reader). Ask for one shared function, functor or template.
- **Existing helpers not used.** Hand-written versions of what NeoN provides: `views(...)`,
  `copyToHosts(...)`, `zero<T>()`, `faceGradTensor`, the cached stencils in `mesh.stencilDB()`,
  `atomicOps` instead of raw atomics, the `NeoN::` wrappers of `deviceFunctions.hpp` instead of
  `Kokkos::`, `NN_FOR_ALL_*` for explicit instantiations.
- **Near-identical overloads or branches** (scalar/Vec3/Tensor, owner/neighbour, internal/boundary)
  that differ only in a type or a sign. Ask for a template, a functor parameter or a sign factor.
- **Dead or leftover code.** Unused functions, variables, includes or parameters, commented-out
  code, helpers the change made obsolete (e.g. an atomic helper no kernel calls any more).
- **Needless verbosity.** Long-hand loops where an existing algorithm fits, temporaries used once,
  redundant casts, conditions that restate the type system, comments that repeat the code instead
  of stating the why, and tests that repeat a setup a shared fixture or helper already provides.
- **Tests and CHANGELOG.** A new test that copies an existing one with small changes should be a
  `GENERATE` or a section; one CHANGELOG entry per change, linked to the PR.

Do not flag duplication that keeps a kernel readable or that a shared helper would make slower on
the device (e.g. a branch inside a hot loop); say why it is acceptable instead.

For each finding name both places (`file:line` and the existing code it duplicates) and the
concrete change, e.g. "use `faceGradTensor(sf, u)` from `gaussGreenGrad.cpp:267` instead of the
inline double loop".

## Third-party isolation

Every third-party component (MPI, Kokkos, Ginkgo, PETSc, SUNDIALS, Umpire, ADIOS2, spdlog, ...)
is isolated behind a NeoN wrapper, so that disabling or replacing it touches only its wrapper
layer and as little core and library code as possible. Flag:

- **Direct use outside the wrapper layer.** Kokkos belongs in the executors, memory,
  `parallelAlgorithms.hpp`, `atomics.hpp` and `deviceFunctions.hpp`; MPI in `core/mpi/` and the
  communication layer (`distributed/`, `mesh/unstructured/communicator.hpp`); Ginkgo and PETSc in
  the `linearAlgebra` backends; SUNDIALS in `timeIntegration/sundials.hpp`. A `Kokkos::`, `MPI_*`,
  `gko::` or `Petsc*` call, type or header in an operator, field, scheme or DSL file is a finding:
  ask for a NeoN wrapper, or for adding the missing function to the existing one.
- **Third-party types in NeoN interfaces.** Public signatures and members should take NeoN types
  (`Executor`, `View`, `mpi::ReduceOp`, ...), not `MPI_Comm`, `Kokkos::View` or `gko::` types,
  unless the header itself is the wrapper.
- **Build-option guards at call sites.** `#ifdef NF_WITH_MPI_SUPPORT` (or another `NeoN_WITH_*`
  guard) in core or library code means the wrapper is missing: the wrapper should be declared in
  every build and be a no-op or fallback when the component is off, so the caller compiles
  unchanged (e.g. `mpi::allReduce(value, op)`). Guards belong inside the wrapper.
- **New dependencies.** A new third-party library comes with its own wrapper and a CMake option,
  and NeoN builds and its tests pass with the option off.

Search the added lines:

```bash
git diff <base>...<head> -- include src | grep -nE '^\+' | grep -nE \
  'Kokkos::|KOKKOS_|MPI_|<mpi\.h>|gko::|Petsc|PETSC|SUNDIALS|N_Vector|umpire::|adios2::|spdlog::|#if(def)? *(NF|NeoN)_WITH'
```

Ignore hits inside the wrapper layers listed above. For each finding name the file and line, the
third-party symbol and the wrapper to use or extend.

## Report

Three parts, provenance first. Provenance: one line per finding with `file:line` (or commit hash),
class (Block / Rewrite / OK-but-note), the quoted text and the requested change; Block findings
first. DRY and concise: one line per finding with both places and the concrete change.
Third-party isolation: one line per finding with `file:line`, the third-party symbol and the
wrapper to use or extend. If a part has no findings, say so.
