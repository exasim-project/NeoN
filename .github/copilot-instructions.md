# Copilot instructions for NeoN

## Reviewing pull requests

Review every pull request with the review skill in
[`.agents/skills/review/SKILL.md`](../.agents/skills/review/SKILL.md); the rules are in
`CONTRIBUTING.md` ("Clean-room implementations"). The key points:

- NeoN is MIT licensed; OpenFOAM is GPL-3.0. Flag any code, comment, commit message or PR
  description that states or suggests the code was copied, translated or paraphrased from
  OpenFOAM or other GPL source: citations of source files or line numbers (e.g.
  `linearUpwindV.C:90-125`), "reimplemented / ported / mirrors OpenFOAM's ...", references to
  internal classes, functions, members or constants (`fvMatrix::setValuesFromList`,
  `faceFluxCorrectionPtr_`, `VSMALL`), or local variable names and control flow identical to
  OpenFOAM's.
- Comments that explain NeoN code through OpenFOAM internals should be rewritten to state the
  formula and cite a paper or textbook.
- New numerical methods should cite a reference (author, title, journal, year, DOI) in their
  Doxygen comment. Never suggest a reference you cannot verify.
- Fine: user-facing names needed for interoperability (scheme names such as `linearUpwindV`,
  boundary condition names, dictionary keywords) and black-box comparisons of results with
  OpenFOAM.

Classify each finding as Block (derived from source), Rewrite (references source internals) or
OK, as described in the skill.

## DRY and concise code

Also review every pull request for duplicated and verbose code (section "DRY and concise" of the
skill): flag logic duplicated within the diff or copied from existing NeoN code, hand-written
versions of existing helpers (`views`, `zero<T>()`, `faceGradTensor`, cached stencils,
`atomicOps`, the `deviceFunctions.hpp` wrappers), near-identical overloads or branches that differ
only in a type or sign, dead or leftover code, and needless verbosity. Name both places and the
concrete change. Do not flag duplication that keeps a hot device kernel fast or readable.

## Third-party isolation

Every third-party component (MPI, Kokkos, Ginkgo, PETSc, SUNDIALS, ...) is isolated behind a NeoN
wrapper (section "Third-party isolation" of the skill), so disabling or replacing it touches as
little core and library code as possible. Flag `Kokkos::`, `MPI_*`, `gko::` or PETSc symbols,
third-party types in NeoN interfaces, and `#ifdef NF_WITH_*` guards outside the wrapper layers;
ask for a wrapper that is declared in every build and a no-op or fallback when the component is
off.

## Interface changes and consumers

Flag interface-breaking changes (section "Interface changes and consumers" of the skill): removed,
renamed or re-signed public symbols under `include/NeoN` or in the Python bindings, behaviour
changes behind an unchanged signature (container size or layout, face or cell ordering, sign
conventions, what a call invalidates, defaults), and removed runtime-selection names or
dictionary keywords. For each, name the change the consumers need, NeoFOAM-cpp for the C++ API
and NeoFOAM for the Python bindings, with the affected `file:line` there, and ask for a migration
note, a CHANGELOG entry and a linked companion PR in the consumer.

## Code conventions

- Inside kernels use the wrappers from `include/NeoN/core/deviceFunctions.hpp` (`NeoN::min`,
  `NeoN::sqrt`, the reducers, ...) instead of `Kokkos::`, and `atomicOps` for concurrent updates
  of the same element.
- Do not use `NEON_LAMBDA` or `KOKKOS_LAMBDA` in headers.
