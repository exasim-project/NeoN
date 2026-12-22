---
name: review
description: Review a NeoN pull request, branch or diff for clean-room provenance - flags code, comments, commit messages and PR text that derive from or reference OpenFOAM (or other GPL) source, and asks for a literature citation instead. Use when reviewing any PR or change set in NeoN.
---

# NeoN review: clean-room provenance

NeoN is MIT licensed; OpenFOAM is GPL-3.0. Code copied, translated or paraphrased from GPL source
cannot be distributed under MIT. Every implementation must be clean room and, ideally, cite a paper.
The policy is in `CONTRIBUTING.md` and `doc/contributing.rst` ("Clean-Room Implementations").
Report findings; do not give legal advice.

## Scope

Review everything the change adds, not only code:

1. the diff: `git diff <base>...<head>` (`<base>` is usually `origin/develop`)
2. the commit messages: `git log --format='%h %an%n%B' <base>..<head>`
3. the PR title and description: `gh pr view <n> --json title,body`

## Search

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

## Classify each finding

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

## Citation

For each new numerical method, check that the Doxygen comment cites a paper, textbook or standard
reference (author, title, journal, year, DOI). If none is given, ask the author for one. Examples
for this code base: Sweby 1984 (doi:10.1137/0721062) for flux-limiter TVD regions, Darwish &
Moukalled 2003 (doi:10.1016/S0017-9310(02)00330-7) for TVD schemes on unstructured grids.
Never invent a reference: verify the DOI before suggesting it.

## Report

One line per finding: `file:line` (or commit hash), class (Block / Rewrite / OK-but-note), the
quoted text, and the requested change. Put Block findings first. If there are none, say so.
