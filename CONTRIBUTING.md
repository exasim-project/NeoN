# Contributing to NeoN

Contributions are highly welcome. The full contributing guide (code style, pull request workflow,
labels, building the documentation) is at
<https://exasim-project.com/NeoN/latest/contributing.html>. All participants are expected to follow
the [Code of Conduct](CODE_OF_CONDUCT.md).

## Clean-room implementations

NeoN is MIT licensed. Many of its algorithms also exist in GPL-licensed codes, most notably
OpenFOAM (GPL-3.0). Code copied, translated or paraphrased from GPL source is a derivative work and
cannot be distributed under the MIT license, so every implementation in NeoN must be clean room:

- **Do not implement from GPL source.** Do not read, copy, translate or paraphrase OpenFOAM (or
  other GPL) source code while implementing a feature. If you have studied the OpenFOAM
  implementation of a feature, write down the mathematics as a specification and let someone else
  implement it.
- **Implement from the literature.** Base the implementation on papers, textbooks or published user
  documentation, and cite the reference in the Doxygen comment, e.g.
  `Sweby, SIAM Journal on Numerical Analysis 21(5), 1984, doi:10.1137/0721062`. Write the formula in the comment
  instead of pointing to another code.
- **Do not reference GPL source internals.** Code, comments, commit messages and PR descriptions
  must not cite OpenFOAM source files or line numbers (`linearUpwindV.C:90-125`), internal classes,
  functions or members (`fvMatrix::setValuesFromList`, `faceFluxCorrectionPtr_`), or internal
  constants (`VSMALL`), and must not reuse OpenFOAM's local variable names. Phrases such as
  "mirrors OpenFOAM's ...", "as OpenFOAM's X does", "ported from" or "reimplemented from" describe a
  derivation from source and are not accepted.
- **What is fine.** User-facing names needed for interoperability (scheme names such as
  `linearUpwindV`, boundary condition names, dictionary keywords), and black-box statements such as
  "the results agree with OpenFOAM's `linearUpwindV` scheme to 1e-12 on the case in `test/...`",
  obtained by running OpenFOAM, not by reading its source.

Reviewers check every PR against these rules, see [the review skill](.agents/skills/review/SKILL.md); GitHub Copilot code review is pointed to it through [`.github/copilot-instructions.md`](.github/copilot-instructions.md).
This section describes project policy; it is not legal advice.
