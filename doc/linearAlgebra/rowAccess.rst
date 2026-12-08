.. SPDX-FileCopyrightText: 2026 NeoN authors
..
.. SPDX-License-Identifier: MIT

Row Access
==========

``la::RowAccess`` (``include/NeoN/linearAlgebra/rowAccess.hpp``) is a per-row
view of an assembled ``LinearSystem`` for use inside a kernel.  A row-wise
operation, such as under-relaxation, a diagonal-dominance check, ``H`` or
``rAU``, can be written as one fused kernel without knowledge of how NeoN
stores the system:

.. code-block:: cpp

    auto ra = la::rowAccess(ls);
    parallelFor(
        ls.exec(),
        {0, ra.nRows()},
        NEON_LAMBDA(const localIdx row) {
            scalar sumOff = 0;
            ra.forEachOffDiagonal(row, [&](const scalar a) { sumOff += Kokkos::abs(a); });
            ra.forEachRemote(row, [&](const scalar a) { sumOff += Kokkos::abs(a); });
            ra.forEachBoundary(row, [&](const scalar iC, bool coupled) { /* ... */ });
            ra.diagonal(row) = ...; // writable
        }
    );

``diagonal(row)``
    The diagonal as assembled, boundary contributions included.  It excludes the
    per-component corrections of implicit slip/symmetry patches of a vector
    field, which are kept in ``LinearSystem::diagCmpt()``: the effective
    diagonal of component ``c`` is ``diagonal(row) - diagCmpt()[row][c]``.

``forEachOffDiagonal(row, f)``
    Calls ``f(a_N)`` for each local off-diagonal coefficient of the row (CSR,
    diagonal excluded).

``forEachRemote(row, f)``
    Calls ``f(a_N)`` for each coefficient of the row to a cell on another
    process (``offDiagonalMatrix``).  Visits nothing in a serial run.

``forEachBoundary(row, f)``
    Calls ``f(iC, coupled)`` for each boundary face owned by the row.  ``iC`` is
    the face's contribution to ``diagonal(row)`` as assembled; for a system
    assembled with a positive diagonal (OpenFOAM's sign) it is OpenFOAM's
    ``internalCoeffs`` of the face.  ``coupled`` is ``false`` for a physical
    boundary face and ``true`` for a processor face.

``RowAccess`` holds views into the system, so the system must outlive it.  It
hides that ``boundaryMatrix`` stores the negated diagonal contribution laid out
``[physical | processor]``, and that ``boundaryMatrix`` and
``offDiagonalMatrix`` are COO with unsorted rows: their entries are grouped by
row once per sparsity pattern (``CooSparsityPattern::rowPerm``).

Under-relaxation (``fvMatrix::relax``) is not part of NeoN; NeoFOAM implements
it on top of ``RowAccess``.
