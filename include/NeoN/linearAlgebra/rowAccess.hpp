// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "NeoN/core/view.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/linearAlgebra/faceToMatrixAddress.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

namespace NeoN::la
{

/* @brief Per-row view of an assembled LinearSystem, for use inside a kernel.
 *
 * Gives a row's diagonal, its local off-diagonal coefficients, its coefficients to other
 * processes and its boundary faces without the caller knowing the storage layout, so a row-wise
 * operation (relaxation, a dominance check, H, rAU, ...) can be written as one fused kernel.
 * Create it with rowAccess(ls); it holds views into ls, so ls must outlive it. All accessors are
 * device functions and visit a row's entries in a fixed order.
 * A Vec3 system with implicit slip/symmetry patches keeps their direction-dependent diagonal per
 * component in LinearSystem::diagCmpt(), as one scalar diagonal cannot hold it; RowAccess does not
 * fold it in (see diagonal()).
 *
 * @tparam MatrixValueType The value type of the matrix coefficients.
 */
template<typename MatrixValueType>
struct RowAccess
{
    //! @brief The number of rows (local cells).
    NEON_INLINE_FUNCTION localIdx nRows() const
    {
        return static_cast<localIdx>(ma.rowOffs.size()) - 1;
    }

    //! @brief The diagonal of a row as assembled, boundary contributions included. Writable.
    //! Excludes the per-component corrections of implicit slip/symmetry patches, which live in
    //! LinearSystem::diagCmpt(): the effective diagonal of component c is
    //! diagonal(row) - diagCmpt()[row][c].
    NEON_INLINE_FUNCTION MatrixValueType& diagonal(localIdx row) const
    {
        return values[ma.diagIdx(row)];
    }

    //! @brief Calls f(a_N) for each local off-diagonal coefficient of a row (CSR, without the
    //! diagonal).
    template<typename F>
    NEON_INLINE_FUNCTION void forEachOffDiagonal(localIdx row, F&& f) const
    {
        const localIdx diagIdx = ma.diagIdx(row);
        for (localIdx idx = ma.rowOffs[row]; idx < ma.rowOffs[row + 1]; ++idx)
        {
            if (idx != diagIdx) f(static_cast<const MatrixValueType&>(values[idx]));
        }
    }

    //! @brief Calls f(a_N) for each coefficient of a row to a cell on another process
    //! (offDiagonalMatrix). Visits nothing in a serial run.
    template<typename F>
    NEON_INLINE_FUNCTION void forEachRemote(localIdx row, F&& f) const
    {
        if (row + 1 >= static_cast<localIdx>(remoteOffs.size())) return;
        for (localIdx k = remoteOffs[row]; k < remoteOffs[row + 1]; ++k)
        {
            f(remoteValues[remotePerm[k]]);
        }
    }

    /* @brief Calls f(iC, coupled) for each boundary face owned by the row.
     *
     * iC is the face's contribution to diagonal(row) as assembled (boundaryMatrix stores it
     * negated; this returns it un-negated). For a system assembled with OpenFOAM's sign (positive
     * diagonal) iC is OpenFOAM's internalCoeffs of the face; for a system assembled with the
     * opposite overall sign it is -internalCoeffs, and the caller applies the sign.
     * coupled is false for a physical boundary face and true for a processor face.
     */
    template<typename F>
    NEON_INLINE_FUNCTION void forEachBoundary(localIdx row, F&& f) const
    {
        if (row + 1 >= static_cast<localIdx>(boundaryOffs.size())) return;
        for (localIdx k = boundaryOffs[row]; k < boundaryOffs[row + 1]; ++k)
        {
            const localIdx face = boundaryPerm[k];
            f(zero<MatrixValueType>() - boundaryValues[face], face >= nPhysicalBoundaryFaces);
        }
    }

    FaceToMatrixView ma;
    View<MatrixValueType> values;

    View<const MatrixValueType> remoteValues;
    View<const localIdx> remoteOffs;
    View<const localIdx> remotePerm;

    View<const MatrixValueType> boundaryValues;
    View<const localIdx> boundaryOffs;
    View<const localIdx> boundaryPerm;
    localIdx nPhysicalBoundaryFaces;
};

/* @brief Creates the RowAccess of an assembled LinearSystem.
 *
 * Expects the layout createEmptyLinearSystem builds: boundaryMatrix holds one entry per boundary
 * face laid out [physical | processor], and offDiagonalMatrix one entry per processor face, so the
 * number of physical faces is the difference of the two.
 */
template<
    typename MatrixValueType,
    typename RHSValueType,
    typename SystemMatrixType,
    typename BoundaryMatrixType>
RowAccess<MatrixValueType>
rowAccess(LinearSystem<MatrixValueType, RHSValueType, SystemMatrixType, BoundaryMatrixType>& ls)
{
    static_assert(
        std::is_same_v<typename SystemMatrixType::MatrixSparsityType::SparsityIndexType, localIdx>
            && std::is_same_v<
                typename BoundaryMatrixType::MatrixSparsityType::SparsityIndexType,
                localIdx>,
        "RowAccess requires localIdx indices"
    );
    const auto& bnd = ls.boundaryMatrix();
    const auto& remote = ls.offDiagonalMatrix();
    NF_ASSERT(
        bnd.nNonZeros() >= remote.nNonZeros(),
        "rowAccess: boundaryMatrix must hold an entry per processor face"
    );
    return RowAccess<MatrixValueType> {
        ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view()),
        ls.matrix().values().view(),
        remote.values().view(),
        remote.sparsity()->rowOffs().view(),
        remote.sparsity()->rowPerm().view(),
        bnd.values().view(),
        bnd.sparsity()->rowOffs().view(),
        bnd.sparsity()->rowPerm().view(),
        bnd.nNonZeros() - remote.nNonZeros()
    };
}

} // namespace NeoN::la
