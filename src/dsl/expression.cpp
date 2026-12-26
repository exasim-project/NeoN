// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/dsl/expression.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

// Kernels of the dsl post-assembly functors and of the explicit source subtraction.
// They live in a source file rather than the header because NEON_LAMBDA must not be used in
// headers, see the note at its definition in parallelAlgorithms.hpp.

namespace NeoN::dsl::detail
{

template<typename ValueType>
void subtractVolumeScaledSource(
    const Executor& exec, View<ValueType> rhs, View<const ValueType> source, View<const scalar> vol
)
{
    parallelFor(
        exec,
        {0, static_cast<localIdx>(rhs.size())},
        NEON_LAMBDA(const localIdx i) { rhs[i] -= source[i] * vol[i]; },
        "subtractVolumeScaledSource"
    );
}

template<typename MatrixValueType, typename RHSValueType>
void setReferenceCell(
    const Executor& exec,
    View<MatrixValueType> matrixValues,
    View<RHSValueType> rhs,
    const la::FaceToMatrixView& ma,
    localIdx refCell,
    RHSValueType refValue
)
{
    parallelFor(
        exec,
        {refCell, refCell + 1},
        NEON_LAMBDA(const localIdx celli) {
            auto dIdx = ma.diagIdx(celli);
            auto diagVal = matrixValues[dIdx];
            rhs[celli] += diagVal * refValue;
            matrixValues[dIdx] += diagVal;
        },
        "SetReference"
    );
}

template<typename ValueType>
void applyFixedValueConstraints(
    const Executor& exec,
    View<const localIdx> rowOffs,
    View<const localIdx> colIdxs,
    View<ValueType> matrixValues,
    View<ValueType> rhs,
    View<const scalar> mask,
    View<const ValueType> vals,
    localIdx nCells
)
{
    parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx row) {
            const bool rowPinned = mask[row] != scalar(0);
            ValueType diagVal = zero<ValueType>();
            for (auto o = rowOffs[row]; o < rowOffs[row + 1]; ++o)
            {
                const auto col = colIdxs[o];
                if (col == row)
                {
                    diagVal = matrixValues[o];
                    continue;
                }
                if (rowPinned)
                {
                    // pinned cell's own row: decouple it entirely
                    matrixValues[o] = zero<ValueType>();
                }
                else if (mask[col] != scalar(0))
                {
                    // neighbour row coupling INTO a pinned cell: move the term to this row's
                    // source as a constant, then drop the coefficient (OF setValues column cut)
                    rhs[row] -= matrixValues[o] * vals[col];
                    matrixValues[o] = zero<ValueType>();
                }
            }
            if (rowPinned)
            {
                // row now reads A[c,c]*x_c = A[c,c]*value[c] => x_c = value[c]
                rhs[row] = diagVal * vals[row];
            }
        },
        "FixedValueConstraints"
    );
}

template<typename ValueType>
void zeroPinnedOffDiagonal(
    const Executor& exec,
    View<const localIdx> offRowIdxs,
    View<ValueType> offValues,
    View<const scalar> mask,
    localIdx nnz
)
{
    parallelFor(
        exec,
        {0, nnz},
        NEON_LAMBDA(const localIdx i) {
            if (mask[offRowIdxs[i]] != scalar(0)) offValues[i] = zero<ValueType>();
        },
        "FixedValueConstraints::offDiag"
    );
}

template void subtractVolumeScaledSource<
    scalar>(const Executor&, View<scalar>, View<const scalar>, View<const scalar>);
template void applyFixedValueConstraints<scalar>(
    const Executor&,
    View<const localIdx>,
    View<const localIdx>,
    View<scalar>,
    View<scalar>,
    View<const scalar>,
    View<const scalar>,
    localIdx
);
template void zeroPinnedOffDiagonal<scalar>(
    const Executor&, View<const localIdx>, View<scalar>, View<const scalar>, localIdx
);
template void
subtractVolumeScaledSource<Vec3>(const Executor&, View<Vec3>, View<const Vec3>, View<const scalar>);
template void applyFixedValueConstraints<Vec3>(
    const Executor&,
    View<const localIdx>,
    View<const localIdx>,
    View<Vec3>,
    View<Vec3>,
    View<const scalar>,
    View<const Vec3>,
    localIdx
);
template void zeroPinnedOffDiagonal<Vec3>(
    const Executor&, View<const localIdx>, View<Vec3>, View<const scalar>, localIdx
);
template void setReferenceCell<scalar, scalar>(
    const Executor&, View<scalar>, View<scalar>, const la::FaceToMatrixView&, localIdx, scalar
);
template void setReferenceCell<scalar, Vec3>(
    const Executor&, View<scalar>, View<Vec3>, const la::FaceToMatrixView&, localIdx, Vec3
);
template void setReferenceCell<Vec3, Vec3>(
    const Executor&, View<Vec3>, View<Vec3>, const la::FaceToMatrixView&, localIdx, Vec3
);

} // namespace NeoN::dsl::detail
