// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/dsl/solver.hpp"
#include "NeoN/core/atomicOps.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

// Kernels of the equation and field relaxation.
// They live in a source file rather than the header because NEON_LAMBDA must not be used in
// headers, see the note at its definition in parallelAlgorithms.hpp.

namespace NeoN::dsl::detail
{

namespace
{
// Positive part of value times sign, per component.
NEON_INLINE_FUNCTION scalar signedPositivePart(const scalar value, const scalar sign)
{
    return Kokkos::max(value * sign, scalar(0));
}

NEON_INLINE_FUNCTION Vec3 signedPositivePart(const Vec3& value, const Vec3& sign)
{
    return Vec3(
        Kokkos::max(value[0] * sign[0], scalar(0)),
        Kokkos::max(value[1] * sign[1], scalar(0)),
        Kokkos::max(value[2] * sign[2], scalar(0))
    );
}

// Componentwise product.
NEON_INLINE_FUNCTION scalar componentMultiply(const scalar lhs, const scalar rhs)
{
    return lhs * rhs;
}

NEON_INLINE_FUNCTION Vec3 componentMultiply(const Vec3& lhs, const Vec3& rhs)
{
    return Vec3(lhs[0] * rhs[0], lhs[1] * rhs[1], lhs[2] * rhs[2]);
}

// Atomic add, component by component for a Vec3.
NEON_INLINE_FUNCTION void atomicAddValue(scalar* dest, const scalar value)
{
    Kokkos::atomic_add(dest, value);
}

NEON_INLINE_FUNCTION void atomicAddValue(Vec3* dest, const Vec3& value)
{
    Kokkos::atomic_add(&(*dest)[0], value[0]);
    Kokkos::atomic_add(&(*dest)[1], value[1]);
    Kokkos::atomic_add(&(*dest)[2], value[2]);
}

// Sum of the components.
NEON_INLINE_FUNCTION scalar componentSum(const scalar value) { return value; }

NEON_INLINE_FUNCTION scalar componentSum(const Vec3& value)
{
    return value[0] + value[1] + value[2];
}
} // namespace

scalar sumDiagonal(
    const Executor& exec, View<const scalar> values, const la::FaceToMatrixView& ma, localIdx nCells
)
{
    scalar sumDiag = 0;
    parallelReduce(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli, scalar& sum) { sum += values[ma.diagIdx(celli)]; },
        sumDiag
    );
    return sumDiag;
}

scalar sumDiagonal(
    const Executor& exec,
    View<const Vec3> values,
    const la::FaceToMatrixView& ma,
    localIdx nCells,
    int cmpt
)
{
    scalar sumDiag = 0;
    parallelReduce(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli, scalar& sum) { sum += values[ma.diagIdx(celli)][cmpt]; },
        sumDiag
    );
    return sumDiag;
}

template<typename MatrixValueType>
void sumOffProcMagnitudes(
    const Executor& exec,
    View<MatrixValueType> sumOffProc,
    View<const localIdx> offRowIdxs,
    View<const MatrixValueType> offValues,
    localIdx nOffDiag
)
{
    const auto atomic = atomicOps(exec);
    parallelFor(
        exec,
        {0, nOffDiag},
        NEON_LAMBDA(const localIdx i) {
            atomic(sumOffProc[offRowIdxs[i]]) += componentMag(offValues[i]);
        },
        "applyMatrixRelaxation::sumOffProc"
    );
}

template<typename MatrixValueType, typename RHSValueType>
void relaxDiagonal(
    const Executor& exec,
    View<MatrixValueType> matrixValues,
    View<RHSValueType> rhs,
    const la::FaceToMatrixView& ma,
    View<const localIdx> rowOffs,
    View<const localIdx> colIdxs,
    View<const RHSValueType> field,
    View<const MatrixValueType> sumOffProcV,
    localIdx nOffDiag,
    localIdx nCells,
    scalar invAlpha,
    MatrixValueType convention,
    View<const MatrixValueType> negBoundaryV,
    bool hasNegBoundary
)
{
    parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) {
            // Off-diagonal magnitude sum — cell-based CSR row gather, NO atomics (perf lever).
            auto sumOff = zero<MatrixValueType>();
            for (localIdx idx = rowOffs[celli]; idx < rowOffs[celli + 1]; ++idx)
            {
                if (colIdxs[idx] != celli)
                {
                    sumOff = sumOff + componentMag(matrixValues[idx]);
                }
            }
            if (nOffDiag > 0)
            {
                sumOff = sumOff + sumOffProcV[celli];
            }
            const auto diagIdx = ma.diagIdx(celli);
            const auto dAug = matrixValues[diagIdx]; // augmented, boundary-baked
            // boundary coefficients count with their magnitude (negBoundaryV, see the caller)
            const auto dMag =
                hasNegBoundary
                    ? componentMag(componentMultiply(dAug, convention) + negBoundaryV[celli])
                    : componentMag(dAug);
            const auto dDom = componentMax(dMag, sumOff); // dominance clamp
            // scale whole augmented diag by 1/alpha
            const auto dRelaxed = componentCopySign(dDom * invAlpha, convention);
            matrixValues[diagIdx] = dRelaxed;
            rhs[celli] = rhs[celli] + (dRelaxed - dAug) * field[celli]; // source corr
        },
        "applyMatrixRelaxation"
    );
}

template<typename MatrixValueType>
bool hasNegativeBoundaryCoeffs(
    const Executor& exec,
    View<const MatrixValueType> boundaryValues,
    localIdx nBoundaryFaces,
    MatrixValueType convention
)
{
    scalar nNegative = 0;
    parallelReduce(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi, scalar& sum) {
            if (componentSum(signedPositivePart(boundaryValues[bfi], convention)) > 0)
            {
                sum += 1;
            }
        },
        nNegative
    );
    return nNegative > 0;
}

template<typename MatrixValueType>
void sumBoundaryMagnitudeExcess(
    const Executor& exec,
    View<MatrixValueType> negBoundary,
    View<const MatrixValueType> boundaryValues,
    View<const localIdx> boundaryCells,
    localIdx nBoundaryFaces,
    MatrixValueType convention
)
{
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            const auto extra = scalar(2) * signedPositivePart(boundaryValues[bfi], convention);
            if (componentSum(extra) > 0)
            {
                atomicAddValue(&negBoundary[boundaryCells[bfi]], extra);
            }
        },
        "applyMatrixRelaxationBoundaryMagnitude"
    );
}

void relaxDiagonalTransform(
    const Executor& exec,
    View<scalar> matrixValues,
    View<Vec3> rhs,
    const la::FaceToMatrixView& ma,
    View<const localIdx> rowOffs,
    View<const localIdx> colIdxs,
    View<const Vec3> field,
    View<const scalar> sumOffProcV,
    localIdx nOffDiag,
    localIdx nCells,
    scalar invAlpha,
    scalar convention,
    View<const Vec3> boundsV,
    View<const scalar> negBoundaryV,
    bool hasNegBoundary
)
{
    parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) {
            // couplings across processor faces count too
            scalar sumOff = nOffDiag > 0 ? sumOffProcV[celli] : scalar(0);
            for (localIdx idx = rowOffs[celli]; idx < rowOffs[celli + 1]; ++idx)
            {
                if (colIdxs[idx] != celli)
                {
                    sumOff += Kokkos::abs(matrixValues[idx]);
                }
            }
            const auto diagIdx = ma.diagIdx(celli);
            const scalar dAug = matrixValues[diagIdx];
            const scalar dMag = hasNegBoundary
                                  ? Kokkos::abs(convention * dAug + negBoundaryV[celli])
                                  : Kokkos::abs(dAug);
            const scalar dDom = Kokkos::max(dMag + boundsV[celli][0], sumOff);
            const scalar dRelaxed = convention * (dDom * invAlpha - boundsV[celli][1]);
            matrixValues[diagIdx] = dRelaxed;
            rhs[celli] = rhs[celli] + (dRelaxed - dAug) * field[celli];
        },
        "applyMatrixRelaxationTransform"
    );
}

template<typename ValueType>
void relaxField(
    const Executor& exec, View<ValueType> current, View<const ValueType> prev, scalar alpha
)
{
    parallelFor(
        exec,
        {0, static_cast<localIdx>(current.size())},
        NEON_LAMBDA(const localIdx celli) {
            current[celli] = prev[celli] + alpha * (current[celli] - prev[celli]);
        },
        "applyFieldRelaxation"
    );
}

template bool
hasNegativeBoundaryCoeffs<scalar>(const Executor&, View<const scalar>, localIdx, scalar);
template bool hasNegativeBoundaryCoeffs<Vec3>(const Executor&, View<const Vec3>, localIdx, Vec3);
template void sumBoundaryMagnitudeExcess<scalar>(
    const Executor&, View<scalar>, View<const scalar>, View<const localIdx>, localIdx, scalar
);
template void sumBoundaryMagnitudeExcess<Vec3>(
    const Executor&, View<Vec3>, View<const Vec3>, View<const localIdx>, localIdx, Vec3
);
template void sumOffProcMagnitudes<scalar>(
    const Executor&, View<scalar>, View<const localIdx>, View<const scalar>, localIdx
);
template void relaxField<scalar>(const Executor&, View<scalar>, View<const scalar>, scalar);
template void sumOffProcMagnitudes<Vec3>(
    const Executor&, View<Vec3>, View<const localIdx>, View<const Vec3>, localIdx
);
template void relaxField<Vec3>(const Executor&, View<Vec3>, View<const Vec3>, scalar);
template void relaxDiagonal<scalar, scalar>(
    const Executor&,
    View<scalar>,
    View<scalar>,
    const la::FaceToMatrixView&,
    View<const localIdx>,
    View<const localIdx>,
    View<const scalar>,
    View<const scalar>,
    localIdx,
    localIdx,
    scalar,
    scalar,
    View<const scalar>,
    bool
);
template void relaxDiagonal<scalar, Vec3>(
    const Executor&,
    View<scalar>,
    View<Vec3>,
    const la::FaceToMatrixView&,
    View<const localIdx>,
    View<const localIdx>,
    View<const Vec3>,
    View<const scalar>,
    localIdx,
    localIdx,
    scalar,
    scalar,
    View<const scalar>,
    bool
);
template void relaxDiagonal<Vec3, Vec3>(
    const Executor&,
    View<Vec3>,
    View<Vec3>,
    const la::FaceToMatrixView&,
    View<const localIdx>,
    View<const localIdx>,
    View<const Vec3>,
    View<const Vec3>,
    localIdx,
    localIdx,
    scalar,
    Vec3,
    View<const Vec3>,
    bool
);

} // namespace NeoN::dsl::detail
