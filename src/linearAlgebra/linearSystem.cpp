// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/core/atomicView.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

// Kernels of the linear-system free functions.
// They live in a source file rather than the header because NEON_LAMBDA must not be used in
// headers, see the note at its definition in parallelAlgorithms.hpp.

namespace NeoN::la::kernels
{

template<typename MatrixValueType, typename RHSValueType>
void addBoundaryContributions(
    const Executor& exec,
    View<MatrixValueType> matrixValues,
    View<RHSValueType> rhs,
    const FaceToMatrixView& ma,
    View<const localIdx> boundaryCells,
    View<const MatrixValueType> boundaryValues,
    View<const RHSValueType> boundaryRhs
)
{
    const auto diag = atomicView(exec, matrixValues);
    const auto sum = atomicView(exec, rhs);
    parallelFor(
        exec,
        {0, boundaryValues.size()},
        NEON_LAMBDA(const localIdx facei) {
            const auto celli = boundaryCells[facei];
            diag[ma.diagIdx(celli)] += boundaryValues[facei];
            sum[celli] += boundaryRhs[facei];
        },
        "removeBoundaryContributions"
    );
}

template void addBoundaryContributions<
    scalar,
    scalar>(const Executor&, View<scalar>, View<scalar>, const FaceToMatrixView&, View<const localIdx>, View<const scalar>, View<const scalar>);
template void addBoundaryContributions<
    scalar,
    Vec3>(const Executor&, View<scalar>, View<Vec3>, const FaceToMatrixView&, View<const localIdx>, View<const scalar>, View<const Vec3>);
template void addBoundaryContributions<
    Vec3,
    Vec3>(const Executor&, View<Vec3>, View<Vec3>, const FaceToMatrixView&, View<const localIdx>, View<const Vec3>, View<const Vec3>);

} // namespace NeoN::la::kernels
