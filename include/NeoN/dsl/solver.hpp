// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <memory>
#include <utility>
#include <concepts>
#include <optional>

#include "NeoN/fields/field.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/logging.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/dsl/expression.hpp"
#include "NeoN/dsl/optimizer.hpp"
#include "NeoN/timeIntegration/timeIntegration.hpp"

#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/core/mpi/operators.hpp"
#endif


namespace NeoN::dsl
{

namespace detail
{
template<typename VectorType, typename IndexType>
la::SolverStats iterativeSolveImpl(
    Expression<typename VectorType::ElementType>& exp,
    la::LinearSystem<typename VectorType::ElementType>& ls,
    VectorType& solution,
    scalar t,
    scalar dt,
    const Dictionary& fvSchemes,
    const Dictionary& fvSolution,
    std::vector<const PostAssemblyBase<typename VectorType::ElementType, IndexType>*> ps = {}
)
{
    auto optExp = optimize(exp);
    optExp.read(fvSchemes);
    optExp.assemble(t, dt, ls, ps);

    // TODO move that to expression explicit operation or
    // into functor ?
    // subtract the explicit source term from the rhs
    auto expTmp = optExp.explicitOperation(solution.mesh().nCells());
    auto [vol, expSource, rhs] = views(solution.mesh().cellVolumes(), expTmp, ls.rhs());
    parallelFor(
        solution.exec(),
        {0, rhs.size()},
        NEON_LAMBDA(const localIdx i) { rhs[i] -= expSource[i] * vol[i]; }
    );

    auto solver = la::Solver(solution.exec(), fvSolution);
    fence(solution.exec());

    // Do some sanity checks before trying to solve
    NF_ASSERT(ls.exec() == solution.exec(), "Executors are not the same");
    return solver.solve(ls, solution.internalVector());
}

template<typename VectorType, typename IndexType>
la::SolverStats iterativeSolveImpl(
    Expression<typename VectorType::ElementType>& exp,
    VectorType& solution,
    scalar t,
    scalar dt,
    const Dictionary& fvSolution,
    std::vector<const PostAssemblyBase<typename VectorType::ElementType, IndexType>*> ps = {}
)
{
    auto ls = exp.assemble(solution.mesh(), t, dt, ps);

    auto solver = la::Solver(solution.exec(), fvSolution);
    fence(solution.exec());
    return solver.solve(ls, solution.internalVector());
}
}

/* @brief solve an expression
 *
 * @param exp - Expression which is to be solved/updated.
 * @param solution - Solution field, where the solution will be 'written to'.
 * @param t - the time at the start of the time step.
 * @param dt - time step for the temporal integration
 * @param fvSchemes - Dictionary containing spatial operator and time  integration properties
 * @param fvSolution - Dictionary containing linear solver properties
 * @param p - A chainable functor that performs manipulations on the assembled system
 */
template<typename VectorType, typename IndexType>
std::optional<la::SolverStats> solve(
    Expression<typename VectorType::ElementType, IndexType>& exp,
    VectorType& solution,
    scalar t,
    scalar dt,
    const Dictionary& fvSchemes,
    const Dictionary& fvSolution,
    std::vector<const PostAssemblyBase<typename VectorType::ElementType, IndexType>*> p = {}
)
{
    if (exp.temporalOperators().size() == 0 && exp.spatialOperators().size() == 0)
    {
        NF_ERROR_EXIT("No temporal or implicit terms to solve.");
    }
    exp.read(fvSchemes);
    auto integrator = timeIntegration::TimeIntegration<VectorType>(
        fvSchemes.subDict("timeIntegration"), fvSolution
    );

    if (exp.temporalOperators().size() > 0 && integrator.explicitIntegration())
    {
        // integrate equations in time
        integrator.solve(exp, solution, t, dt);
        return std::nullopt; // no linear solve was performed, so no stats to return
    }
    else
    {
        return detail::iterativeSolveImpl(exp, solution, t, dt, fvSolution, p);
    }
}

// ---------------------------------------------------------------------------
// Matrix under-relaxation (post-assembly fused kernel)
// ---------------------------------------------------------------------------

//! @brief Returns |mag| carrying the sign of s (scalar overload).
KOKKOS_INLINE_FUNCTION scalar copySign(const scalar mag, const scalar s)
{
    return (s >= 0) ? mag : -mag;
}

//! @brief Componentwise sign-copy (scalar overload).
KOKKOS_INLINE_FUNCTION scalar componentCopySign(const scalar mag, const scalar s)
{
    return copySign(mag, s);
}

//! @brief Componentwise sign-copy (Vec3 overload — all 3 components).
KOKKOS_INLINE_FUNCTION Vec3 componentCopySign(const Vec3& mag, const Vec3& s)
{
    return Vec3(copySign(mag[0], s[0]), copySign(mag[1], s[1]), copySign(mag[2], s[2]));
}

//! @brief Componentwise magnitude (scalar overload).
KOKKOS_INLINE_FUNCTION scalar componentMag(const scalar value) { return Kokkos::abs(value); }

//! @brief Componentwise magnitude (Vec3 overload — keeps all 3 components, does
//!        NOT collapse to the L2 norm that the global mag(Vec3) returns).
KOKKOS_INLINE_FUNCTION Vec3 componentMag(const Vec3& value)
{
    return Vec3(Kokkos::abs(value[0]), Kokkos::abs(value[1]), Kokkos::abs(value[2]));
}

//! @brief Componentwise max (scalar overload).
KOKKOS_INLINE_FUNCTION scalar componentMax(const scalar lhs, const scalar rhs)
{
    return Kokkos::max(lhs, rhs);
}

//! @brief Componentwise max (Vec3 overload — per component).
KOKKOS_INLINE_FUNCTION Vec3 componentMax(const Vec3& lhs, const Vec3& rhs)
{
    return Vec3(
        Kokkos::max(lhs[0], rhs[0]), Kokkos::max(lhs[1], rhs[1]), Kokkos::max(lhs[2], rhs[2])
    );
}

//! @brief Positive part of value times sign, per component (scalar overload).
KOKKOS_INLINE_FUNCTION scalar signedPositivePart(const scalar value, const scalar sign)
{
    return Kokkos::max(value * sign, scalar(0));
}

//! @brief Positive part of value times sign, per component (Vec3 overload).
KOKKOS_INLINE_FUNCTION Vec3 signedPositivePart(const Vec3& value, const Vec3& sign)
{
    return Vec3(
        Kokkos::max(value[0] * sign[0], scalar(0)),
        Kokkos::max(value[1] * sign[1], scalar(0)),
        Kokkos::max(value[2] * sign[2], scalar(0))
    );
}

//! @brief Componentwise product (scalar overload).
KOKKOS_INLINE_FUNCTION scalar componentMultiply(const scalar lhs, const scalar rhs)
{
    return lhs * rhs;
}

//! @brief Componentwise product (Vec3 overload).
KOKKOS_INLINE_FUNCTION Vec3 componentMultiply(const Vec3& lhs, const Vec3& rhs)
{
    return Vec3(lhs[0] * rhs[0], lhs[1] * rhs[1], lhs[2] * rhs[2]);
}

//! @brief Atomic add (scalar overload).
KOKKOS_INLINE_FUNCTION void atomicAddValue(scalar* dest, const scalar value)
{
    Kokkos::atomic_add(dest, value);
}

//! @brief Atomic add, component by component (Vec3 overload).
KOKKOS_INLINE_FUNCTION void atomicAddValue(Vec3* dest, const Vec3& value)
{
    Kokkos::atomic_add(&(*dest)[0], value[0]);
    Kokkos::atomic_add(&(*dest)[1], value[1]);
    Kokkos::atomic_add(&(*dest)[2], value[2]);
}

//! @brief Sum of the components (scalar overload).
KOKKOS_INLINE_FUNCTION scalar componentSum(const scalar value) { return value; }

//! @brief Sum of the components (Vec3 overload).
KOKKOS_INLINE_FUNCTION scalar componentSum(const Vec3& value)
{
    return value[0] + value[1] + value[2];
}

/* @brief Apply equation (matrix) under-relaxation to an assembled LinearSystem.
 *
 * NeoN bakes boundary contributions permanently into the CSR diagonal at assembly time,
 * so the augmented diagonal `D_aug = matrix.values[diagIdx(cell)]` already contains the
 * boundary diagonal. This kernel relaxes the augmented diagonal DIRECTLY. Per cell:
 *
 *   D_aug     : matrix.values[diagIdx(cell)]            (augmented, boundary-baked)
 *   D_dom     : max(mag(D_aug), sumMagOffDiag[cell])    (dominance clamp on the augmented diag)
 *   D_relaxed : componentCopySign(D_dom / alpha, sign)  (sign: the system's convention, taken
 *               from the summed diagonal; OpenFOAM's D = max(|D|, sumOff) for a positive system)
 *   write     : matrix.values[diagIdx(cell)] = D_relaxed
 *   source    : rhs[cell] += (D_relaxed - D_aug) * psi_prev[cell]
 *
 * The source correction makes the relaxed system share the fixed point of the
 * unrelaxed system (the correction cancels at the converged solution). `psi_prev`
 * is the field value at solve entry (`solution.internalVector()` — no separate snapshot).
 * The negative-diagonal sign convention is preserved componentwise via `componentCopySign`
 * so `rAU`/`HbyA` stay correct for alpha < 1.
 *
 * @param ls       The assembled LinearSystem (mutated in place on the augmented diagonal).
 * @param solution The solution VolumeField — supplies psi_prev (internalVector).
 * @param alpha    The under-relaxation factor. alpha <= 0 or alpha == 1 is a bitwise no-op.
 */
// Overload set is templated on the FULL LinearSystem parameter pack (mirroring
// removeBoundaryContributions, linearSystem.hpp) rather than LinearSystem<ElementType>.
// This matters because the real momentum system assembled by
// the DSL is the SEGREGATED vector-solve form — a SCALAR matrix (MatrixValueType == scalar) with
// a Vec3 RHS (RHSValueType == Vec3) — not LinearSystem<Vec3>. The diagonal/off-diagonal/boundary
// algebra therefore runs in MatrixValueType (scalar here), while the source correction and field
// read run in RHSValueType (Vec3 here); the cross term (dRelaxed - dAug) * field is
// MatrixValueType * RHSValueType (scalar * Vec3 = Vec3), which the existing operator* already
// supports. The synthetic NeoN unit tests use createEmptyLinearSystem<Vec3>(mesh) where
// MatrixValueType == RHSValueType == Vec3, so both forms are now exercised.
template<
    typename VectorType,
    typename MatrixValueType,
    typename RHSValueType,
    typename SystemMatrixType,
    typename BoundaryMatrixType>
void applyMatrixRelaxation(
    la::LinearSystem<MatrixValueType, RHSValueType, SystemMatrixType, BoundaryMatrixType>& ls,
    const VectorType& solution,
    scalar alpha
)
{
    // alpha<=0 guard: bitwise no-op. MUST be first so neither
    // matrix.values nor rhs is touched when no relaxation is requested.
    if (alpha <= 0.0 || alpha == 1.0)
    {
        return;
    }

    const scalar invAlpha = 1.0 / alpha;

    auto lsView = ls.view();
    auto& matrix = lsView.matrix;
    auto& rhs = lsView.rhs;
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    const auto [rowOffs, colIdxs] = views(ls.matrix().rowOffs(), ls.matrix().colIdxs());
    const auto field = solution.internalVector().view();

    const localIdx nCells = field.size();

    // The system's sign convention, per component. OpenFOAM assembles with a positive central
    // coefficient and fvMatrix::relax() makes every relaxed diagonal positive
    // (D = max(|D|, sumOff)), so a row whose diagonal came out negative -- convection-dominated
    // and not diagonally dominant, e.g. a bounded-convection cell with more outflow than inflow --
    // is relaxed as a positive one. NeoN also relaxes systems assembled with the opposite overall
    // sign, so the sign is taken from the summed diagonal rather than assumed, and every relaxed
    // row gets it; copying each row's own sign would keep such a negative row negative. The sum
    // is taken over all ranks, so the sign does not depend on the decomposition.
    auto globalSum = [&](scalar& sum)
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (solution.mesh().boundaryMesh().isDistributed())
        {
            mpi::allReduce(sum, mpi::ReduceOp::Sum, ls.commPattern().env.comm());
        }
#else
        (void)sum;
#endif
    };
    auto convention = one<MatrixValueType>();
    if constexpr (std::is_same_v<MatrixValueType, scalar>)
    {
        scalar sumDiag = 0;
        parallelReduce(
            ls.exec(),
            {0, nCells},
            NEON_LAMBDA(const localIdx celli, scalar& sum) {
                sum += matrix.values[ma.diagIdx(celli)];
            },
            sumDiag
        );
        globalSum(sumDiag);
        convention = sumDiag >= 0 ? scalar(1) : scalar(-1);
    }
    else
    {
        for (int cmpt = 0; cmpt < 3; ++cmpt)
        {
            scalar sumDiag = 0;
            parallelReduce(
                ls.exec(),
                {0, nCells},
                NEON_LAMBDA(const localIdx celli, scalar& sum) {
                    sum += matrix.values[ma.diagIdx(celli)][cmpt];
                },
                sumDiag
            );
            globalSum(sumDiag);
            convention[cmpt] = sumDiag >= 0 ? scalar(1) : scalar(-1);
        }
    }

    // processor-face couplings are stored in offDiagonalMatrix but count towards sumOff too
    const auto& offDiag = ls.offDiagonalMatrix();
    const localIdx nOffDiag = offDiag.nNonZeros();
    Vector<MatrixValueType> sumOffProc(
        ls.exec(), nOffDiag > 0 ? nCells : 0, zero<MatrixValueType>()
    );
    auto sumOffProcV = sumOffProc.view();
    if (nOffDiag > 0)
    {
        const auto offRowIdxs = offDiag.sparsity()->rowIdxs().view();
        const auto offValues = offDiag.values().view();
        parallelFor(
            ls.exec(),
            {0, nOffDiag},
            NEON_LAMBDA(const localIdx i) {
                Kokkos::atomic_add(&sumOffProcV[offRowIdxs[i]], componentMag(offValues[i]));
            },
            "applyMatrixRelaxation::sumOffProc"
        );
    }
    // fvMatrix::relax() adds the MAGNITUDE of the diagonal coefficient of every non-coupled
    // boundary face before the dominance clamp, and takes the coefficient itself out again after
    // the division by alpha. A negative coefficient -- convection into the domain through a face
    // that takes the cell value, e.g. backflow through a zeroGradient outlet -- therefore counts
    // with its magnitude: the diagonal that is clamped and divided by alpha is larger than the
    // assembled one by the sum of |b| - b = 2 max(-b, 0) over the boundary faces of the cell. The
    // boundary matrix holds -b per boundary face (see removeBoundaryContributions). The scratch
    // vector is allocated only when such a face exists.
    Vector<MatrixValueType> negBoundary(ls.exec(), 0);
    {
        const auto& bMesh = solution.mesh().boundaryMesh();
        const auto bValues = lsView.boundaryMatrix.values;
        const localIdx nBnd = std::min(
            static_cast<localIdx>(solution.mesh().nBoundaryFaces()),
            static_cast<localIdx>(bValues.size())
        );
        scalar nNegative = 0;
        if (nBnd > 0)
        {
            parallelReduce(
                ls.exec(),
                {0, nBnd},
                NEON_LAMBDA(const localIdx bfi, scalar& sum) {
                    if (componentSum(signedPositivePart(bValues[bfi], convention)) > 0) sum += 1;
                },
                nNegative
            );
        }
        if (nNegative > 0)
        {
            negBoundary = Vector<MatrixValueType>(ls.exec(), nCells, zero<MatrixValueType>());
            auto negV = negBoundary.view();
            const auto bCells = bMesh.faceOwners().view();
            parallelFor(
                ls.exec(),
                {0, nBnd},
                NEON_LAMBDA(const localIdx bfi) {
                    const auto extra = scalar(2) * signedPositivePart(bValues[bfi], convention);
                    if (componentSum(extra) > 0) atomicAddValue(&negV[bCells[bfi]], extra);
                },
                "applyMatrixRelaxationBoundaryMagnitude"
            );
        }
    }
    const bool hasNegBoundary = negBoundary.size() > 0;
    const auto negBoundaryV = negBoundary.view();

    // FUSED single-pass relaxation: compute the off-diagonal magnitude sum inline and apply
    // the dominance clamp + diagonal boost + source correction in ONE kernel, eliminating the
    // per-call O(nCells) `sumOff` scratch allocation. Each cell needs only its OWN row's
    // off-diagonal sum — no cross-cell dependency — and relaxation only ever writes a cell's own
    // diagonal (matrix.values[diagIdx]) and rhs[celli]. The row walk skips the diagonal
    // (colIdxs[idx] != celli), and a cell's diagonal write never aliases another cell's
    // off-diagonal storage.
    //
    // componentCopySign gives the relaxed diagonal the system's sign so rAU = V/diag stays correct
    // for alpha < 1 under either convention.
    // The source correction rhs += (dRelaxed - dAug)*psi_prev makes the relaxed system share
    // the unrelaxed fixed point. Off-diagonal sum + diagonal algebra are in MatrixValueType;
    // the source-correction cross term (dRelaxed - dAug)*field is MatrixValueType * RHSValueType
    // (scalar * Vec3 in the segregated momentum form).
    // Implicit transform boundaries (slip/symmetry) of a vector field keep their diagonal outside
    // the matrix (LinearSystem::diagCmpt). fvMatrix::relax() treats every non-coupled patch alike:
    // D += cmptMax(|internalCoeffs|) before the dominance clamp and the division by alpha,
    // D -= cmptMin(internalCoeffs) after it. For a patch baked into the diagonal (fixedValue) that
    // is the plain scaling below; for a transform patch max and min differ and the relaxed scalar
    // diagonal becomes (D + bMax)/alpha - bMin, which changes rAU (hence the converged SIMPLE
    // solution) in the cells next to the patch.
    if constexpr (std::is_same_v<MatrixValueType, scalar> && std::is_same_v<RHSValueType, Vec3>)
    {
        if (ls.diagCmptBounds() && ls.diagCmptBounds()->size() > 0)
        {
            const auto boundsV = ls.diagCmptBounds()->view();
            parallelFor(
                ls.exec(),
                {0, nCells},
                NEON_LAMBDA(const localIdx celli) {
                    // couplings across processor faces count too (sumOffProc above)
                    scalar sumOff = nOffDiag > 0 ? sumOffProcV[celli] : scalar(0);
                    for (localIdx idx = rowOffs[celli]; idx < rowOffs[celli + 1]; ++idx)
                    {
                        if (colIdxs[idx] != celli) sumOff += Kokkos::abs(matrix.values[idx]);
                    }
                    const auto diagIdx = ma.diagIdx(celli);
                    const scalar dAug = matrix.values[diagIdx];
                    const scalar dMag =
                        hasNegBoundary ? Kokkos::abs(convention * dAug + negBoundaryV[celli])
                                       : Kokkos::abs(dAug);
                    const scalar dDom = Kokkos::max(dMag + boundsV[celli][0], sumOff);
                    const scalar dRelaxed = convention * (dDom * invAlpha - boundsV[celli][1]);
                    matrix.values[diagIdx] = dRelaxed;
                    rhs[celli] = rhs[celli] + (dRelaxed - dAug) * field[celli];
                },
                "applyMatrixRelaxationTransform"
            );
            return;
        }
    }

    parallelFor(
        ls.exec(),
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) {
            // Off-diagonal magnitude sum — cell-based CSR row gather, NO atomics (perf lever).
            auto sumOff = zero<MatrixValueType>();
            for (localIdx idx = rowOffs[celli]; idx < rowOffs[celli + 1]; ++idx)
            {
                if (colIdxs[idx] != celli)
                {
                    sumOff = sumOff + componentMag(matrix.values[idx]);
                }
            }
            if (nOffDiag > 0)
            {
                sumOff = sumOff + sumOffProcV[celli];
            }
            const auto diagIdx = ma.diagIdx(celli);
            const auto dAug = matrix.values[diagIdx];                   // augmented, boundary-baked
            const auto dMag = hasNegBoundary
                                ? componentMag(
                                    componentMultiply(dAug, convention) + negBoundaryV[celli]
                                )
                                : componentMag(dAug);
            const auto dDom = componentMax(dMag, sumOff); // dominance clamp
            // scale whole augmented diag by 1/alpha
            const auto dRelaxed = componentCopySign(dDom * invAlpha, convention);
            matrix.values[diagIdx] = dRelaxed;
            rhs[celli] = rhs[celli] + (dRelaxed - dAug) * field[celli]; // source corr
        },
        "applyMatrixRelaxation"
    );
}

// ---------------------------------------------------------------------------
// Field (explicit) under-relaxation
// ---------------------------------------------------------------------------

/* @brief Apply explicit field under-relaxation to a solution field's internal vector.
 *
 * Blends the internal field toward the previous outer-iteration value:
 *
 *   psi[c] = prev[c] + alpha * (psi[c] - prev[c])
 *
 * `prev` is the caller-owned previous-iteration snapshot (e.g. from
 * `fieldRelaxationSnapshot`, taken at the top of the outer corrector).
 *
 * Only the internal vector is blended; the caller is responsible for calling
 * `solution.correctBoundaryConditions()` afterwards so boundary values are
 * re-derived from the boundary conditions.
 *
 * `alpha <= 0` or `alpha == 1` is a bitwise no-op (the early return touches nothing).
 * This is REQUIRED so the final outer iteration (`alpha == 1`) and an unset
 * factor leave the field byte-for-byte unchanged, side-stepping the `alpha == 1` ULP
 * round-trip trap of `prev + 1*(cur - prev)`.
 *
 * @param solution The solution VolumeField — its internal vector is blended in place.
 * @param previous The previous-iteration snapshot of the internal vector (deep copy).
 * @param alpha    The under-relaxation factor. alpha <= 0 or alpha == 1 is a bitwise no-op.
 */
template<typename VectorType>
void applyFieldRelaxation(
    VectorType& solution, const Vector<typename VectorType::ElementType>& previous, scalar alpha
)
{
    // Bitwise no-op guard: MUST be first so the internal vector is not touched when no
    // relaxation is requested (final iteration / unset factor, alpha==1 ULP trap).
    if (alpha <= 0.0 || alpha == 1.0)
    {
        return;
    }

    NF_ASSERT(solution.size() == previous.size(), "applyFieldRelaxation: field/prev size mismatch");

    auto [current, prev] = views(solution.internalVector(), previous);
    parallelFor(
        solution.exec(),
        {0, solution.size()},
        NEON_LAMBDA(const localIdx celli) {
            current[celli] = prev[celli] + alpha * (current[celli] - prev[celli]);
        },
        "applyFieldRelaxation"
    );
}

/* @brief Snapshot a field's internal vector for use as the `previous` arg to
 *        `applyFieldRelaxation` (caller-owned prevIter primitive).
 *
 * Returns an independent on-executor deep copy of `field.internalVector()` via the
 * `Vector` copy constructor — subsequent mutation of `field` does not affect the
 * returned snapshot. Do NOT hand-roll a `parallelFor` copy; the copy ctor already
 * performs an executor-correct deep copy.
 */
template<typename VectorType>
[[nodiscard]] auto fieldRelaxationSnapshot(const VectorType& field)
{
    return Vector<typename VectorType::ElementType>(field.internalVector());
}

} // namespace dsl
