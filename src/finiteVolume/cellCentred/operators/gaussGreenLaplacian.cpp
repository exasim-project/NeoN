// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/atomicOps.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/accumulateFaces.hpp"
#include "NeoN/helpers/exceptions.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/matrix.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{
namespace finiteVolume
{
namespace cellCentred
{
template<typename ValueType>
class FaceNormalGradient;
template<typename ValueType>
class SurfaceBoundary;
} // namespace cellCentred
} // namespace finiteVolume
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void computeLaplacianExp(
    const FaceNormalGradient<ValueType>& faceNormalGradient,
    const SurfaceField<scalar>& gamma,
    const VolumeField<ValueType>& phi,
    Vector<ValueType>& lapPhi,
    const dsl::Coeff operatorScaling,
    const LoopStrategy loopStrategy
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();

    SurfaceField<ValueType> faceNormalGrad = faceNormalGradient.faceNormalGrad(phi);

    const auto boundaryFaceOwners = mesh.boundaryMesh().faceOwners().view();

    const auto [result, faceAreas, fnGrad, vol, gammaV] = views(
        lapPhi,
        mesh.faceAreas(),
        faceNormalGrad.internalVector(),
        mesh.cellVolumes(),
        gamma.internalVector()
    );
    const auto [fnGradB, gammaB] =
        views(faceNormalGrad.boundaryData().value(), gamma.boundaryData().value());

    auto nBoundaryFaces = mesh.nBoundaryFaces();

    // Green-Gauss Laplacian: ∇·(γ∇φ)_C = (1/V_C) * sum_f γ_f * |S_f| * (∂φ/∂n)_f
    //
    // fnGrad[f] = nonOrthDeltaCoeffs[f] * (phi[nei] − phi[own])  (computed by FaceNormalGradient)
    //   S_f points from owner to neighbour by construction, so fnGrad is the gradient
    //   component in the outward direction from the owner cell.
    //   fnGrad > 0  when phi_N > phi_P (gradient points outward from owner)
    //             → diffusion brings φ into owner → positive Laplacian at owner (owner gains φ)
    //             → diffusion takes φ from neighbour → negative Laplacian at neighbour
    //
    // This computes +∇·(γ∇φ) (positive Laplacian form).
    // +γ_f|S_f| * fnGrad for the owner (outward gradient), −γ_f|S_f| * fnGrad for the neighbour
    accumulateFaceFluxes(
        exec,
        loopStrategy,
        mesh,
        result,
        NEON_LAMBDA(const localIdx i) { return ValueType(gammaV[i] * faceAreas[i] * fnGrad[i]); },
        "computeLaplacianExplicitInternal"
    );

    const auto atomic = atomicOps(exec);

    // Physical (non-proc) boundary faces: only the owner cell is on this rank.
    // For non-proc patches the mesh's full face index and NeoN's compressed
    // boundary index agree (empty patches contribute zero faces),
    // so bFaceAreas[bfi] = mesh.magFaceAreas()[bfi] is correct here.
    const auto bFaceAreas = mesh.boundaryMesh().faceAreas().view();
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            ValueType valueOwn = gammaB[bfi] * bFaceAreas[bfi] * fnGradB[bfi];
            atomic(result[own]) += valueOwn;
        },
        "computeLaplacianExplicitBoundary"
    );

    // processor faces: add the outward flux to the local owner
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bcfacei = nBoundaryFaces + procFacei;
                auto own = boundaryFaceOwners[bcfacei];
                atomic(result[own]) += gammaB[bcfacei] * bFaceAreas[bcfacei] * fnGradB[bcfacei];
            },
            "computeLaplacianExplicitProc"
        );
    }

    parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx celli) { result[celli] *= operatorScaling[celli] / vol[celli]; },
        "computeLaplacianExplicitCells"
    );
}

template<typename FieldValueType, typename AssemblyType = FieldValueType>
void computeLaplacianProcBoundImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff coeff,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();

    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces == 0) return;
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto [bGammaV, bDeltaCoeffs, boundaryFaceOwner] = views(
        gamma.boundaryData().value(),
        faceNormalGradient.deltaCoeffs().boundaryData().value(),
        mesh.boundaryMesh().faceOwners()
    );
    const auto bcMagSf = mesh.boundaryMesh().faceAreas().view();

    auto bValues = ls.offDiagonalMatrix().values().view();
    // boundaryMatrix records the diagonal contribution so removeBoundaryContributions can reverse
    // it (proc slots live at [nBoundaryFaces, nBoundaryFaces + nProcBoundaryFaces)).
    auto bndDiagValues = ls.boundaryMatrix().values().view();

    const auto atomic = atomicOps(exec);
    auto values = ls.matrix().values().view();
    const auto rowOrderV = mesh.boundaryMesh().getRowOrderWriteIndex().view();

    parallelFor(
        exec,
        {0, nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx procFacei) {
            auto bcfacei = nBoundaryFaces + procFacei;
            auto cell = boundaryFaceOwner[bcfacei];
            auto ownCoeff = coeff[cell];

            auto flux = bGammaV[bcfacei] * bcMagSf[bcfacei] * bDeltaCoeffs[bcfacei];
            auto value = flux * ownCoeff * one<AssemblyType>();

            atomic(values[ma.diagIdx(cell)]) -= value;
            bValues[rowOrderV[procFacei]] += value;
            bndDiagValues[bcfacei] += value;
        },
        "computeInterfaceLaplacianCoefficients"
    );
}


template<typename FieldValueType, typename AssemblyType>
void computeLaplacianImplicitTransformDiagImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff operatorScaling,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    // Implicit transform boundary conditions (slip/symmetry with "implicit"): the normal-damping
    // coefficient is direction-dependent (γ|S|·Δ·|n_c|) and therefore differs per momentum
    // component, which the shared scalar diagonal cannot hold. Instead of three matrix copies we
    // accumulate the per-component contribution into the linear system's diagCmpt store; the solver
    // applies it column-by-column (subtracting it from the diagonal, matching the Dirichlet sign
    // convention above). Only meaningful for a vector field — a scalar transform BC is plain
    // zero-gradient and contributes nothing here.
    if constexpr (std::is_same_v<FieldValueType, NeoN::Vec3>)
    {
        const auto bcs = phi.boundaryConditions();
        bool anyImplicit = false;
        for (const auto& bc : bcs)
        {
            if (bc.attributes().transformImplicit)
            {
                anyImplicit = true;
                break;
            }
        }

        if (anyImplicit)
        {
            const auto exec = phi.exec();
            const auto& mesh = phi.mesh();
            const auto boundaryFaceOwners = mesh.boundaryMesh().faceOwners().view();
            const auto bGammaV = gamma.boundaryData().value().view();
            const auto bDeltaCoeffs =
                faceNormalGradient.deltaCoeffs().boundaryData().value().view();
            const auto bFaceAreas = mesh.boundaryMesh().faceAreas().view();
            const auto atomic = atomicOps(exec);
            auto diagCmptV = ls.ensureDiagCmpt().view();
            auto diagBoundsV = ls.ensureDiagCmptBounds().view();
            const auto bUnitNormals = mesh.boundaryMesh().faceUnitNormals().view();
            const auto nBoundaries = toLocalIdx(mesh.nBoundaries());

            for (localIdx patchID = 0; patchID < nBoundaries; ++patchID)
            {
                if (!bcs[static_cast<sizeType>(patchID)].attributes().transformImplicit)
                {
                    continue;
                }
                const auto [start, end] = phi.boundaryData().range(patchID);
                parallelFor(
                    exec,
                    {start, end},
                    NEON_LAMBDA(const localIdx bfi) {
                        const auto own = boundaryFaceOwners[bfi];
                        const auto n = bUnitNormals[bfi];
                        // γ|S|·coeff·Δ — the Dirichlet-strength diagonal weight for this face
                        const scalar w = bGammaV[bfi] * bFaceAreas[bfi] * operatorScaling[own]
                                       * bDeltaCoeffs[bfi];
                        // per-component contribution scaled by |n_c| (a corner cell may own several
                        // boundary faces, hence the atomics)
                        const scalar an0 = NeoN::abs(n[0]);
                        const scalar an1 = NeoN::abs(n[1]);
                        const scalar an2 = NeoN::abs(n[2]);
                        atomic(diagCmptV[own]) += w * Vec3(an0, an1, an2);
                        // bounds for the equation relaxation (fvMatrix::relax: cmptMax before the
                        // division by alpha, cmptMin after), per face, as magnitudes
                        const scalar aw = NeoN::abs(w);
                        atomic(diagBoundsV[own][0]) += aw * NeoN::max(an0, NeoN::max(an1, an2));
                        atomic(diagBoundsV[own][1]) += aw * NeoN::min(an0, NeoN::min(an1, an2));
                    },
                    "computeImplicitTransformDiag"
                );
            }
        }
    }
}

template<typename FieldValueType, typename AssemblyType = FieldValueType>
void computeLaplacianBoundImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff operatorScaling,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();

    const auto [magFaceArea, boundaryFaceOwners] =
        views(mesh.faceAreas(), mesh.boundaryMesh().faceOwners());

    const auto bGammaV = gamma.boundaryData().value().view();
    const auto bDeltaCoeffs = faceNormalGradient.deltaCoeffs().boundaryData().value().view();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto atomic = atomicOps(exec);
    auto values = ls.matrix().values().view();

    auto [refGradient, valueFraction, refValue] = views(
        phi.boundaryData().refGrad(),
        phi.boundaryData().valueFraction(),
        phi.boundaryData().refValue()
    );

    auto rhs = ls.rhs().view();
    auto bRhs = ls.boundaryRhs().view();
    auto bValues = ls.boundaryMatrix().values().view();

    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto bFaceAreas = mesh.boundaryMesh().faceAreas().view();
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto ownRow = boundaryFaceOwners[bfi];

            auto ownRowCoeff = operatorScaling[ownRow];

            auto refValFrac = valueFraction[bfi];
            auto refGradFrac = 1.0 - refValFrac;
            auto flux = bGammaV[bfi] * bFaceAreas[bfi];
            auto fluxContrib =
                flux * ownRowCoeff * refValFrac * bDeltaCoeffs[bfi] * one<AssemblyType>();

            bValues[bfi] += fluxContrib;
            atomic(values[ma.diagIdx(ownRow)]) -= fluxContrib;

            auto valueRhs =
                flux * ownRowCoeff
                * (refValFrac * bDeltaCoeffs[bfi] * refValue[bfi] + refGradFrac * refGradient[bfi]);
            atomic(rhs[ownRow]) -= valueRhs;
            bRhs[bfi] += valueRhs;
        },
        "computeInterfaceLaplacianCoefficients"
    );
    computeLaplacianImplicitTransformDiagImpl(ls, gamma, phi, operatorScaling, faceNormalGradient);
}

template<typename FieldValueType, typename AssemblyType>
void computeLaplacianNonOrthCorrImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff coeff,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient,
    const LoopStrategy loopStrategy
)
{
    if (!faceNormalGradient.hasImplicitCorrection()) return;

    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();
    const auto nInternalFaces = mesh.nInternalFaces();

    const auto [gammaV, magFaceArea] = views(gamma.internalVector(), mesh.faceAreas());

    SurfaceField<FieldValueType> corrField(
        exec, "snGradCorr", mesh, createCalculatedBCs<SurfaceBoundary<FieldValueType>>(mesh)
    );
    faceNormalGradient.implicitCorrection(phi, corrField);

    const auto corrV = corrField.internalVector().view();
    const auto atomic = atomicOps(exec);
    auto rhs = ls.rhs().view();

    // Persist the per-internal-face correction flux (OpenFOAM faceFluxCorrectionPtr_ analogue)
    // so the flux reconstruction can add back the SAME deferred correction this assembly used,
    // rather than recomputing it from the post-solve field (which would leave a residual
    // div(phi) = corrDiv(p_before) - corrDiv(p_after) on non-orthogonal meshes). Stored value is
    // the signed face flux out of the owner, corrFlux * coeff[own], matching the matrix-based
    // orthogonal reconstruction's operator scaling.
    //
    // Stored only when the consumer opted in (ls.keepFaceFluxCorrection(), set by the scalar
    // pressure equation that reconstructs the flux) AND the system is scalar. Momentum and
    // turbulence systems never reconstruct flux, so they keep a 0-size placeholder and allocate
    // nothing for the correction.
    // internal faces first, then the processor faces
    const bool storeFfc = ls.keepFaceFluxCorrection() && std::is_same_v<FieldValueType, scalar>;
    auto& ffcPtr = ls.faceFluxCorrection();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    const auto ffcSize = storeFfc ? nInternalFaces + nProcBoundaryFaces : localIdx {0};
    if (!ffcPtr || ffcPtr->size() != ffcSize)
    {
        ffcPtr = std::make_shared<Vector<FieldValueType>>(exec, ffcSize, zero<FieldValueType>());
    }
    auto ffc = ffcPtr->view();

    // Non-orthogonal correction (deferred correction) for corrected / limitedCorrected snGrad.
    // Sign convention: NeoN's Laplacian matrix is the *negative-definite* form (diag<0,
    // off-diag>0; see the subtraction from the diagonal in computeLaplacianIntImpl). The deferred
    // correction must enter the RHS with the matching (negative-of-OpenFOAM) sign so the whole
    // assembly stays internally consistent; otherwise the correction is applied with reversed
    // sign relative to the rest of the system, which on snappy/non-orthogonal meshes (motorBike,
    // tiltedCube) corrupts the solved pressure — continuity error climbs each step and the run
    // diverges. With the consistent sign below NeoFOAM converges on par with OpenFOAM.
    //   rhs[own] -= corr[f] * γ_f * |S_f| * coeff[own]
    //   rhs[nei] += corr[f] * γ_f * |S_f| * coeff[nei]
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        rhs,
        NEON_LAMBDA(const localIdx facei, const localIdx celli, const bool isOwner) {
            auto corrFlux = corrV[facei] * gammaV[facei] * magFaceArea[facei];
            // Plain runtime branch (not if-constexpr): nvcc forbids an extended device lambda
            // from first-capturing a variable inside an if-constexpr context. storeFfc already
            // folds in (FieldValueType == scalar), so it is compile-time false for Vec3 systems
            // and this write is dead-code-eliminated there.
            if (storeFfc && isOwner)
            {
                ffc[facei] = corrFlux * coeff[celli];
            }
            const scalar sign = isOwner ? scalar(-1) : scalar(1);
            return FieldValueType(corrFlux * (sign * coeff[celli]));
        },
        "computeLaplacianImplicitCorrection"
    );

    // processor faces: deferred correction for the local owner
    if (nProcBoundaryFaces > 0)
    {
        const auto nBoundaryFaces = mesh.nBoundaryFaces();
        const auto [corrB, gammaB, magFaceAreaB, bOwn] = views(
            corrField.boundaryData().value(),
            gamma.boundaryData().value(),
            mesh.boundaryMesh().faceAreas(),
            mesh.boundaryMesh().faceOwners()
        );
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                const auto bcfacei = nBoundaryFaces + procFacei;
                const auto own = bOwn[bcfacei];
                auto corrFlux = corrB[bcfacei] * gammaB[bcfacei] * magFaceAreaB[bcfacei];
                atomic(rhs[own]) -= FieldValueType(corrFlux * coeff[own]);
                if (storeFfc)
                {
                    ffc[nInternalFaces + procFacei] = corrFlux * coeff[own];
                }
            },
            "computeLaplacianImplicitCorrectionProc"
        );
    }
}

template<typename FieldValueType, typename AssemblyType = FieldValueType>
void computeLaplacianIntImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff coeff,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient,
    const LoopStrategy loopStrategy
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();

    const auto [gammaV, deltaCoeffs, magFaceArea] = views(
        gamma.internalVector(), faceNormalGradient.deltaCoeffs().internalVector(), mesh.faceAreas()
    );

    auto values = ls.matrix().values().view();
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    // Laplacian face coefficient δ_f · γ_f · |S_f|, the same for owner and neighbour (S_f points
    // from owner to neighbour by construction). Each cell writes it, scaled by its operator
    // coefficient, to the off-diagonal entry of the face in its own row (owner -> upper,
    // neighbour -> lower) and subtracts it from its diagonal.
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        values,
        NEON_LAMBDA(const localIdx facei, const localIdx celli, const bool isOwner) {
            const auto offDiag = deltaCoeffs[facei] * gammaV[facei] * magFaceArea[facei]
                               * coeff[celli] * one<AssemblyType>();
            values[isOwner ? ma.upperIdx(celli, facei) : ma.lowerIdx(celli, facei)] += offDiag;
            return AssemblyType(offDiag * scalar(-1));
        },
        "computeLocalLaplacianCoefficients",
        MatrixDiagIndex {ma}
    );
}

template<typename FieldValueType, typename AssemblyType>
void GaussGreenLaplacian<FieldValueType, AssemblyType>::laplacian(
    VolumeField<FieldValueType>& lapPhi,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff coeff
)
{
    computeLaplacianExp<FieldValueType>(
        faceNormalGradient_, gamma, phi, lapPhi.internalVector(), coeff, this->loopStrategy_
    );
}

template<typename FieldValueType, typename AssemblyType>
VolumeField<FieldValueType> GaussGreenLaplacian<FieldValueType, AssemblyType>::laplacian(
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff coeff
) const
{
    std::string name = "laplacian(" + gamma.name + "," + phi.name + ")";
    VolumeField<FieldValueType> lapPhi(
        this->exec_,
        name,
        this->mesh_,
        createCalculatedBCs<VolumeBoundary<FieldValueType>>(this->mesh_)
    );
    NeoN::fill(lapPhi.internalVector(), zero<FieldValueType>());
    NeoN::fill(lapPhi.boundaryData().value(), zero<FieldValueType>());
    computeLaplacianExp<FieldValueType>(
        faceNormalGradient_, gamma, phi, lapPhi.internalVector(), coeff, this->loopStrategy_
    );
    return lapPhi;
}

template<typename FieldValueType, typename AssemblyType>
void GaussGreenLaplacian<FieldValueType, AssemblyType>::laplacian(
    Vector<FieldValueType>& lapPhi,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff coeff
)
{
    computeLaplacianExp<FieldValueType>(
        faceNormalGradient_, gamma, phi, lapPhi, coeff, this->loopStrategy_
    );
}

template<typename FieldValueType, typename AssemblyType>
void GaussGreenLaplacian<FieldValueType, AssemblyType>::laplacian(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff coeff
)
{
    computeLaplacianIntImpl(ls, gamma, phi, coeff, faceNormalGradient_, this->loopStrategy_);
    computeLaplacianBoundImpl(ls, gamma, phi, coeff, faceNormalGradient_);
    computeLaplacianNonOrthCorrImpl(
        ls, gamma, phi, coeff, faceNormalGradient_, this->loopStrategy_
    );
    computeLaplacianProcBoundImpl(ls, gamma, phi, coeff, faceNormalGradient_);
}


template class GaussGreenLaplacian<scalar>;
template class GaussGreenLaplacian<Vec3>;
template class GaussGreenLaplacian<Vec3, scalar>;

template void computeLaplacianNonOrthCorrImpl<scalar, scalar>(
    la::LinearSystem<scalar, scalar>&,
    const SurfaceField<scalar>&,
    const VolumeField<scalar>&,
    dsl::Coeff,
    const FaceNormalGradient<scalar>&,
    LoopStrategy
);
template void computeLaplacianNonOrthCorrImpl<Vec3, Vec3>(
    la::LinearSystem<Vec3, Vec3>&,
    const SurfaceField<scalar>&,
    const VolumeField<Vec3>&,
    dsl::Coeff,
    const FaceNormalGradient<Vec3>&,
    LoopStrategy
);
template void computeLaplacianNonOrthCorrImpl<Vec3, scalar>(
    la::LinearSystem<scalar, Vec3>&,
    const SurfaceField<scalar>&,
    const VolumeField<Vec3>&,
    dsl::Coeff,
    const FaceNormalGradient<Vec3>&,
    LoopStrategy
);

template void computeLaplacianImplicitTransformDiagImpl<
    Vec3,
    Vec3>(la::LinearSystem<Vec3, Vec3>&, const SurfaceField<scalar>&, const VolumeField<Vec3>&, dsl::Coeff, const FaceNormalGradient<Vec3>&);
template void computeLaplacianImplicitTransformDiagImpl<
    Vec3,
    scalar>(la::LinearSystem<scalar, Vec3>&, const SurfaceField<scalar>&, const VolumeField<Vec3>&, dsl::Coeff, const FaceNormalGradient<Vec3>&);
template void computeLaplacianImplicitTransformDiagImpl<
    scalar,
    scalar>(la::LinearSystem<scalar, scalar>&, const SurfaceField<scalar>&, const VolumeField<scalar>&, dsl::Coeff, const FaceNormalGradient<scalar>&);

};
