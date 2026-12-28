// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>

#include "NeoN/core/atomicOps.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDiv.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/accumulateFaces.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surfaceBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/matrix.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief free standing function implementation of the divergence operator
** ie computes 1/V \sum_f S_f \cdot \phi_f
** where S_f is the face normal flux of a given face
**  phi_f is the face interpolate value
**
** @param exec The executor
** @param mesh - the mesh
** @param loopStrategy - face- or cell-based accumulation of the internal faces
** @param faceFlux - flux on cell faces
** @param phiF - flux on cell faces
** @param res - view holding the result
** @param operatorScaling - any additional coefficients
*/
template<typename ValueType>
void computeDiv(
    const Executor& exec,
    const UnstructuredMesh& mesh,
    const LoopStrategy loopStrategy,
    View<const scalar> faceFlux,
    View<const scalar> bFaceFlux,
    View<const ValueType> phiF,
    View<const ValueType> bPhiF,
    View<ValueType> res,
    const dsl::Coeff operatorScaling
)
{
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    // > 0 if the flux of a processor face points out of the local owner
    const auto [bNormalSign, faceOwners, v] =
        views(mesh.boundaryMesh().weights(), mesh.boundaryMesh().faceOwners(), mesh.cellVolumes());
    auto nCells = v.size();

    // Green-Gauss divergence theorem: ∇·(F φ)_C = (1/V_C) * sum_f F_f * φ_f
    //
    // F_f = faceFlux[f] is the signed scalar flux through face f.
    // S_f points from owner to neighbor by construction, so F_f = U · S_f:
    //   F_f > 0 → flux leaving the owner cell and entering the neighbor cell.
    //
    // The DIVERGENCE at a cell measures net outward flux, so:
    //   owner cell:     F_f is outward (S_f points away from owner) → +F_f * φ_f  (add)
    //   neighbor cell: F_f is inward  (S_f points into neighbor)  → −F_f * φ_f  (subtract)
    //
    // This computes +∇·(F φ) (positive divergence form).
    accumulateFaceFluxes(
        exec,
        loopStrategy,
        mesh,
        res,
        NEON_LAMBDA(const localIdx i) { return ValueType(faceFlux[i] * phiF[i]); },
        "sumFluxesInternal"
    );

    const auto atomic = atomicOps(exec);
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = faceOwners[bfi];
            ValueType valueOwn = bFaceFlux[bfi] * bPhiF[bfi];
            atomic(res[own]) += valueOwn; // boundary face: F_f outward from owner
        },
        "sumFluxesBoundary"
    );

    // processor faces: only the local owner side, with the flux pointing out of it
    if (nProcBoundaryFaces > 0)
    {
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bfi = nBoundaryFaces + procFacei;
                auto own = faceOwners[bfi];
                scalar outwardFlux =
                    bNormalSign[bfi] > scalar(0) ? bFaceFlux[bfi] : -bFaceFlux[bfi];
                atomic(res[own]) += outwardFlux * bPhiF[bfi];
            },
            "sumFluxesProc"
        );
    }

    parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) { res[celli] *= operatorScaling[celli] / v[celli]; },
        "normalizeFluxes"
    );
}

template<typename ValueType>
void computeDivExp(
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<ValueType>& phi,
    const SurfaceInterpolation<ValueType>& surfInterp,
    Vector<ValueType>& divPhi,
    const dsl::Coeff operatorScaling,
    const LoopStrategy loopStrategy
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();
    SurfaceField<ValueType> phif(
        exec, "phif", mesh, createCalculatedBCs<SurfaceBoundary<ValueType>>(mesh)
    );
    // TODO: remove or implement
    // fill(phif.internalVector(), NeoN::zero<ValueType>::value);
    surfInterp.interpolate(faceFlux, phi, phif);

    auto nBoundaryFaces = mesh.nBoundaryFaces();
    // TODO: currently we just copy the boundary values over (physical boundaries only)
    {
        const auto [phifB, phiB] = views(phif.boundaryData().value(), phi.boundaryData().value());
        parallelFor(
            exec,
            {0, nBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) { phifB[bfi] = phiB[bfi]; },
            "copyBoundaryFaceValues"
        );
    }
    computeDiv<ValueType>(
        exec,
        mesh,
        loopStrategy,
        faceFlux.internalVector().view(),
        faceFlux.boundaryData().value().view(),
        phif.internalVector().view(),
        phif.boundaryData().value().view(),
        divPhi.view(),
        operatorScaling
    );
}

template<typename FieldValueType, typename AssemblyType = FieldValueType>
void computeDivProcBoundImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<FieldValueType>& phi,
    const SurfaceField<scalar>& weights,
    const dsl::Coeff coeff
)
{
    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();

    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces == 0) return;

    const auto [surfFaceCells, isOwner] =
        views(mesh.boundaryMesh().faceOwners(), mesh.boundaryMesh().weights());

    const auto bFluxV = faceFlux.boundaryData().value().view();
    const auto bWeightsV = weights.boundaryData().value().view();
    auto bValues = ls.offDiagonalMatrix().values().view();
    // boundaryMatrix records the diagonal contribution so removeBoundaryContributions can reverse
    // it (proc slots live at [nBoundaryFaces, nBoundaryFaces + nProcBoundaryFaces)).
    auto bndDiagValues = ls.boundaryMatrix().values().view();

    const auto atomic = atomicOps(exec);
    auto values = ls.matrix().values().view();
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    const auto rowOrderV = mesh.boundaryMesh().getRowOrderWriteIndex().view();

    parallelFor(
        exec,
        {0, nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx procFacei) {
            auto bcfacei = nBoundaryFaces + procFacei;
            auto cell = surfFaceCells[bcfacei];

            auto ownCoeff = coeff[cell];

            // S_f points from owner to neighbour by construction; F = faceFlux is signed.
            //
            // From the global computeDivImp for face f (own→nei, weight w = 0 or 1 for upwind):
            //   A[own,own] -= w*F*c         (diagonal of owner)
            //   A[nei,nei] += (1-w)*F*c     (diagonal of neighbour)
            //
            auto isOwnerFace = isOwner[bcfacei] > 0.0;
            auto sign = isOwnerFace ? scalar(-1) : scalar(1);

            auto weight = isOwnerFace ? bWeightsV[bcfacei] : (scalar(1) - bWeightsV[bcfacei]);
            auto fluxContrib = sign * weight * bFluxV[bcfacei] * ownCoeff * one<AssemblyType>();

            atomic(values[ma.diagIdx(cell)]) -= fluxContrib;
            bndDiagValues[bcfacei] += fluxContrib;
            auto valueOff =
                -sign * (scalar(1) - weight) * bFluxV[bcfacei] * ownCoeff * one<AssemblyType>();
            bValues[rowOrderV[procFacei]] += valueOff;
        },
        "computeProcInterfaceGaussGreenDivCoefficients"
    );
}


template<typename FieldValueType, typename AssemblyType = FieldValueType>
void computeDivBoundImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<FieldValueType>& phi,
    const SurfaceField<scalar>& weights,
    const dsl::Coeff operatorScaling
)
{
    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto [ownV, deltaCoeffs] =
        views(mesh.boundaryMesh().faceOwners(), mesh.boundaryMesh().deltaCoeffs());

    const auto atomic = atomicOps(exec);
    auto values = ls.matrix().values().view();

    auto [bFaceFluxV, bweights, refGradient, valueFraction, refValue] = views(
        faceFlux.boundaryData().value(),
        weights.boundaryData().value(),
        phi.boundaryData().refGrad(),
        phi.boundaryData().valueFraction(),
        phi.boundaryData().refValue()
    );

    auto rhs = ls.rhs().view();
    auto bRhs = ls.boundaryRhs().view();
    auto bValues = ls.boundaryMatrix().values().view();

    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto ownRow = ownV[bfi];

            auto ownCoeff = operatorScaling[ownRow];

            auto refValFrac = valueFraction[bfi];
            auto refGradFrac = 1.0 - refValFrac;

            auto flux =
                bFaceFluxV[bfi] * -bweights[bfi] * ownCoeff * refGradFrac * one<AssemblyType>();

            // since upper triangular value is "outside" of system matrix
            // it is stored separately in bMatrix
            bValues[bfi] += flux;
            // diagonal contribution
            atomic(values[ma.diagIdx(ownRow)]) -= flux;

            // Explicit RHS contribution from the mixed BC:
            //   φ_f = refValFrac * refValue               (Dirichlet part)
            //       + refGradFrac * (φ_C + refGradient/δ)  (Neumann part)
            // The implicit valFrac2 * φ_C term is handled via fluxContrib above.
            // Both known parts of φ_f, refValue and refGradient/δ, are convected by the face flux,
            // so both are multiplied by bweights * flux * coeff.
            auto valueRhs = bweights[bfi] * bFaceFluxV[bfi] * ownCoeff
                          * (refValFrac * refValue[bfi]
                             + refGradFrac * refGradient[bfi] * (1 / deltaCoeffs[bfi]));
            atomic(rhs[ownRow]) -= valueRhs;
            bRhs[bfi] += valueRhs;
        },
        "computeInterfaceGaussGreenDivCoefficients"
    );
}


template<typename FieldValueType, typename AssemblyType = FieldValueType>
void computeDivIntImp(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<FieldValueType>& phi,
    const SurfaceField<scalar>& weights,
    const dsl::Coeff coeff,
    const LoopStrategy loopStrategy
)
{
    const auto& mesh = phi.mesh();
    const auto exec = phi.exec();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    const auto [fluxV, weightsV] = views(faceFlux.internalVector(), weights.internalVector());
    auto values = ls.matrix().values().view();

    // Conservative Gauss-Green divergence assembly. S_f points from owner to neighbor by
    // construction; the face value is w φ_own + (1 - w) φ_nei. Each cell writes the
    // off-diagonal entry of the face in its own row (owner -> upper, neighbour -> lower) and
    // accumulates the negative sum of its off-diagonal entries on the diagonal.
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        values,
        NEON_LAMBDA(const localIdx facei, const localIdx celli, const bool isOwner) {
            const auto flux = fluxV[facei];
            const auto w = weightsV[facei];
            const auto cellCoeff = coeff[celli];
            if (isOwner)
            {
                values[ma.upperIdx(celli, facei)] +=
                    flux * (1.0 - w) * cellCoeff * one<AssemblyType>();
                return AssemblyType(flux * w * cellCoeff * one<AssemblyType>());
            }
            values[ma.lowerIdx(celli, facei)] += -flux * w * cellCoeff * one<AssemblyType>();
            return AssemblyType(-flux * (1.0 - w) * cellCoeff * one<AssemblyType>());
        },
        "computeLocalGaussGreenDivCoefficients",
        MatrixDiagIndex {ma}
    );
};

template<typename FieldValueType, typename AssemblyType>
VolumeField<FieldValueType> GaussGreenDiv<FieldValueType, AssemblyType>::div(
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff operatorScaling
) const
{
    std::string name = "div(" + faceFlux.name + "," + phi.name + ")";
    VolumeField<FieldValueType> divPhi(
        this->exec_,
        name,
        this->mesh_,
        createCalculatedBCs<VolumeBoundary<FieldValueType>>(this->mesh_)
    );
    NeoN::fill(divPhi.internalVector(), zero<FieldValueType>());
    NeoN::fill(divPhi.boundaryData().value(), zero<FieldValueType>());
    computeDivExp<FieldValueType>(
        faceFlux,
        phi,
        surfaceInterpolation_,
        divPhi.internalVector(),
        operatorScaling,
        this->loopStrategy_
    );
    return divPhi;
}

template<typename FieldValueType, typename AssemblyType>
void GaussGreenDiv<FieldValueType, AssemblyType>::div(
    VolumeField<FieldValueType>& divPhi,
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff operatorScaling
) const
{
    computeDivExp<FieldValueType>(
        faceFlux,
        phi,
        surfaceInterpolation_,
        divPhi.internalVector(),
        operatorScaling,
        this->loopStrategy_
    );
}

template<typename FieldValueType, typename AssemblyType>
void GaussGreenDiv<FieldValueType, AssemblyType>::div(
    Vector<FieldValueType>& divPhi,
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff operatorScaling
) const
{
    computeDivExp<FieldValueType>(
        faceFlux, phi, surfaceInterpolation_, divPhi, operatorScaling, this->loopStrategy_
    );
}

/* @brief adds the deferred gradient correction of a corrected scheme (e.g. linearUpwind) to the
** linear-system rhs, i.e. the discrete -operatorScaling * sum_f F_f corr_f per cell. This mirrors
** OpenFOAM's `fvm += fvc::surfaceIntegrate(faceFlux*correction)`: interpolate()=weighted value +
** correction(), the weighted part is assembled implicitly and the correction is an explicit source.
** Physical boundary correction is zero (uncorrected patches); processor faces are cut internal
** faces and DO contribute via the proc slots filled by correction().
*/
template<typename FieldValueType, typename AssemblyType>
void addDivCorrectionToRhs(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& faceFlux,
    const SurfaceField<FieldValueType>& correction,
    const dsl::Coeff operatorScaling,
    const LoopStrategy loopStrategy
)
{
    const auto& mesh = correction.mesh();
    const auto exec = correction.exec();

    const auto [fluxV, corrV] = views(faceFlux.internalVector(), correction.internalVector());
    const auto atomic = atomicOps(exec);
    auto rhs = ls.rhs().view();

    // sum_f F_f corr_f distributes +F corr to the owner and -F corr to the neighbour
    // (S_f points owner -> neighbour); the term is known so it moves to the rhs negated.
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        rhs,
        NEON_LAMBDA(const localIdx facei, const localIdx celli, const bool isOwner) {
            const scalar sign = isOwner ? scalar(-1) : scalar(1);
            return FieldValueType(fluxV[facei] * corrV[facei] * (sign * operatorScaling[celli]));
        },
        "addDivCorrectionToRhs"
    );

    // Processor faces: each is a cut internal face whose owner is local. correction() fills the
    // proc slots with the shared-face correction (same value on both ranks), so the owner-only
    // contribution -operatorScaling * F_own * corr reproduces the global internal-face rhs:
    // the neighbour rank adds the matching +F (its F is -F_own) for the same cell on its side.
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto nBoundaryFaces = mesh.nBoundaryFaces();
        const auto [bFluxV, bCorrV, bOwnV, bNormalSignV] = views(
            faceFlux.boundaryData().value(),
            correction.boundaryData().value(),
            mesh.boundaryMesh().faceOwners(),
            mesh.boundaryMesh().weights()
        );
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                const auto bcfacei = nBoundaryFaces + procFacei;
                const auto own = bOwnV[bcfacei];
                // outward flux from the local owner is sign(normalSign) * F; the +F corr owner
                // share of the global internal face is -operatorScaling * outwardFlux * corr.
                const scalar outwardFlux =
                    bNormalSignV[bcfacei] > scalar(0) ? bFluxV[bcfacei] : -bFluxV[bcfacei];
                const FieldValueType contrib = outwardFlux * bCorrV[bcfacei];
                atomic(rhs[own]) -= operatorScaling[own] * contrib;
            },
            "addDivCorrectionToRhsProc"
        );
    }
}

template<typename FieldValueType, typename AssemblyType>
void GaussGreenDiv<FieldValueType, AssemblyType>::div(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& faceFlux,
    const VolumeField<FieldValueType>& phi,
    const dsl::Coeff operatorScaling
) const
{
    // TODO boundary weights should be separate so that we can start internal assembly
    const auto weights = surfaceInterpolation_.weight(faceFlux, phi);
    computeDivIntImp(ls, faceFlux, phi, weights, operatorScaling, this->loopStrategy_);
    computeDivBoundImpl(ls, faceFlux, phi, weights, operatorScaling);
    computeDivProcBoundImpl(ls, faceFlux, phi, weights, operatorScaling);

    // Deferred correction for corrected schemes (e.g. linearUpwind): the implicit matrix uses the
    // upwind weights above, the gradient correction is added explicitly to the rhs.
    if (surfaceInterpolation_.corrected())
    {
        SurfaceField<FieldValueType> correction(
            phi.exec(),
            "divCorrection",
            phi.mesh(),
            createCalculatedBCs<SurfaceBoundary<FieldValueType>>(phi.mesh())
        );
        surfaceInterpolation_.correction(faceFlux, phi, correction);
        addDivCorrectionToRhs(ls, faceFlux, correction, operatorScaling, this->loopStrategy_);
    }
}

template class GaussGreenDiv<scalar>;
template class GaussGreenDiv<Vec3>;
template class GaussGreenDiv<Vec3, scalar>;

template void addDivCorrectionToRhs(
    la::LinearSystem<scalar, scalar>&,
    const SurfaceField<scalar>&,
    const SurfaceField<scalar>&,
    const dsl::Coeff,
    const LoopStrategy
);
template void addDivCorrectionToRhs(
    la::LinearSystem<Vec3, Vec3>&,
    const SurfaceField<scalar>&,
    const SurfaceField<Vec3>&,
    const dsl::Coeff,
    const LoopStrategy
);
template void addDivCorrectionToRhs(
    la::LinearSystem<scalar, Vec3>&,
    const SurfaceField<scalar>&,
    const SurfaceField<Vec3>&,
    const dsl::Coeff,
    const LoopStrategy
);

};
