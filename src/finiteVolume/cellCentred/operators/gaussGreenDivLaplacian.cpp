// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>

#include "NeoN/core/atomicOps.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/faceNormalGradient.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDivLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDiv.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/boundedDiv.hpp"
#include "NeoN/linearAlgebra/meshIterationStrategies.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/tokenList.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/dsl/operator.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surfaceBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/matrix.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief the coefficients of the internal and processor faces, or of the processor faces only if
 * the cell-based kernel has assembled the internal faces.
 *
 * A processor face couples its owner to a ghost cell, whose column lives in the non-local block:
 * the face writes the owner diagonal and the non-local entry, and records the diagonal part in the
 * boundary matrix so removeBoundaryContributions can take it out again.
 */
template<typename FieldValueType, typename AssemblyType>
void computeDivLaplacianFacesImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& phi,
    const SurfaceField<scalar>& gamma,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient,
    const dsl::Coeff coeffA,
    const dsl::Coeff coeffB
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto faces = ghostFaceAddressing(mesh);
    const bool cellBased =
        dynamic_cast<la::CellBasedIterator*>(ls.getMeshIterator()->get().get()) != nullptr;
    const auto firstFace = cellBased ? faces.nInternalFaces : localIdx {0};
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto [gammaV, deltaV, phiV, magFaceAreaV] = views(
        gamma.internalVector(),
        faceNormalGradient.deltaCoeffs().internalVector(),
        phi.internalVector(),
        mesh.faceAreas()
    );
    const auto [bGammaV, bDeltaV, bPhiV, bMagFaceAreaV] = views(
        gamma.boundaryData().value(),
        faceNormalGradient.deltaCoeffs().boundaryData().value(),
        phi.boundaryData().value(),
        mesh.boundaryMesh().faceAreas()
    );
    auto [values, nonLocalValues, bndDiagValues] =
        views(ls.matrix().values(), ls.offDiagonalMatrix().values(), ls.boundaryMatrix().values());
    const auto rowOrder = mesh.boundaryMesh().getRowOrderWriteIndex().view();

    parallelFor(
        phi.exec(),
        {firstFace, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            const auto own = faces.owner(facei);
            const auto nei = faces.neighbour(facei);

            const auto fluxDiv = faces.flux(phiV, bPhiV, facei);
            const auto weight = (fluxDiv >= 0) ? 1.0 : 0.0;
            const auto fluxLap = faces.face(deltaV, bDeltaV, facei)
                               * faces.face(gammaV, bGammaV, facei)
                               * faces.face(magFaceAreaV, bMagFaceAreaV, facei);

            auto coeffOwnA = coeffA[own];
            auto coeffOwnB = coeffB[own];

            // upper triangular (own row, nei col)
            auto valueB =
                ((1.0 - weight) * coeffOwnA * fluxDiv + coeffOwnB * fluxLap) * one<AssemblyType>();

            if (faces.isGhost(nei))
            {
                const auto diagValue =
                    (-weight * coeffOwnA * fluxDiv + coeffOwnB * fluxLap) * one<AssemblyType>();
                Kokkos::atomic_sub(&values[ma.diagIdx(own)], diagValue);
                bndDiagValues[faces.bFace(facei)] += diagValue;
                nonLocalValues[rowOrder[facei - faces.nInternalFaces]] += valueB;
                return;
            }

            auto coeffNeiA = coeffA[nei];
            auto coeffNeiB = coeffB[nei];

            // lower triangular (nei row, own col)
            auto valueA =
                (-weight * coeffNeiA * fluxDiv + coeffNeiB * fluxLap) * one<AssemblyType>();
            values[ma.lowerIdx(nei, facei)] += valueA;
            atomic(values[ma.diagIdx(own)]) -= valueA;

            values[ma.upperIdx(own, facei)] += valueB;
            atomic(values[ma.diagIdx(nei)]) -= valueB;
        },
        "computeGaussGreenDivLaplacianFaceCoefficients"
    );
}

template<typename FieldValueType, typename AssemblyType>
static void computeDivLaplacianIntCellBasedImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const VolumeField<FieldValueType>& /*U*/,
    const SurfaceField<scalar>& phi,
    const SurfaceField<scalar>& gamma,
    const SurfaceInterpolation<FieldValueType>& /*divSurfInterp*/,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient,
    const dsl::Coeff coeffA,
    const dsl::Coeff coeffB
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    auto iterator = std::dynamic_pointer_cast<la::CellBasedIterator>(ls.getMeshIterator()->get());

    const auto [phiV, gammaV, deltaV, magFaceAreaV] = views(
        phi.internalVector(),
        gamma.internalVector(),
        faceNormalGradient.deltaCoeffs().internalVector(),
        mesh.faceAreas()
    );

    auto cellBasedData = iterator->getCellBasedData();
    NF_ASSERT(
        cellBasedData != nullptr,
        "CellBasedData not initialized - call setComputeCellBasedData before invoking the "
        "cell-based kernel"
    );
    auto [cellFacesValues, cellFacesSegments] = cellBasedData->cellFaces.views();
    auto faceSignV = cellBasedData->faceSign.view();
    auto matrixColumnIdxV = cellBasedData->matrixColumnIdx.view();

    auto values = ls.matrix().values().view();

    parallelFor(
        exec,
        {0, iterator->size()},
        NEON_LAMBDA(const localIdx celli) {
            auto diagValue = zero<AssemblyType>();
            const auto numFaces = cellFacesSegments[celli + 1] - cellFacesSegments[celli];
            const auto startIdx = cellFacesSegments[celli];
            const auto cellCoeffA = coeffA[celli];
            const auto cellCoeffB = coeffB[celli];

            for (localIdx i = 0; i < numFaces; ++i)
            {
                const auto faceIdx = cellFacesValues[startIdx + i];
                const auto sign = faceSignV[startIdx + i];

                // upwind weight: 1 if flux leaves owner (flux > 0), 0 otherwise
                const auto flux = phiV[faceIdx];
                const auto w = (flux >= 0) ? scalar(1) : scalar(0);

                // Laplacian face coefficient: δ_f · γ_f · |S_f|
                const auto fluxLap = deltaV[faceIdx] * gammaV[faceIdx] * magFaceAreaV[faceIdx];

                AssemblyType offDiag;
                AssemblyType diagContrib;

                if (sign > 0) // celli is owner: off-diagonal is upper triangular entry
                {
                    offDiag = (flux * (1.0 - w) * cellCoeffA + fluxLap * cellCoeffB)
                            * one<AssemblyType>();
                    diagContrib =
                        (flux * w * cellCoeffA - fluxLap * cellCoeffB) * one<AssemblyType>();
                }
                else // celli is neighbor: off-diagonal is lower triangular entry
                {
                    offDiag = (-flux * w * cellCoeffA + fluxLap * cellCoeffB) * one<AssemblyType>();
                    diagContrib = (-flux * (1.0 - w) * cellCoeffA - fluxLap * cellCoeffB)
                                * one<AssemblyType>();
                }

                values[matrixColumnIdxV[startIdx + i]] += offDiag;
                diagValue += diagContrib;
            }

            values[ma.diagIdx(celli)] += diagValue;
        },
        "computeDivLaplacianIntCellBasedImpl::cellLoop"
    );
}

template<typename FieldValueType, typename AssemblyType>
void computeDivLaplacianBoundImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const VolumeField<FieldValueType>& u,
    const SurfaceField<scalar>& phi,
    const SurfaceField<scalar>& gamma,
    const SurfaceInterpolation<FieldValueType>& /*divSurfInterp*/,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient,
    const dsl::Coeff coeffA,
    const dsl::Coeff coeffB
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto [bPhiV, bGammaV, bDeltaV, bMagSf, surfFaceCells] = views(
        phi.boundaryData().value(),
        gamma.boundaryData().value(),
        faceNormalGradient.deltaCoeffs().boundaryData().value(),
        mesh.boundaryMesh().faceAreas(),
        mesh.boundaryMesh().faceOwners()
    );

    const auto [refGradient, valueFraction, refValue, deltaCoeffsA] = views(
        u.boundaryData().refGrad(),
        u.boundaryData().valueFraction(),
        u.boundaryData().refValue(),
        mesh.boundaryMesh().deltaCoeffs()
    );

    const auto atomic = atomicOps(exec);
    auto values = ls.matrix().values().view();
    auto rhs = ls.rhs().view();
    auto bRhs = ls.boundaryRhs().view();
    auto bValues = ls.boundaryMatrix().values().view();

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = surfFaceCells[bfi];
            auto coeffAOwn = coeffA[own];
            auto coeffBOwn = coeffB[own];

            auto fluxDiv = bPhiV[bfi];
            auto fluxLap = bGammaV[bfi] * bMagSf[bfi];

            auto valFrac1 = valueFraction[bfi];
            auto valFrac2 = 1.0 - valFrac1;

            // the face value on a physical boundary is the patch value for either flow direction,
            // so the upwind boundary weight is 1, as in the un-fused upwind div (and OpenFOAM)
            const auto bweights = scalar(1);

            auto valueDiv = -bweights * coeffAOwn * fluxDiv * valFrac2;
            auto valueLap = bDeltaV[bfi] * coeffBOwn * fluxLap * valFrac1;
            auto valueA = (valueDiv + valueLap) * one<AssemblyType>();

            atomic(values[ma.diagIdx(own)]) -= valueA;
            bValues[bfi] += valueA;

            // div rhs
            // both known parts of the face value are convected by the face flux
            auto valueRhsA = bweights * fluxDiv * coeffAOwn
                           * (valFrac1 * refValue[bfi]
                              + valFrac2 * refGradient[bfi] * (1.0 / deltaCoeffsA[bfi]));
            // lap rhs
            auto valueRhsB =
                fluxLap * coeffBOwn
                * (valFrac1 * refValue[bfi] * bDeltaV[bfi] + valFrac2 * refGradient[bfi]);

            atomic(rhs[own]) -= valueRhsA;
            atomic(rhs[own]) -= valueRhsB;
            bRhs[bfi] += valueRhsA + valueRhsB;
        },
        "computeInterfaceGaussGreenDivLaplacianCoefficients"
    );
}

template<typename ValueType>
GaussGreenDivLaplacian<ValueType>::GaussGreenDivLaplacian(
    const Executor& exec, Dictionary divConfig, Dictionary lapConfig
)
    : dsl::OperatorMixin<VolumeField<ValueType>>(
        exec,
        dsl::Coeff(1.0),
        divConfig.get<detail::RefHolder<VolumeField<ValueType>>>("field").c,
        dsl::Operator::Type::Implicit
    ),
      coeffA_(divConfig.get<detail::RefHolder<dsl::Coeff>>("coeff").c),
      coeffB_(lapConfig.get<detail::RefHolder<dsl::Coeff>>("coeff").c),
      gamma_(lapConfig.get<detail::RefHolder<SurfaceField<scalar>>>("gamma").c),
      flux_(divConfig.get<detail::RefHolder<SurfaceField<scalar>>>("flux").c)
{}

template<typename ValueType>
void GaussGreenDivLaplacian<ValueType>::explicitOperation(Vector<ValueType>& /*source*/) const
{}

template<typename ValueType>
void GaussGreenDivLaplacian<ValueType>::implicitOperation(la::LinearSystem<ValueType>& ls) const
{
    if (auto* cellIter = dynamic_cast<la::CellBasedIterator*>(ls.getMeshIterator()->get().get()))
    {
        if (!cellIter->getCellBasedData())
        {
            cellIter->setComputeCellBasedData(
                this->getVector().mesh(), ls.matrix().sparsity(), ls.faceToMatrixAddress()
            );
        }
        computeDivLaplacianIntCellBasedImpl(
            ls,
            this->getVector(),
            flux_,
            gamma_,
            *divSurfaceInterpolation_,
            *faceNormalGradient_,
            coeffA_,
            coeffB_
        );
    }
    computeDivLaplacianFacesImpl(ls, flux_, gamma_, *faceNormalGradient_, coeffA_, coeffB_);
    computeLaplacianNonOrthCorrImpl(ls, gamma_, this->getVector(), coeffB_, *faceNormalGradient_);
    computeDivLaplacianBoundImpl(
        ls,
        this->getVector(),
        flux_,
        gamma_,
        *divSurfaceInterpolation_,
        *faceNormalGradient_,
        coeffA_,
        coeffB_
    );
    // Deferred correction for a corrected div scheme (e.g. linearUpwind): the fused matrix uses
    // upwind div weights, the gradient correction is added explicitly to the rhs (internal + proc).
    if (divSurfaceInterpolation_->corrected())
    {
        const auto& mesh = this->getVector().mesh();
        SurfaceField<ValueType> correction(
            this->getVector().exec(),
            "divCorrection",
            mesh,
            createCalculatedBCs<SurfaceBoundary<ValueType>>(mesh)
        );
        divSurfaceInterpolation_->correction(flux_, this->getVector(), correction);
        addDivCorrectionToRhs(ls, flux_, correction, coeffA_);
    }

    // Bounded-convection Sp diagonal term for a `bounded` div scheme (same as BoundedDiv::div).
    if (bounded_)
    {
        applyBoundedDivDiagonal(ls, flux_, this->getVector().mesh(), coeffA_);
    }
}

template<typename ValueType>
void GaussGreenDivLaplacian<ValueType>::implicitOperation(la::LinearSystem<scalar, ValueType>& ls
) const
    requires(!std::is_same_v<ValueType, scalar>)
{
    if (auto* cellIter = dynamic_cast<la::CellBasedIterator*>(ls.getMeshIterator()->get().get()))
    {
        if (!cellIter->getCellBasedData())
        {
            cellIter->setComputeCellBasedData(
                this->getVector().mesh(), ls.matrix().sparsity(), ls.faceToMatrixAddress()
            );
        }
        computeDivLaplacianIntCellBasedImpl<ValueType, scalar>(
            ls,
            this->getVector(),
            flux_,
            gamma_,
            *divSurfaceInterpolation_,
            *faceNormalGradient_,
            coeffA_,
            coeffB_
        );
    }
    computeDivLaplacianFacesImpl<ValueType, scalar>(
        ls, flux_, gamma_, *faceNormalGradient_, coeffA_, coeffB_
    );
    computeLaplacianNonOrthCorrImpl<ValueType, scalar>(
        ls, gamma_, this->getVector(), coeffB_, *faceNormalGradient_
    );
    computeDivLaplacianBoundImpl<ValueType, scalar>(
        ls,
        this->getVector(),
        flux_,
        gamma_,
        *divSurfaceInterpolation_,
        *faceNormalGradient_,
        coeffA_,
        coeffB_
    );
    // implicit slip/symmetry: per-component diagonal, as in the un-fused Laplacian
    computeLaplacianImplicitTransformDiagImpl<ValueType, scalar>(
        ls, gamma_, this->getVector(), coeffB_, *faceNormalGradient_
    );

    // Deferred correction for a corrected div scheme (e.g. linearUpwind), scalar-matrix / Vec3-rhs.
    if (divSurfaceInterpolation_->corrected())
    {
        const auto& mesh = this->getVector().mesh();
        SurfaceField<ValueType> correction(
            this->getVector().exec(),
            "divCorrection",
            mesh,
            createCalculatedBCs<SurfaceBoundary<ValueType>>(mesh)
        );
        divSurfaceInterpolation_->correction(flux_, this->getVector(), correction);
        addDivCorrectionToRhs(ls, flux_, correction, coeffA_);
    }

    // Bounded-convection Sp diagonal term for a `bounded` div scheme (same as BoundedDiv::div).
    if (bounded_)
    {
        applyBoundedDivDiagonal(ls, flux_, this->getVector().mesh(), coeffA_);
    }
}

template<typename ValueType>
void GaussGreenDivLaplacian<ValueType>::read(const Input& input)
{
    const UnstructuredMesh& mesh = this->field_.mesh();
    TokenList laplTokens;
    TokenList divTokens;
    if (std::holds_alternative<Dictionary>(input))
    {
        auto dict = std::get<Dictionary>(input);
        std::string lapSchemeName = "laplacian(" + gamma_.name + "," + this->field_.name + ")";
        std::string divSchemeName = "div(" + flux_.name + "," + this->getVector().name + ")";
        laplTokens = dict.subDict("laplacianSchemes").get<NeoN::TokenList>(lapSchemeName);
        divTokens = dict.subDict("divSchemes").get<NeoN::TokenList>(divSchemeName);
    }
    else
    {
        NF_ERROR_EXIT("only dictionary input supported");
    }
    laplTokens.remove(0);

    // An OpenFOAM div scheme may carry a leading `bounded` prefix (the boundedness term
    // Sp(fvc::div(phi), psi)); strip it before the mandatory `Gauss` keyword and record it so
    // implicitOperation emits the same bounding diagonal term as the un-fused BoundedDiv wrapper.
    // Always re-derived (not just set on match) so a second read() with a different scheme can't
    // leave a stale true from an earlier call.
    bounded_ = divTokens.size() > 0 && divTokens.get<std::string>(0) == "bounded";
    if (bounded_)
    {
        divTokens.remove(0);
    }
    divTokens.remove(0);

    // Accept the cell-limited vector variant `linearUpwindV` alongside `linearUpwind`; both map to
    // the linearUpwind interpolation (SurfaceInterpolation registers "linearUpwindV" for the
    // CellLimited case).
    const auto divScheme = divTokens.get<std::string>(0);
    if (divScheme != "upwind" && divScheme != "linearUpwind" && divScheme != "linearUpwindV")
    {
        NF_ERROR_EXIT(
            "GaussGreenDivLaplacian only supports 'Gauss upwind', 'Gauss linearUpwind' or "
            "'Gauss linearUpwindV' for divSchemes, got: Gauss "
            << divScheme
        );
    }
    divSurfaceInterpolation_ =
        std::make_shared<SurfaceInterpolation<ValueType>>(this->field_.exec(), mesh, divTokens);
    laplTokens.remove(0);
    faceNormalGradient_ =
        std::make_shared<FaceNormalGradient<ValueType>>(this->field_.exec(), mesh, laplTokens);
}

template<typename ValueType>
std::string GaussGreenDivLaplacian<ValueType>::getName() const
{
    return "FusedDivLapOperator";
}

template<typename ValueType>
Dictionary GaussGreenDivLaplacian<ValueType>::getConfig() const
{
    return {};
}

template class GaussGreenDivLaplacian<scalar>;
template class GaussGreenDivLaplacian<Vec3>;

template void computeDivLaplacianFacesImpl<scalar>(
    la::LinearSystem<scalar, scalar>&,
    const SurfaceField<scalar>&,
    const SurfaceField<scalar>&,
    const FaceNormalGradient<scalar>&,
    const dsl::Coeff,
    const dsl::Coeff
);
template void computeDivLaplacianFacesImpl<Vec3>(
    la::LinearSystem<Vec3, Vec3>&,
    const SurfaceField<scalar>&,
    const SurfaceField<scalar>&,
    const FaceNormalGradient<Vec3>&,
    const dsl::Coeff,
    const dsl::Coeff
);

template void computeDivLaplacianBoundImpl<scalar>(
    la::LinearSystem<scalar, scalar>&,
    const VolumeField<scalar>&,
    const SurfaceField<scalar>&,
    const SurfaceField<scalar>&,
    const SurfaceInterpolation<scalar>&,
    const FaceNormalGradient<scalar>&,
    const dsl::Coeff,
    const dsl::Coeff
);
template void computeDivLaplacianBoundImpl<Vec3>(
    la::LinearSystem<Vec3, Vec3>&,
    const VolumeField<Vec3>&,
    const SurfaceField<scalar>&,
    const SurfaceField<scalar>&,
    const SurfaceInterpolation<Vec3>&,
    const FaceNormalGradient<Vec3>&,
    const dsl::Coeff,
    const dsl::Coeff
);

} // namespace NeoN::finiteVolume::cellCentred
