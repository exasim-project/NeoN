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
#include "NeoN/finiteVolume/cellCentred/operators/accumulateFaces.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDiv.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/boundedDiv.hpp"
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
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename FieldValueType, typename AssemblyType>
void computeDivLaplacianIntImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& phi,
    const SurfaceField<scalar>& gamma,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient,
    const dsl::Coeff coeffA,
    const dsl::Coeff coeffB,
    const LoopStrategy loopStrategy
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto [phiV, gammaV, deltaV, magFaceAreaV] = views(
        phi.internalVector(),
        gamma.internalVector(),
        faceNormalGradient.deltaCoeffs().internalVector(),
        mesh.faceAreas()
    );

    auto values = ls.matrix().values().view();

    // Upwind div (weight w = 1 if the flux leaves the owner) plus Laplacian face coefficient
    // δ_f · γ_f · |S_f|. Each cell writes the off-diagonal entry of the face in its own row
    // (owner -> upper, neighbour -> lower) and accumulates its diagonal, both scaled by its own
    // operator coefficients.
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        values,
        NEON_LAMBDA(const localIdx facei, const localIdx celli, const bool isOwner) {
            const auto flux = phiV[facei];
            const auto w = (flux >= 0) ? scalar(1) : scalar(0);
            const auto fluxLap = deltaV[facei] * gammaV[facei] * magFaceAreaV[facei];
            const auto cellCoeffA = coeffA[celli];
            const auto cellCoeffB = coeffB[celli];
            if (isOwner)
            {
                values[ma.upperIdx(celli, facei)] +=
                    (flux * (1.0 - w) * cellCoeffA + fluxLap * cellCoeffB) * one<AssemblyType>();
                return AssemblyType(
                    (flux * w * cellCoeffA - fluxLap * cellCoeffB) * one<AssemblyType>()
                );
            }
            values[ma.lowerIdx(celli, facei)] +=
                (-flux * w * cellCoeffA + fluxLap * cellCoeffB) * one<AssemblyType>();
            return AssemblyType(
                (-flux * (1.0 - w) * cellCoeffA - fluxLap * cellCoeffB) * one<AssemblyType>()
            );
        },
        "computeLocalGaussGreenDivLaplacianCoefficients",
        MatrixDiagIndex {ma}
    );
}

template<typename FieldValueType, typename AssemblyType>
static void computeDivLaplacianBoundImpl(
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

template<typename FieldValueType, typename AssemblyType>
static void computeDivLaplacianProcBoundImpl(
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
    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();

    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces == 0) return;

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto [bPhiV, bGammaV, bDeltaCoeffs, bMagSf, boundaryFaceOwner, isOwner] = views(
        phi.boundaryData().value(),
        gamma.boundaryData().value(),
        faceNormalGradient.deltaCoeffs().boundaryData().value(),
        mesh.boundaryMesh().faceAreas(),
        mesh.boundaryMesh().faceOwners(),
        mesh.boundaryMesh().weights()
    );

    auto bOffValues = ls.offDiagonalMatrix().values().view();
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
            auto ownCoeffA = coeffA[cell];
            auto ownCoeffB = coeffB[cell];

            // Laplacian contribution
            auto lapFlux = bGammaV[bcfacei] * bMagSf[bcfacei] * bDeltaCoeffs[bcfacei];
            auto lapValue = lapFlux * ownCoeffB * one<AssemblyType>();

            // Div upwind contribution
            auto isOwnerFace = isOwner[bcfacei] > 0.0;
            auto sign = isOwnerFace ? scalar(-1) : scalar(1);
            auto bFlux = bPhiV[bcfacei];
            auto weight = isOwnerFace ? (bFlux >= 0 ? scalar(1) : scalar(0))
                                      : (bFlux >= 0 ? scalar(0) : scalar(1));
            auto divDiag = sign * weight * bFlux * ownCoeffA * one<AssemblyType>();
            auto divOffDiag =
                -sign * (scalar(1) - weight) * bFlux * ownCoeffA * one<AssemblyType>();

            auto diagValue = divDiag + lapValue;
            atomic(values[ma.diagIdx(cell)]) -= diagValue;
            bndDiagValues[bcfacei] += diagValue;
            bOffValues[rowOrderV[procFacei]] += divOffDiag + lapValue;
        },
        "computeProcInterfaceGaussGreenDivLaplacianCoefficients"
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
    computeDivLaplacianIntImpl(
        ls, flux_, gamma_, *faceNormalGradient_, coeffA_, coeffB_, loopStrategy_
    );
    computeLaplacianNonOrthCorrImpl(
        ls, gamma_, this->getVector(), coeffB_, *faceNormalGradient_, loopStrategy_
    );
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
    computeDivLaplacianProcBoundImpl(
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
        addDivCorrectionToRhs(ls, flux_, correction, coeffA_, loopStrategy_);
    }

    // Bounded-convection Sp diagonal term for a `bounded` div scheme (same as BoundedDiv::div).
    if (bounded_)
    {
        applyBoundedDivDiagonal(ls, flux_, this->getVector().mesh(), coeffA_, loopStrategy_);
    }
}

template<typename ValueType>
void GaussGreenDivLaplacian<ValueType>::implicitOperation(la::LinearSystem<scalar, ValueType>& ls
) const
    requires(!std::is_same_v<ValueType, scalar>)
{
    computeDivLaplacianIntImpl<ValueType, scalar>(
        ls, flux_, gamma_, *faceNormalGradient_, coeffA_, coeffB_, loopStrategy_
    );
    computeLaplacianNonOrthCorrImpl<ValueType, scalar>(
        ls, gamma_, this->getVector(), coeffB_, *faceNormalGradient_, loopStrategy_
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
    computeDivLaplacianProcBoundImpl<ValueType, scalar>(
        ls,
        this->getVector(),
        flux_,
        gamma_,
        *divSurfaceInterpolation_,
        *faceNormalGradient_,
        coeffA_,
        coeffB_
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
        addDivCorrectionToRhs(ls, flux_, correction, coeffA_, loopStrategy_);
    }

    // Bounded-convection Sp diagonal term for a `bounded` div scheme (same as BoundedDiv::div).
    if (bounded_)
    {
        applyBoundedDivDiagonal(ls, flux_, this->getVector().mesh(), coeffA_, loopStrategy_);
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
        // a strategy keyword on the div entry wins over one on the laplacian entry, which wins
        // over the global loopStrategy
        const auto lapStrategy = extractLoopStrategy(laplTokens, readLoopStrategy(dict));
        loopStrategy_ = extractLoopStrategy(divTokens, lapStrategy);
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

#define NF_INSTANTIATE_DIV_LAPLACIAN_INT(FieldValueType, AssemblyType)                             \
    template void computeDivLaplacianIntImpl<FieldValueType, AssemblyType>(                        \
        la::LinearSystem<AssemblyType, FieldValueType>&,                                           \
        const SurfaceField<scalar>&,                                                               \
        const SurfaceField<scalar>&,                                                               \
        const FaceNormalGradient<FieldValueType>&,                                                 \
        const dsl::Coeff,                                                                          \
        const dsl::Coeff,                                                                          \
        const LoopStrategy                                                                         \
    )

NF_INSTANTIATE_DIV_LAPLACIAN_INT(scalar, scalar);
NF_INSTANTIATE_DIV_LAPLACIAN_INT(Vec3, Vec3);
NF_INSTANTIATE_DIV_LAPLACIAN_INT(Vec3, scalar);

} // namespace NeoN::finiteVolume::cellCentred
