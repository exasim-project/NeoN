// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/faceNormalGradient.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/uncorrected.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include <Kokkos_Core.hpp>

#include <functional>


namespace NeoN::finiteVolume::cellCentred
{

/* @brief limiter of the corrected scheme: the full non-orthogonal correction */
struct UnlimitedCorrection
{
    template<typename ValueType>
    NEON_INLINE_FUNCTION scalar operator()(const ValueType&, const ValueType&) const
    {
        return scalar(1);
    }
};

/* @brief limiter that bounds the correction relative to the orthogonal part, on magnitudes */
struct LimitedCorrection
{
    scalar limitCoeff;

    template<typename ValueType>
    NEON_INLINE_FUNCTION scalar operator()(const ValueType& ortho, const ValueType& corr) const
    {
        const scalar absCorr = mag(corr);
        return (absCorr > scalar(0)) ? Kokkos::min(
                   limitCoeff * mag(ortho) / ((scalar(1) - limitCoeff) * absCorr + ROOTVSMALL),
                   scalar(1)
               )
                                     : scalar(1);
    }
};

/* @brief adds the non-orthogonal correction limiter(ortho, corr) * corr to the internal and
 * processor faces, with corr = corrVec . interpolate(grad(volField)) and the uncorrected gradient
 * ortho. The correction is zero on physical boundary faces. Instantiated for UnlimitedCorrection
 * and LimitedCorrection.
 */
template<typename ValueType, typename Limiter>
void addNonOrthCorrection(
    const VolumeField<ValueType>& volField,
    const GeometryScheme& geometryScheme,
    const Limiter limiter,
    SurfaceField<ValueType>& surfaceField
);

template<typename ValueType>
class Corrected :
    public FaceNormalGradientFactory<ValueType>::template Register<Corrected<ValueType>>
{
    using Base = FaceNormalGradientFactory<ValueType>::template Register<Corrected<ValueType>>;

public:

    Corrected(const Executor& exec, const UnstructuredMesh& mesh, Input)
        : Base(exec, mesh), geometryScheme_(GeometryScheme::readOrCreate(mesh)) {};

    Corrected(const Executor& exec, const UnstructuredMesh& mesh)
        : Base(exec, mesh), geometryScheme_(GeometryScheme::readOrCreate(mesh)) {};

    static std::string name() { return "corrected"; }

    static std::string doc()
    {
        return "Corrected face normal gradient with explicit non-orthogonality correction";
    }

    static std::string schema() { return "none"; }

    virtual void faceNormalGrad(
        const VolumeField<ValueType>& volField, SurfaceField<ValueType>& surfaceField
    ) const override
    {
        computeFaceNormalGrad(volField, geometryScheme_, surfaceField);
        addNonOrthCorrection(volField, *geometryScheme_, UnlimitedCorrection {}, surfaceField);
    }

    virtual const SurfaceField<scalar>& deltaCoeffs() const override
    {
        return geometryScheme_->nonOrthDeltaCoeffs();
    }

    bool hasImplicitCorrection() const override { return true; }

    virtual void implicitCorrection(
        const VolumeField<ValueType>& phi, SurfaceField<ValueType>& corrField
    ) const override
    {
        fill(corrField.internalVector(), zero<ValueType>());
        fill(corrField.boundaryData().value(), zero<ValueType>());
        addNonOrthCorrection(phi, *geometryScheme_, UnlimitedCorrection {}, corrField);
    }

    std::unique_ptr<FaceNormalGradientFactory<ValueType>> clone() const override
    {
        return std::make_unique<Corrected>(*this);
    }

private:

    const std::shared_ptr<GeometryScheme> geometryScheme_;
};

// Instantiated in corrected.cpp, so includers do not compile the members again.
extern template class Corrected<scalar>;
extern template class Corrected<Vec3>;

} // namespace NeoN
