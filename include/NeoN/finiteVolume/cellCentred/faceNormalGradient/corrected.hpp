// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/faceNormalGradient.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/uncorrected.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include <Kokkos_Core.hpp>

#include <memory>
#include <string>


namespace NeoN::finiteVolume::cellCentred
{

/* @brief limiter of the corrected scheme: the full non-orthogonal correction */
struct UnlimitedCorrection
{
    static std::string name() { return "corrected"; }

    static std::string doc()
    {
        return "Corrected face normal gradient with explicit non-orthogonality correction";
    }

    static UnlimitedCorrection read(const Input&) { return {}; }

    template<typename ValueType>
    NEON_INLINE_FUNCTION scalar operator()(const ValueType&, const ValueType&) const
    {
        return scalar(1);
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

/* @brief face normal gradient: the uncorrected gradient plus the correction the Limiter admits */
template<typename ValueType, typename Limiter>
class CorrectedScheme :
    public FaceNormalGradientFactory<ValueType>::template Register<
        CorrectedScheme<ValueType, Limiter>>
{
    using Base = FaceNormalGradientFactory<ValueType>::template Register<
        CorrectedScheme<ValueType, Limiter>>;

public:

    CorrectedScheme(const Executor& exec, const UnstructuredMesh& mesh, const Input& input)
        : Base(exec, mesh), geometryScheme_(GeometryScheme::readOrCreate(mesh)),
          limiter_(Limiter::read(input)) {};

    CorrectedScheme(const Executor& exec, const UnstructuredMesh& mesh)
        : Base(exec, mesh), geometryScheme_(GeometryScheme::readOrCreate(mesh)), limiter_() {};

    static std::string name() { return Limiter::name(); }

    static std::string doc() { return Limiter::doc(); }

    static std::string schema() { return "none"; }

    virtual void faceNormalGrad(
        const VolumeField<ValueType>& volField, SurfaceField<ValueType>& surfaceField
    ) const override
    {
        computeFaceNormalGrad(volField, geometryScheme_, surfaceField);
        addNonOrthCorrection(volField, *geometryScheme_, limiter_, surfaceField);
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
        addNonOrthCorrection(phi, *geometryScheme_, limiter_, corrField);
    }

    std::unique_ptr<FaceNormalGradientFactory<ValueType>> clone() const override
    {
        return std::make_unique<CorrectedScheme>(*this);
    }

private:

    const std::shared_ptr<GeometryScheme> geometryScheme_;
    Limiter limiter_;
};

template<typename ValueType>
using Corrected = CorrectedScheme<ValueType, UnlimitedCorrection>;

// Instantiated in corrected.cpp, so includers do not compile the members again.
extern template class CorrectedScheme<scalar, UnlimitedCorrection>;
extern template class CorrectedScheme<Vec3, UnlimitedCorrection>;

} // namespace NeoN
