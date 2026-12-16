// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volume/processor.hpp"

namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
{

// One-time (set): zero the unused mixed-BC coefficients (refGradient / valueFraction / refValue).
// They are constant for the lifetime of the field, so this is split out of the per-iteration
// update() and runs only once.
template<typename ValueType>
void setProcBoundaryCoefficients(
    Field<ValueType>& domainVector, std::pair<localIdx, localIdx> range
)
{
    auto [refGradient, valueFraction, refValue] = views(
        domainVector.boundaryData().refGrad(),
        domainVector.boundaryData().valueFraction(),
        domainVector.boundaryData().refValue()
    );

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            refGradient[i] = zero<ValueType>();
            valueFraction[i] = 0.0;
            refValue[i] = zero<ValueType>();
        },
        "setProcBoundaryCoefficients"
    );
}

template void setProcBoundaryCoefficients<scalar>(Field<scalar>&, std::pair<localIdx, localIdx>);
template void setProcBoundaryCoefficients<Vec3>(Field<Vec3>&, std::pair<localIdx, localIdx>);
template void setProcBoundaryCoefficients<Tensor>(Field<Tensor>&, std::pair<localIdx, localIdx>);


} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail

namespace NeoN::finiteVolume::cellCentred::volumeBoundary
{
template class Processor<scalar>;
template class Processor<Vec3>;
// Tensor processor BC: the gradient of a Vec3 field is a Tensor cell field, and the corrected /
// limitedCorrected face-normal gradient halo-exchanges that gradient via correctBoundaryConditions.
template class Processor<Tensor>;
}
