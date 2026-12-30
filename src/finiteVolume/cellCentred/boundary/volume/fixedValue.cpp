// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary/volume/fixedValue.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

// Kernels of the volume fixedValue boundary condition. They live in a source file rather than the
// header because NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
{

template<typename ValueType>
void setFixedValue(
    Field<ValueType>& domainVector, std::pair<sizeType, sizeType> range, ValueType fixedValue
)
{
    auto [refGradient, value, valueFraction, refValue] = views(
        domainVector.boundaryData().refGrad(),
        domainVector.boundaryData().value(),
        domainVector.boundaryData().valueFraction(),
        domainVector.boundaryData().refValue()
    );

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            refValue[i] = fixedValue;
            value[i] = fixedValue;
            valueFraction[i] = 1.0;      // only used refValue
            refGradient[i] = fixedValue; // not used
        },
        "setFixedValueVolume"
    );
}

template<typename ValueType>
void setFixedValues(
    Field<ValueType>& domainVector,
    std::pair<sizeType, sizeType> range,
    const Vector<ValueType>& fixedValues
)
{
    auto [refGradient, value, valueFraction, refValue] = views(
        domainVector.boundaryData().refGrad(),
        domainVector.boundaryData().value(),
        domainVector.boundaryData().valueFraction(),
        domainVector.boundaryData().refValue()
    );
    auto fixedValuesView = fixedValues.view();
    const auto start = static_cast<localIdx>(range.first);

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            auto patchValue = fixedValuesView[i - start];
            refValue[i] = patchValue;
            value[i] = patchValue;
            valueFraction[i] = 1.0;      // only used refValue
            refGradient[i] = patchValue; // not used
        },
        "setFixedValuesVolume"
    );
}

template void setFixedValue<scalar>(Field<scalar>&, std::pair<sizeType, sizeType>, scalar);
template void setFixedValue<Vec3>(Field<Vec3>&, std::pair<sizeType, sizeType>, Vec3);
template void
setFixedValues<scalar>(Field<scalar>&, std::pair<sizeType, sizeType>, const Vector<scalar>&);
template void
setFixedValues<Vec3>(Field<Vec3>&, std::pair<sizeType, sizeType>, const Vector<Vec3>&);

} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
