// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary/surface/fixedValue.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

// Kernels of the surface fixedValue boundary condition. They live in a source file rather than the
// header because NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::surfaceBoundary::detail
{

template<typename ValueType>
void setFixedValue(
    Field<ValueType>& domainVector, std::pair<sizeType, sizeType> range, ValueType fixedValue
)
{
    auto refValue = domainVector.boundaryData().refValue().view();
    auto value = domainVector.boundaryData().value().view();

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            refValue[i] = fixedValue;
            value[i] = fixedValue;
        },
        "setFixedValueSurface"
    );
}

template void setFixedValue<scalar>(Field<scalar>&, std::pair<sizeType, sizeType>, scalar);
template void setFixedValue<Vec3>(Field<Vec3>&, std::pair<sizeType, sizeType>, Vec3);

} // namespace NeoN::finiteVolume::cellCentred::surfaceBoundary::detail
