// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary/volume/outletInlet.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

// Kernels of the outletInlet boundary condition. They live in a source file rather than the header
// because NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
{

template<typename ValueType>
void setOutletInletValue(
    Field<ValueType>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    ValueType outletValue,
    View<const NeoN::scalar> boundaryFlux,
    bool hasFlux
)
{
    const auto internalV = domainVector.internalVector().view();

    auto [refGradV, valueV, valueFractionV, refValueV, boundaryFaceOwnersV] = views(
        domainVector.boundaryData().refGrad(),
        domainVector.boundaryData().value(),
        domainVector.boundaryData().valueFraction(),
        domainVector.boundaryData().refValue(),
        mesh.boundaryMesh().faceOwners()
    );

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            const localIdx owner = boundaryFaceOwnersV[i];
            const auto internal = internalV[owner];

            // Outflow where the face flux is non-negative; otherwise inflow (zero-gradient).
            const NeoN::scalar valueFraction = (hasFlux && boundaryFlux[i] >= 0.0) ? 1.0 : 0.0;

            valueFractionV[i] = valueFraction;
            refValueV[i] = outletValue;
            refGradV[i] = NeoN::zero<ValueType>();
            valueV[i] = outletValue * valueFraction + internal * (1.0 - valueFraction);
        },
        "setOutletInletValue"
    );
}

template void setOutletInletValue<scalar>(
    Field<scalar>&,
    const UnstructuredMesh&,
    std::pair<localIdx, localIdx>,
    scalar,
    View<const NeoN::scalar>,
    bool
);
template void setOutletInletValue<Vec3>(
    Field<Vec3>&,
    const UnstructuredMesh&,
    std::pair<localIdx, localIdx>,
    Vec3,
    View<const NeoN::scalar>,
    bool
);

} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
