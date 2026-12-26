// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary/volume/totalTemperature.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

// Kernel of the totalTemperature boundary condition. It lives in a source file rather than the
// header because NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
{

void setTotalTemperatureValue(
    Field<NeoN::scalar>& domainVector,
    std::pair<localIdx, localIdx> range,
    NeoN::scalar temp0,
    NeoN::scalar gamma,
    bool hasFields,
    View<const NeoN::scalar> boundaryFlux,
    View<const Vec3> boundaryVelocity,
    View<const NeoN::scalar> boundaryPsi
)
{
    auto [refGradV, valueV, valueFractionV, refValueV] = views(
        domainVector.boundaryData().refGrad(),
        domainVector.boundaryData().value(),
        domainVector.boundaryData().valueFraction(),
        domainVector.boundaryData().refValue()
    );

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            NeoN::scalar temp = temp0;
            if (hasFields && boundaryFlux[i] < NeoN::scalar(0))
            {
                const Vec3 u = boundaryVelocity[i];
                const NeoN::scalar magSqrU = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                temp = temp0 / stagnationTemperatureRatio(boundaryPsi[i], magSqrU, gamma);
            }

            valueFractionV[i] = NeoN::scalar(1);
            refValueV[i] = temp;
            refGradV[i] = NeoN::scalar(0);
            valueV[i] = temp;
        },
        "setTotalTemperatureValue"
    );
}

} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
