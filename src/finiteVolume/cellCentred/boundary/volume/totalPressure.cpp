// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary/volume/totalPressure.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volume/totalTemperature.hpp"
#include "NeoN/core/deviceFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

// Kernels of the totalPressure boundary condition. They live in a source file rather than the
// header because NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
{

template<typename ValueType>
void setTotalPressureValue(
    Field<ValueType>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    ValueType p0,
    View<const NeoN::scalar> boundaryFlux,
    bool hasFlux,
    View<const Vec3> boundaryVelocity,
    bool hasVelocity,
    View<const NeoN::scalar> boundaryPsi,
    bool hasPsi,
    NeoN::scalar gamma,
    bool supersonicZeroGradient
)
{
    auto [refGradV, valueV, valueFractionV, refValueV, internalV, ownersV] = views(
        domainVector.boundaryData().refGrad(),
        domainVector.boundaryData().value(),
        domainVector.boundaryData().valueFraction(),
        domainVector.boundaryData().refValue(),
        domainVector.internalVector(),
        mesh.boundaryMesh().faceOwners()
    );

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            // nvcc forbids an extended __host__ __device__ lambda from FIRST capturing a
            // variable inside an `if constexpr` body, and the velocity is only referenced
            // there. Name both captures unconditionally first so the capture happens out
            // here; the copies are a bool and a view handle, so this costs nothing.
            [[maybe_unused]] const bool velocityKnown = hasVelocity;
            [[maybe_unused]] const View<const Vec3> velocity = boundaryVelocity;
            [[maybe_unused]] const bool psiKnown = hasPsi;
            [[maybe_unused]] const View<const NeoN::scalar> psi = boundaryPsi;
            [[maybe_unused]] const NeoN::scalar g = gamma;
            [[maybe_unused]] const bool zeroGradientIfSupersonic = supersonicZeroGradient;

            // pos0(phi): 1 on outflow (phi >= 0), 0 on inflow.
            const bool inflow = hasFlux && boundaryFlux[i] < NeoN::scalar(0);

            ValueType p = p0;
            bool supersonic = false;
            if constexpr (std::is_same<ValueType, NeoN::scalar>::value)
            {
                const NeoN::scalar magSqrU =
                    velocityKnown ? (velocity[i] & velocity[i]) : NeoN::scalar(0);
                // M^2 = psi |U|^2/gamma >= 1
                supersonic =
                    zeroGradientIfSupersonic && velocityKnown && psiKnown && psi[i] * magSqrU >= g;
                if (inflow && velocityKnown && !supersonic)
                {
                    const NeoN::scalar dynHead = NeoN::scalar(0.5) * magSqrU;
                    if (!psiKnown)
                    {
                        p = p0 - dynHead;
                    }
                    else if (g > NeoN::scalar(1))
                    {
                        p = p0
                          / NeoN::pow(
                                stagnationTemperatureRatio(psi[i], magSqrU, g),
                                g / (g - NeoN::scalar(1))
                          );
                    }
                    else
                    {
                        p = p0 / (NeoN::scalar(1) + psi[i] * dynHead);
                    }
                }
            }

            valueFractionV[i] = supersonic ? NeoN::scalar(0) : NeoN::scalar(1);
            refValueV[i] = p;
            refGradV[i] = NeoN::zero<ValueType>();
            valueV[i] = supersonic ? internalV[ownersV[i]] : p;
        },
        "setTotalPressureValue"
    );
}

template void setTotalPressureValue<scalar>(
    Field<scalar>&,
    const UnstructuredMesh&,
    std::pair<localIdx, localIdx>,
    scalar,
    View<const NeoN::scalar>,
    bool,
    View<const Vec3>,
    bool,
    View<const NeoN::scalar>,
    bool,
    NeoN::scalar,
    bool
);
template void setTotalPressureValue<Vec3>(
    Field<Vec3>&,
    const UnstructuredMesh&,
    std::pair<localIdx, localIdx>,
    Vec3,
    View<const NeoN::scalar>,
    bool,
    View<const Vec3>,
    bool,
    View<const NeoN::scalar>,
    bool,
    NeoN::scalar,
    bool
);

} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
