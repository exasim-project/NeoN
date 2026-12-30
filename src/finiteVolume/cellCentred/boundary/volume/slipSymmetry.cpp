// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary/volume/detail/slipSymmetry.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

// Kernels of the slip and symmetry boundary condition. They live in a source file rather than the
// header because NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
{

template<>
void setSlipSymmetryValue<NeoN::scalar>(
    Field<NeoN::scalar>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    [[maybe_unused]] NormalDamping mode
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
            const auto v = internalV[owner];

            refValueV[i] = v;
            valueV[i] = v;
            valueFractionV[i] = 0.0;
            refGradV[i] = 0.0;
        },
        "setSlipSymmetryValue(scalar)"
    );
}

template<>
void setSlipSymmetryValue<NeoN::Vec3>(
    Field<NeoN::Vec3>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    NormalDamping mode
)
{
    const auto internalV = domainVector.internalVector().view();
    const bool deferred = (mode == NormalDamping::Deferred);

    auto
        [refGradV,
         valueV,
         valueFractionV,
         refValueV,
         boundaryFaceOwnersV,
         faceUnitNormalsV,
         deltaCoeffsV] =
            views(
                domainVector.boundaryData().refGrad(),
                domainVector.boundaryData().value(),
                domainVector.boundaryData().valueFraction(),
                domainVector.boundaryData().refValue(),
                mesh.boundaryMesh().faceOwners(),
                mesh.boundaryMesh().faceUnitNormals(),
                mesh.boundaryMesh().deltaCoeffs()
            );

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            const localIdx owner = boundaryFaceOwnersV[i];
            const auto v = internalV[owner];
            const auto n = faceUnitNormalsV[i];

            const auto un = (v & n);      // normal component (scalar)
            const auto vtan = v - n * un; // tangential projection (remove normal component)

            // Explicit boundary value: used by convection / face interpolation (no penetration).
            refValueV[i] = vtan;
            valueV[i] = vtan;

            // Keep the diagonal contribution component-isotropic (zero here) so the shared scalar
            // matrix and its multi-RHS solve are preserved.
            valueFractionV[i] = 0.0;

            // Deferred mode: normal damping as the surface-normal gradient -deltaCoeffs*(v·n)*n
            // (purely normal, so the tangential components stay zero-gradient). Implicit mode:
            // leave refGrad zero — the damping is applied as a per-component diagonal correction
            // during assembly/solve.
            refGradV[i] = deferred ? n * (-deltaCoeffsV[i] * un) : NeoN::zero<NeoN::Vec3>();
        },
        "setSlipSymmetryValue(Vec3)"
    );
}


} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
