// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary/surface/symmetry.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

// Kernels of the surface symmetry boundary condition. They live in a source file rather than the
// header because NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::surfaceBoundary::detail
{

void applySymmetry(
    Field<scalar>& domainVector,
    [[maybe_unused]] const UnstructuredMesh&,
    std::pair<sizeType, sizeType> range
)
{
    auto [refValueV, valueV] =
        views(domainVector.boundaryData().refValue(), domainVector.boundaryData().value());

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            refValueV[i] = 0;
            valueV[i] = 0;
        },
        "computeSymmetryBoundaryScalar"
    );
}

void applySymmetry(
    Field<Vec3>& domainVector, const UnstructuredMesh& mesh, std::pair<sizeType, sizeType> range
)
{
    auto [refValueV, valueV, nHatV] = views(
        domainVector.boundaryData().refValue(),
        domainVector.boundaryData().value(),
        mesh.boundaryMesh().faceUnitNormals()
    );

    NeoN::parallelFor(
        domainVector.exec(),
        range,
        NEON_LAMBDA(const localIdx i) {
            const Vec3 n = nHatV[i];
            const Vec3 v = valueV[i];
            const scalar vn = v & n;
            const Vec3 vtan = v - n * vn;

            refValueV[i] = vtan;
            valueV[i] = vtan;
        },
        "computeSymmetryBoundaryVec3"
    );
}


} // namespace NeoN::finiteVolume::cellCentred::surfaceBoundary::detail
