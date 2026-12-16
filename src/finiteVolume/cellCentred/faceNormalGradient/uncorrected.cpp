// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>

#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/uncorrected.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{
namespace finiteVolume
{
namespace cellCentred
{
template<typename ValueType>
class VolumeField;
} // namespace cellCentred
} // namespace finiteVolume
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void computeFaceNormalGrad(
    const VolumeField<ValueType>& volVector,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    SurfaceField<ValueType>& surfaceVector
)
{
    const UnstructuredMesh& mesh = surfaceVector.mesh();
    const auto& exec = surfaceVector.exec();

    const auto boundaryFaceOwners = mesh.boundaryMesh().faceOwners().view();

    // The uncorrected surface-normal gradient uses nonOrthDeltaCoeffs (1/(n.d)), the over-relaxed
    // face-normal distance, NOT the orthogonal 1/|d|. On a non-orthogonal mesh 1/(n.d) is the
    // consistent first-order normal-gradient coefficient; the two coincide on orthogonal meshes.
    const auto [phif, phifB, phi, phiBCValue, nonOrthDeltaCoeffs, nonOrthDeltaCoeffsB] = views(
        surfaceVector.internalVector(),
        surfaceVector.boundaryData().value(),
        volVector.internalVector(),
        volVector.boundaryData().value(),
        geometryScheme->nonOrthDeltaCoeffs().internalVector(),
        geometryScheme->nonOrthDeltaCoeffs().boundaryData().value()
    );
    const auto faces = ghostFaceAddressing(mesh);
    const auto phiHalo = ghostValues(volVector.boundaryData(), faces);

    // internal and processor faces, the gradient points from the owner to the (ghost) neighbour
    NeoN::parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            faces.face(phif, phifB, facei) =
                faces.face(nonOrthDeltaCoeffs, nonOrthDeltaCoeffsB, facei)
                * (faces.cell(phi, phiHalo, faces.neighbour(facei)) - phi[faces.owner(facei)]);
        },
        "computeFaceNormalGradInternal"
    );

    NeoN::parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
        },
        "computeFaceNormalGradBoundary"
    );
}

#define NF_DECLARE_COMPUTE_IMP_FNG(TYPENAME)                                                       \
    template void computeFaceNormalGrad<                                                           \
        TYPENAME>(const VolumeField<TYPENAME>&, const std::shared_ptr<GeometryScheme>, SurfaceField<TYPENAME>&)

NF_DECLARE_COMPUTE_IMP_FNG(scalar);
NF_DECLARE_COMPUTE_IMP_FNG(Vec3);

} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

template class Uncorrected<scalar>;
template class Uncorrected<Vec3>;

}
