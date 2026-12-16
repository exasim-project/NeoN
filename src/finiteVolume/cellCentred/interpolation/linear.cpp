// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/interpolation/linear.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/symmTensor.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"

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
void computeLinearInterpolation(
    const VolumeField<ValueType>& src,
    const SurfaceField<scalar>& weights,
    SurfaceField<ValueType>& dst
)
{
    const auto exec = dst.exec();
    auto dstB = dst.boundaryData().value().view();
    const auto [srcS, weightS, weightB, ownerS, neighS, boundS] = views(
        src.internalVector(),
        weights.internalVector(),
        weights.boundaryData().value(),
        dst.mesh().faceOwners(),
        dst.mesh().faceNeighbors(),
        src.boundaryData().value()
    );
    const auto faces = ghostFaceAddressing(dst.mesh());
    const auto srcHalo = ghostValues(src.boundaryData(), faces);
    auto dstI = dst.internalVector().view();

    // internal and processor faces, the ghost cell value is the halo value on the processor face
    NeoN::parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            const auto w = faces.face(weightS, weightB, facei);
            faces.face(dstI, dstB, facei) =
                w * srcS[faces.owner(facei)]
                + (1 - w) * faces.cell(srcS, srcHalo, faces.neighbour(facei));
        },
        "computeLinearInterpolationInternal"
    );

    NeoN::parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { dstB[bfi] = weightB[bfi] * boundS[bfi]; },
        "computeLinearInterpolationBoundary"
    );
}

#define NF_DECLARE_COMPUTE_IMP_LIN_INT(TYPENAME)                                                   \
    template void computeLinearInterpolation<                                                      \
        TYPENAME>(const VolumeField<TYPENAME>&, const SurfaceField<scalar>&, SurfaceField<TYPENAME>&)

NF_DECLARE_COMPUTE_IMP_LIN_INT(scalar);
NF_DECLARE_COMPUTE_IMP_LIN_INT(Vec3);
NF_DECLARE_COMPUTE_IMP_LIN_INT(Tensor);
NF_DECLARE_COMPUTE_IMP_LIN_INT(SymmTensor);

// template class Linear<scalar>;
// template class Linear<Vec3>;

} // namespace NeoN

namespace NeoN
{

template class fvcc::SurfaceInterpolationFactory<scalar>;
template class fvcc::SurfaceInterpolationFactory<Vec3>;
template class fvcc::Linear<scalar>;
template class fvcc::Linear<Vec3>;

}
