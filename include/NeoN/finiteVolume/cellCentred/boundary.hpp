// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <vector>

#include "NeoN/core/dictionary.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/helpers/exceptions.hpp"
#include "boundary/volume/empty.hpp"
#include "boundary/volume/calculated.hpp"
#include "boundary/volume/extrapolated.hpp"
#include "boundary/volume/fixedValue.hpp"
#include "boundary/volume/fixedGradient.hpp"
#include "boundary/volume/fixedFluxPressure.hpp"
#include "boundary/volume/symmetry.hpp"
#include "boundary/volume/slip.hpp"
#include "boundary/volume/inletOutlet.hpp"
#include "boundary/volume/outletInlet.hpp"
#include "boundary/volume/totalPressure.hpp"
#include "boundary/surface/empty.hpp"
#include "boundary/surface/calculated.hpp"
#include "boundary/surface/fixedValue.hpp"
#include "boundary/surface/symmetry.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surfaceBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"

namespace NeoN
{
class SymmTensor;
class Tensor;
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

/* @brief creates a vector of boundary conditions of type calculated for every boundary
 *
 * @tparam Type of the Boundary ie SurfaceBoundary<scalar>
 */
template<typename BoundaryType>
std::vector<BoundaryType> createCalculatedBCs(const UnstructuredMesh& mesh)
{
    std::vector<BoundaryType> bcs;
    bcs.reserve(mesh.nBoundaries());

    const auto nBoundaries = toLocalIdx(mesh.nBoundaries());
    for (localIdx patchID = 0; patchID < nBoundaries; patchID++)
    {
        Dictionary patchDict({{"type", std::string("calculated")}});
        bcs.emplace_back(mesh, patchDict, patchID);
    }
    return bcs;
};

template<typename BoundaryType>
std::vector<BoundaryType> createExtrapolatedBCs(const UnstructuredMesh& mesh)
{
    std::vector<BoundaryType> bcs;
    bcs.reserve(mesh.nBoundaries());
    const auto nBoundaries = toLocalIdx(mesh.nBoundaries());
    for (localIdx patchID = 0; patchID < nBoundaries; patchID++)
    {
        Dictionary patchDict({{"type", std::string("extrapolated")}});
        bcs.emplace_back(mesh, patchDict, patchID);
    }
    return bcs;
};

}

namespace NeoN
{

namespace fvcc = finiteVolume::cellCentred;

// Instantiated in boundary/boundary.cpp, so including translation units do not compile the
// boundary kernels (host and device) again.
extern template class fvcc::VolumeBoundaryFactory<scalar>;
extern template class fvcc::VolumeBoundaryFactory<Vec3>;
extern template class fvcc::VolumeBoundaryFactory<Tensor>;
extern template class fvcc::VolumeBoundaryFactory<SymmTensor>;

extern template class fvcc::volumeBoundary::FixedValue<scalar>;
extern template class fvcc::volumeBoundary::FixedValue<Vec3>;

extern template class fvcc::volumeBoundary::FixedGradient<scalar>;
extern template class fvcc::volumeBoundary::FixedGradient<Vec3>;

extern template class fvcc::volumeBoundary::FixedFluxPressure<scalar>;

extern template class fvcc::volumeBoundary::Calculated<scalar>;
extern template class fvcc::volumeBoundary::Calculated<Vec3>;
extern template class fvcc::volumeBoundary::Calculated<Tensor>;
extern template class fvcc::volumeBoundary::Calculated<SymmTensor>;

extern template class fvcc::volumeBoundary::Extrapolated<scalar>;
extern template class fvcc::volumeBoundary::Extrapolated<Vec3>;

extern template class fvcc::volumeBoundary::Empty<scalar>;
extern template class fvcc::volumeBoundary::Empty<Vec3>;

extern template class fvcc::volumeBoundary::Symmetry<scalar>;
extern template class fvcc::volumeBoundary::Symmetry<Vec3>;

extern template class fvcc::volumeBoundary::Slip<scalar>;
extern template class fvcc::volumeBoundary::Slip<Vec3>;

extern template class fvcc::volumeBoundary::InletOutlet<scalar>;
extern template class fvcc::volumeBoundary::InletOutlet<Vec3>;
extern template class fvcc::volumeBoundary::OutletInlet<scalar>;
extern template class fvcc::volumeBoundary::OutletInlet<Vec3>;
extern template class fvcc::volumeBoundary::TotalPressure<scalar>;

extern template class fvcc::SurfaceBoundaryFactory<scalar>;
extern template class fvcc::SurfaceBoundaryFactory<Vec3>;
extern template class fvcc::SurfaceBoundaryFactory<Tensor>;
extern template class fvcc::SurfaceBoundaryFactory<SymmTensor>;

extern template class fvcc::surfaceBoundary::FixedValue<scalar>;
extern template class fvcc::surfaceBoundary::FixedValue<Vec3>;

extern template class fvcc::surfaceBoundary::Calculated<scalar>;
extern template class fvcc::surfaceBoundary::Calculated<Vec3>;
extern template class fvcc::surfaceBoundary::Calculated<Tensor>;
extern template class fvcc::surfaceBoundary::Calculated<SymmTensor>;

extern template class fvcc::surfaceBoundary::Empty<scalar>;
extern template class fvcc::surfaceBoundary::Empty<Vec3>;

extern template class fvcc::surfaceBoundary::Symmetry<scalar>;
extern template class fvcc::surfaceBoundary::Symmetry<Vec3>;

}
