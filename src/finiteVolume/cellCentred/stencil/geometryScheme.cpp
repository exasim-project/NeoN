// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"

#include <memory>
#include <algorithm>
#include <any>
#include <utility>
#include <variant>

#include "NeoN/finiteVolume/cellCentred/stencil/basicGeometryScheme.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surfaceBoundaryFactory.hpp"
#include "NeoN/fields/haloExchange.hpp"
#include "NeoN/mesh/unstructured/haloMap.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

GeometrySchemeFactory::GeometrySchemeFactory() {}

Vector<Vec3> cellCentresWithGhosts(const UnstructuredMesh& mesh)
{
    const auto nCells = static_cast<localIdx>(mesh.nCells());
    const auto nGhost = static_cast<localIdx>(mesh.nGhostCells());
    Vector<Vec3> centres(mesh.exec(), nCells + nGhost, zero<Vec3>());
    auto [dst, src] = views(centres, mesh.cellCenters());
    parallelFor(
        mesh.exec(),
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) { dst[celli] = src[celli]; },
        "cellCentresWithGhosts"
    );
#ifdef NF_WITH_MPI_SUPPORT
    if (nGhost > 0)
    {
        HaloExchange<Vec3> exchange(mesh.exec());
        exchange.start(cellHaloMap(mesh), src, dst.subview(nCells, nGhost));
        exchange.finish();
    }
#endif
    return centres;
}

// Cache the per-face vector from each adjacent cell centre to the face centre
// (Cf - C_own and Cf - C_nei) of the internal and processor faces. These are derived from the mesh
// cell/face centres; ensureFaceDeltas() calls this while those centres are still alive, then
// releases them via reset().
namespace
{
void computeFaceDeltaVectors(
    const Executor& exec,
    const UnstructuredMesh& mesh,
    SurfaceField<Vec3>& faceDeltaOwner,
    SurfaceField<Vec3>& faceDeltaNeighbour
)
{
    const auto nFaces = mesh.nInternalFaces() + mesh.nProcFaces();
    auto dOwn = faceDeltaOwner.internalVector().view();
    auto dNei = faceDeltaNeighbour.internalVector().view();
    const auto centres = cellCentresWithGhosts(mesh);
    const auto [faceCenters, cellCenters, owners, neighbors] =
        views(mesh.faceCenters(), centres, mesh.faceOwners(), mesh.faceNeighbors());

    parallelFor(
        exec,
        {0, nFaces},
        NEON_LAMBDA(const localIdx facei) {
            const Vec3 cf = faceCenters[facei];
            dOwn[facei] = cf - cellCenters[owners[facei]];
            dNei[facei] = cf - cellCenters[neighbors[facei]];
        },
        "computeFaceDeltaVectors"
    );
}

/* @brief copies the given values into the processor-face slots of a surface field */
template<typename ValueType>
void setProcFaces(const UnstructuredMesh& mesh, const Vector<ValueType>& values, SurfaceField<ValueType>& field)
{
    const auto nInternalFaces = static_cast<localIdx>(mesh.nInternalFaces());
    auto [dst, src] = views(field.internalVector(), values);
    parallelFor(
        field.exec(),
        {0, static_cast<localIdx>(mesh.nProcFaces())},
        NEON_LAMBDA(const localIdx procFacei) { dst[nInternalFaces + procFacei] = src[procFacei]; },
        "setProcFaceGeometry"
    );
}
}


const std::shared_ptr<GeometryScheme> GeometryScheme::readOrCreate(const UnstructuredMesh& mesh)
{
    auto& db = mesh.stencilDB();
    if (!db.contains("GeometryScheme"))
    {
        db.insert(std::string("GeometryScheme"), std::make_shared<GeometryScheme>(mesh));
    }
    return db.get<std::shared_ptr<GeometryScheme>>("GeometryScheme");
}


GeometryScheme::GeometryScheme(
    const Executor& exec,
    std::unique_ptr<GeometrySchemeFactory> kernel,
    const SurfaceField<scalar>& weights,
    const SurfaceField<scalar>& nonOrthDeltaCoeffs,
    const SurfaceField<Vec3>& nonOrthCorrectionVec3s
)
    : exec_(exec), mesh_(weights.mesh()), kernel_(std::move(kernel)), weights_(weights),
      nonOrthDeltaCoeffs_(nonOrthDeltaCoeffs), nonOrthCorrectionVec3s_(nonOrthCorrectionVec3s)
{
    if (kernel_ == nullptr)
    {
        NF_ERROR_EXIT("Kernel is not initialized");
    }
}

GeometryScheme::GeometryScheme(
    const Executor& exec,
    const UnstructuredMesh& mesh,
    std::unique_ptr<GeometrySchemeFactory> kernel
)
    : exec_(exec), mesh_(mesh), kernel_(std::move(kernel)),
      weights_(mesh.exec(), "weights", mesh, createCalculatedBCs<SurfaceBoundary<scalar>>(mesh)),
      nonOrthDeltaCoeffs_(
          mesh.exec(),
          "nonOrthDeltaCoeffs",
          mesh,
          createCalculatedBCs<SurfaceBoundary<scalar>>(mesh)
      ),
      nonOrthCorrectionVec3s_(
          mesh.exec(),
          "nonOrthCorrectionVec3s",
          mesh,
          createCalculatedBCs<SurfaceBoundary<Vec3>>(mesh)
      )
{
    if (kernel_ == nullptr)
    {
        NF_ERROR_EXIT("Kernel is not initialized");
    }
    update();
}

GeometryScheme::GeometryScheme(const UnstructuredMesh& mesh)
    : exec_(mesh.exec()), mesh_(mesh),
      kernel_(std::make_unique<BasicGeometryScheme>(mesh)), // TODO add selection mechanism
      weights_(mesh.exec(), "weights", mesh, createCalculatedBCs<SurfaceBoundary<scalar>>(mesh)),
      nonOrthDeltaCoeffs_(
          mesh.exec(),
          "nonOrthDeltaCoeffs",
          mesh,
          createCalculatedBCs<SurfaceBoundary<scalar>>(mesh)
      ),
      nonOrthCorrectionVec3s_(
          mesh.exec(),
          "nonOrthCorrectionVec3s",
          mesh,
          createCalculatedBCs<SurfaceBoundary<Vec3>>(mesh)
      )
{
    if (kernel_ == nullptr)
    {
        NF_ERROR_EXIT("Kernel is not initialized");
    }
    update();
}

std::string GeometryScheme::name() const { return std::string("GeometryScheme"); }

void GeometryScheme::update()
{
    if (mesh_.faceCenters().size() > 0)
    {
        std::visit(
            [&](const auto& exec)
            {
                kernel_->updateWeights(exec, weights_);
                kernel_->updateNonOrthDeltaCoeffs(exec, nonOrthDeltaCoeffs_);
                kernel_->updateNonOrthCorrectionVec3s(
                    exec, nonOrthDeltaCoeffs_, nonOrthCorrectionVec3s_
                );
            },
            exec_
        );
        if (const auto& procGeometry = mesh_.procGeometry())
        {
            setProcFaces(mesh_, procGeometry->weights, weights_);
            setProcFaces(mesh_, procGeometry->nonOrthDeltaCoeffs, nonOrthDeltaCoeffs_);
            setProcFaces(mesh_, procGeometry->nonOrthCorrectionVectors, nonOrthCorrectionVec3s_);
        }
        // Eagerly compute and cache the face-to-cell delta vectors (Cf - C_own, Cf - C_nei) while
        // the mesh centres are guaranteed alive. The lazy ensureFaceDeltas() path used to defer
        // this, but it failed when a consumer (linearUpwind, cellLimited) was constructed after the
        // first read of another cached geometry field — that read triggers reset(), which frees the
        // centres. Computing them here removes that construction-order dependency; the centres are
        // still NOT freed here (reset() stays deferred) so the eager build below can read them.
        faceDeltaOwner_.emplace(
            exec_, "faceDeltaOwner", mesh_, createCalculatedBCs<SurfaceBoundary<Vec3>>(mesh_)
        );
        faceDeltaNeighbour_.emplace(
            exec_, "faceDeltaNeighbour", mesh_, createCalculatedBCs<SurfaceBoundary<Vec3>>(mesh_)
        );
        computeFaceDeltaVectors(exec_, mesh_, *faceDeltaOwner_, *faceDeltaNeighbour_);
        faceDeltasComputed_ = true;
    }
}

void GeometryScheme::ensureFaceDeltas() const
{
    if (!faceDeltasComputed_)
    {
        if (mesh_.faceCenters().size() == 0)
        {
            NF_ERROR_EXIT(
                "GeometryScheme: face-to-cell delta vectors requested after the source mesh "
                "geometry was released. A scheme that needs them (e.g. linearUpwind) must be "
                "constructed before the first read of a cached geometry field."
            );
        }
        faceDeltaOwner_.emplace(
            exec_, "faceDeltaOwner", mesh_, createCalculatedBCs<SurfaceBoundary<Vec3>>(mesh_)
        );
        faceDeltaNeighbour_.emplace(
            exec_, "faceDeltaNeighbour", mesh_, createCalculatedBCs<SurfaceBoundary<Vec3>>(mesh_)
        );
        computeFaceDeltaVectors(exec_, mesh_, *faceDeltaOwner_, *faceDeltaNeighbour_);
        faceDeltasComputed_ = true;
    }
    // The faceDelta* fields now hold everything derived from the mesh centres, so release them.
    reset();
}

void GeometryScheme::reset() const
{
    // Free the per-point/cell/face geometry on the device once the geometry scheme has consumed
    // it. weights / nonOrthDeltaCoeffs / corrVec (and, if opted in, faceDelta*) are now cached in
    // this object, so the points/cellCentres/faceCentres arrays are no longer needed for
    // subsequent computations and freeing them saves device memory on large meshes (revisit for
    // moving/rotating meshes, which would repopulate all three). Deferred and one-shot: it runs on
    // the first read of any cached geometry field (the accessors below) or from ensureFaceDeltas(),
    // whichever comes first, so a late faceDelta* opt-in can still read the centres. points() is
    // read only during construction/partitioning, never after this point. The const_cast is safe
    // while the underlying mesh object is non-const, which holds for all current construction
    // paths.
    if (sourceGeometryReleased_)
    {
        return;
    }
    const_cast<UnstructuredMesh&>(mesh_).points().resize(0);
    const_cast<UnstructuredMesh&>(mesh_).faceCenters().resize(0);
    const_cast<UnstructuredMesh&>(mesh_).cellCenters().resize(0);
    sourceGeometryReleased_ = true;
}


const SurfaceField<scalar>& GeometryScheme::weights() const
{
    reset();
    return weights_;
}

const SurfaceField<scalar>& GeometryScheme::nonOrthDeltaCoeffs() const
{
    reset();
    return nonOrthDeltaCoeffs_;
}

const SurfaceField<Vec3>& GeometryScheme::nonOrthCorrectionVec3s() const
{
    reset();
    return nonOrthCorrectionVec3s_;
}

const SurfaceField<Vec3>& GeometryScheme::faceDeltaOwner() const
{
    ensureFaceDeltas();
    return *faceDeltaOwner_;
}

const SurfaceField<Vec3>& GeometryScheme::faceDeltaNeighbour() const
{
    ensureFaceDeltas();
    return *faceDeltaNeighbour_;
}

} // namespace NeoN
