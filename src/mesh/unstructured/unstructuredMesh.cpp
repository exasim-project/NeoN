// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include <algorithm>
#include <any>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "NeoN/mesh/unstructured/uniformMeshDataGenerator.hpp"
#include "NeoN/core/primitives/vec3.hpp" // for Vec3
#include "NeoN/core/error.hpp"
#include "NeoN/helpers/exceptions.hpp"

#ifdef NF_WITH_MPI_SUPPORT
#include <mpi.h>

#include "NeoN/core/mpi/environment.hpp"
#endif


namespace NeoN
{
localIdx computeGlobalOffset(const ProcessorPatches& procPatches, localIdx localNCells)
{
    if (!procPatches.distributed)
    {
        return 0;
    }
#ifdef NF_WITH_MPI_SUPPORT
    mpi::Environment mpiEnviron;
    int offset = 0;
    int nCells = static_cast<int>(localNCells);
    MPI_Scan(&nCells, &offset, 1, MPI_INT, MPI_SUM, mpiEnviron.comm());
    return static_cast<localIdx>(offset) - localNCells;
#else
    return 0;
#endif
}


UnstructuredMesh::UnstructuredMesh(
    Executor exec,
    vectorVector points,
    scalarVector cellVolumes,
    vectorVector cellCenters,
    vectorVector faceNormals,
    vectorVector faceCenters,
    scalarVector faceAreas,
    labelVector faceOwners,
    labelVector faceNeighbors,
    BoundaryMesh boundaryMesh,
    ProcessorPatches procPatches,
    std::optional<ProcessorFaceGeometry> procGeometry
)
    : exec_(exec), points_(points), cellVolumes_(cellVolumes), cellCenters_(cellCenters),
      faceNormals_(faceNormals), faceCenters_(faceCenters), faceAreas_(faceAreas),
      faceOwners_(faceOwners), faceNeighbors_(faceNeighbors), nCells_(cellVolumes.size()),
      nInternalFaces_(faceNeighbors.size() - static_cast<sizeType>(procPatches.nFaces())),
      boundaryMesh_(boundaryMesh), procPatches_(std::move(procPatches)),
      procGeometry_(std::move(procGeometry)),
      globalOffset_(computeGlobalOffset(procPatches_, cellVolumes.size())), stencilDataBase_()
{
    const auto nProc = static_cast<sizeType>(procPatches_.nFaces());
    NF_ASSERT_THROW(
        procPatches_.offset.size() == procPatches_.neighbourRank.size() + 1
            && procPatches_.offset.front() == 0
            && std::is_sorted(procPatches_.offset.begin(), procPatches_.offset.end()),
        "UnstructuredMesh: the processor patches need one offset more than neighbour ranks"
    );
    NF_ASSERT_THROW(
        nProc == 0 || procPatches_.distributed,
        "UnstructuredMesh: processor faces need a mesh that is part of a decomposed mesh"
    );
    NF_ASSERT_THROW(
        nProc <= faceNeighbors_.size() && faceOwners_.size() >= faceNeighbors_.size(),
        "UnstructuredMesh: the face owners and neighbours need the " << nProc
                                                                     << " processor faces"
    );
    NF_ASSERT_THROW(
        !procGeometry_
            || (procGeometry_->weights.size() == nProc
                && procGeometry_->nonOrthDeltaCoeffs.size() == nProc
                && procGeometry_->nonOrthCorrectionVectors.size() == nProc),
        "UnstructuredMesh: the processor face geometry needs " << nProc << " entries"
    );
#ifdef NF_DEBUG
    if (procGeometry_)
    {
        const auto wH = procGeometry_->weights.copyToHost();
        const auto dcH = procGeometry_->nonOrthDeltaCoeffs.copyToHost();
        for (localIdx i = 0; i < static_cast<localIdx>(nProc); ++i)
        {
            const auto w = wH.view()[i];
            const auto dc = dcH.view()[i];
            NF_ASSERT_THROW(
                w > 0 && w < 1 && dc > 0,
                "UnstructuredMesh: processor face " << i << " violates 0 < weight < 1 and "
                                                    << "nonOrthDeltaCoeffs > 0: weight " << w
                                                    << ", nonOrthDeltaCoeffs " << dc
            );
        }
    }
#endif
}

UnstructuredMesh::UnstructuredMesh(
    vectorVector points,
    scalarVector cellVolumes,
    vectorVector cellCenters,
    vectorVector faceNormals,
    vectorVector faceCenters,
    scalarVector faceAreas,
    labelVector faceOwners,
    labelVector faceNeighbors,
    BoundaryMesh boundaryMesh,
    ProcessorPatches procPatches,
    std::optional<ProcessorFaceGeometry> procGeometry
)
    : UnstructuredMesh(
        faceOwners.exec(),
        points,
        cellVolumes,
        cellCenters,
        faceNormals,
        faceCenters,
        faceAreas,
        faceOwners,
        faceNeighbors,
        boundaryMesh,
        std::move(procPatches),
        std::move(procGeometry)
    )
{}

UnstructuredMesh createSingleCellMesh(const Executor exec)
{
    // a 2D mesh in 3D space with left, right, top, bottom boundary faces
    // with the centre at (0.5, 0.5, 0.0)
    // left, top, right, bottom faces
    // and four boundaries one left, right, top, bottom

    vectorVector faceAreasVec3s(exec, {{-1, 0, 0}, {0, 1, 0}, {1, 0, 0}, {0, -1, 0}});
    vectorVector faceCentersVec3s(
        exec, {{0.0, 0.5, 0.0}, {0.5, 1.0, 0.0}, {1.0, 0.5, 0.0}, {0.5, 0.0, 0.0}}
    );
    scalarVector faceAreas(exec, {1, 1, 1, 1});

    BoundaryMesh boundaryMesh(
        exec,
        {exec, {0, 0, 0, 0}},                                                           // faceCells
        faceCentersVec3s,                                                               // cf
        faceAreasVec3s,                                                                 // cn,
        faceAreasVec3s,                                                                 // sf,
        faceAreas,                                                                      // magSf,
        faceAreasVec3s,                                                                 // nf,
        {exec, {{-0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}, {0.5, 0.0, 0.0}, {0.0, -0.5, 0.0}}}, // delta
        {exec, {1, 1, 1, 1}},                                                           // weights
        {exec, {2.0, 2.0, 2.0, 2.0}}, // deltaCoeffs --> mag(1 / delta)
        {0, 1, 2, 3, 4}               // offset
    );
    return UnstructuredMesh(
        {exec, {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}}}, // points,
        {exec, 1, 1.0},                                       // cellVolumes
        {exec, {{0.5, 0.5, 0.0}}},                            // cellCenters
        faceAreasVec3s,
        faceCentersVec3s,
        faceAreas,
        {exec, {0, 0, 0, 0}}, // faceOwners
        {exec, {}},           // faceNeighbors
        boundaryMesh
    );
}

UnstructuredMesh create1DUniformMesh(const Executor exec, const localIdx nCells, scalar lx)
{
    return create3DUniformMesh(exec, nCells, 1, 1, lx, 1.0, 1.0);
}

UnstructuredMesh
create2DUniformMesh(const Executor exec, localIdx nx, localIdx ny, scalar lx, scalar ly)
{
    return create3DUniformMesh(exec, nx, ny, 1, lx, ly, 1.0);
}

UnstructuredMesh create3DUniformMesh(
    const Executor exec, localIdx nx, localIdx ny, localIdx nz, scalar lx, scalar ly, scalar lz
)
{
    // Validate input parameters
    validateInput(nx > 0 && ny > 0 && nz > 0, "Number of cells in each direction must be positive");
    validateInput(lx > 0 && ly > 0 && lz > 0, "Domain lengths must be positive");

    // Hold the mesh parameters
    detail::MeshParams p {nx, ny, nz, lx, ly, lz};

    const auto points = detail::generatePoints(p);
    const auto [cellVolumes, cellCenters] = detail::generateCellData(p);

    // Judge the dimension based on the input parameters
    int dim = 0;
    if (ny == 1 && nz == 1)
    {
        dim = 1;
    }
    else if (nz == 1)
    {
        dim = 2;
    }
    else
    {
        dim = 3;
    }

    // Compute the number of internal faces and boundary faces based on the mesh parameters
    const localIdx nXInternalFaces = (p.nx - 1) * p.ny * p.nz;
    const localIdx nYInternalFaces = p.nx * (p.ny - 1) * p.nz;
    const localIdx nZInternalFaces = p.nx * p.ny * (p.nz - 1);
    const localIdx nInternalFaces = nXInternalFaces + nYInternalFaces + nZInternalFaces;

    const localIdx nBndLeft = p.ny * p.nz;
    const localIdx nBndRight = p.ny * p.nz;

    std::vector<localIdx> offset = {0, nBndLeft, nBndLeft + nBndRight};
    // std::vector<std::string> patchNames = {"xmin", "xmax"};
    auto patchNames =
        std::make_shared<std::vector<std::string>>(std::vector<std::string> {"xmin", "xmax"});

    // If the mesh is more than 1D, there are bottom and top boundary faces
    if (dim > 1)
    {
        const localIdx nBndBottom = p.nx * p.nz;
        const localIdx nBndTop = p.nx * p.nz;
        offset.push_back(offset.back() + nBndBottom);
        offset.push_back(offset.back() + nBndTop);
        patchNames->push_back("ymin");
        patchNames->push_back("ymax");
    }

    // If the mesh is more than 2D, there are front and back boundary faces
    if (dim > 2)
    {
        const localIdx nBndFront = p.nx * p.ny;
        const localIdx nBndBack = p.nx * p.ny;
        offset.push_back(offset.back() + nBndFront);
        offset.push_back(offset.back() + nBndBack);
        patchNames->push_back("zmin");
        patchNames->push_back("zmax");
    }

    const localIdx nBoundaryFaces = offset.back();
    const localIdx nFaces = nInternalFaces + nBoundaryFaces;

    auto faces = detail::generateInternalFaces(p, nInternalFaces, nFaces);
    auto boundaryMesh = detail::generateBoundaryData(
        exec, dim, p, cellCenters, nInternalFaces, nBoundaryFaces, offset, faces
    );

    UnstructuredMesh mesh(
        vectorVector(exec, std::move(points)),
        scalarVector(exec, std::move(cellVolumes)),
        vectorVector(exec, std::move(cellCenters)),
        {exec, std::move(faces.normals)},
        {exec, std::move(faces.centers)},
        {exec, std::move(faces.areas)},
        {exec, std::move(faces.owner)},
        labelVector(exec, std::move(faces.neighbour)),
        std::move(boundaryMesh)
    );

    mesh.stencilDB().insert(std::string("stencilPatchNames"), patchNames);

    return mesh;
}


} // namespace NeoN
