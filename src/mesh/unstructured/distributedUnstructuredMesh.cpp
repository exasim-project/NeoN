// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <utility>
#include <vector>

#include "NeoN/distributed/communicationPattern.hpp"
#include "NeoN/fields/ghostCells.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/helpers/exceptions.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorTypeDefs.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"

namespace NeoN
{

namespace
{

/* @brief a boundary patch of the base mesh of a partition, kept as a physical patch or turned
 * into processor faces towards neighbourRank
 */
struct PartPatch
{
    bool isProc;
    localIdx neighbourRank;
};

/* @brief appends the host data of the faces [start, end) of the base boundary mesh */
template<typename ValueType>
void appendFaces(
    std::vector<ValueType>& dst, const Vector<ValueType>& src, localIdx start, localIdx end
)
{
    const auto host = src.copyToHost();
    const auto view = host.view();
    for (localIdx i = start; i < end; ++i)
    {
        dst.push_back(view[i]);
    }
}

/* @brief the host data of v, shifted into the global position of the part */
std::vector<Vec3> shifted(const Vector<Vec3>& v, const Vec3& shift)
{
    const auto host = v.copyToHost();
    const auto view = host.view();
    std::vector<Vec3> result(view.size());
    for (sizeType i = 0; i < view.size(); ++i)
    {
        result[i] = view[i] + shift;
    }
    return result;
}

/* @brief the part of a distributed mesh made of a uniform base mesh: the processor patches of
 * the base boundary become processor faces, appended to the internal faces in base patch order,
 * the others stay physical patches. The geometry moves by shift into the part's global position:
 * a faithful decomposition shares one global coordinate system across ranks, as decomposePar
 * produces, which the exchange of ghost cell centres requires.
 */
UnstructuredMesh splitBaseMesh(
    const Executor exec,
    const UnstructuredMesh& baseMesh,
    const std::vector<PartPatch>& patches,
    const Vec3 shift
)
{
    const auto& bMesh = baseMesh.boundaryMesh();
    const auto& baseOffset = bMesh.offset();
    NF_ASSERT(patches.size() + 1 == baseOffset.size(), "one PartPatch per base patch");
    const auto nCells = static_cast<label>(baseMesh.nCells());
    const auto nInternalFaces = static_cast<localIdx>(baseMesh.nInternalFaces());

    // internal faces, followed by the processor faces
    const auto cellCenters = shifted(baseMesh.cellCenters(), shift);
    auto faceCenters = shifted(baseMesh.faceCenters(), shift);
    std::vector<Vec3> faceNormals;
    std::vector<scalar> faceAreas;
    std::vector<label> faceOwners;
    std::vector<label> faceNeighbours;
    appendFaces(faceNormals, baseMesh.faceNormals(), 0, nInternalFaces);
    appendFaces(faceAreas, baseMesh.faceAreas(), 0, nInternalFaces);
    appendFaces(faceOwners, baseMesh.faceOwners(), 0, nInternalFaces);
    appendFaces(faceNeighbours, baseMesh.faceNeighbors(), 0, nInternalFaces);
    faceCenters.resize(static_cast<sizeType>(nInternalFaces));
    const auto bFaceCenters = shifted(bMesh.faceCenters(), shift);
    const auto bOwnerCenters = shifted(bMesh.ownerCellCenters(), shift);

    ProcessorPatches procPatches;
    procPatches.distributed = true;
    std::vector<label> bOwners;
    std::vector<Vec3> bCenters, bOwnerCC, bNormals, bUnitNormals, bDelta;
    std::vector<scalar> bAreas, bWeights, bDeltaCoeffs;
    std::vector<localIdx> offset {0};
    for (sizeType patchi = 0; patchi < patches.size(); ++patchi)
    {
        const auto start = baseOffset[patchi];
        const auto end = baseOffset[patchi + 1];
        if (patches[patchi].isProc)
        {
            appendFaces(faceNormals, bMesh.faceNormals(), start, end);
            appendFaces(faceAreas, bMesh.faceAreas(), start, end);
            appendFaces(faceOwners, bMesh.faceOwners(), start, end);
            for (localIdx bfi = start; bfi < end; ++bfi)
            {
                faceCenters.push_back(bFaceCenters[static_cast<sizeType>(bfi)]);
                faceNeighbours.push_back(
                    nCells + static_cast<label>(procPatches.nProcFaces() + bfi - start)
                );
            }
            procPatches.offset.push_back(procPatches.nProcFaces() + end - start);
            procPatches.neighbourRank.push_back(patches[patchi].neighbourRank);
            continue;
        }
        appendFaces(bOwners, bMesh.faceOwners(), start, end);
        appendFaces(bNormals, bMesh.faceNormals(), start, end);
        appendFaces(bAreas, bMesh.faceAreas(), start, end);
        appendFaces(bUnitNormals, bMesh.faceUnitNormals(), start, end);
        appendFaces(bDelta, bMesh.delta(), start, end);
        appendFaces(bWeights, bMesh.weights(), start, end);
        appendFaces(bDeltaCoeffs, bMesh.deltaCoeffs(), start, end);
        for (localIdx bfi = start; bfi < end; ++bfi)
        {
            bCenters.push_back(bFaceCenters[static_cast<sizeType>(bfi)]);
            bOwnerCC.push_back(bOwnerCenters[static_cast<sizeType>(bfi)]);
        }
        offset.push_back(offset.back() + end - start);
    }

    BoundaryMesh boundaryMesh(
        exec,
        {exec, bOwners},
        {exec, bCenters},
        {exec, bOwnerCC},
        {exec, bNormals},
        {exec, bAreas},
        {exec, bUnitNormals},
        {exec, bDelta},
        {exec, bWeights},
        {exec, bDeltaCoeffs},
        offset
    );

    return UnstructuredMesh(
        exec,
        {exec, shifted(baseMesh.points(), shift)},
        baseMesh.cellVolumes(),
        {exec, cellCenters},
        {exec, faceNormals},
        {exec, faceCenters},
        {exec, faceAreas},
        {exec, faceOwners},
        {exec, faceNeighbours},
        std::move(boundaryMesh),
        std::move(procPatches)
    );
}

} // namespace

/** @brief Creates a 1D uniform mesh partition for the current MPI rank.
 *
 *  The global domain spans [0, 1].  Each rank owns a contiguous slab of
 *  nCells cells.  Regular (physical) boundary patches appear on the domain
 *  boundary; processor faces are created where partitions share a face.
 */
UnstructuredMesh create1DUniformMeshPart(const Executor exec, const localIdx nCells)
{
    mpi::Environment mpiEnviron;
    const auto rank = static_cast<localIdx>(mpiEnviron.rank());
    const auto nRanks = static_cast<localIdx>(mpiEnviron.sizeRank());
    const scalar lx {static_cast<scalar>(1.0) / static_cast<scalar>(nRanks)};

    // the base boundary patches are [xmin, xmax]
    const std::vector<PartPatch> patches {{rank != 0, rank - 1}, {rank != nRanks - 1, rank + 1}};
    return splitBaseMesh(
        exec,
        create1DUniformMesh(exec, nCells, lx),
        patches,
        Vec3(static_cast<scalar>(rank) * lx, 0, 0)
    );
}

/** @brief Builds the local 2D mesh partition for a given rank.
 *
 *  The global domain is the unit square [0,1] x [0,1] partitioned into a
 *  ranksXPart x ranksYPart grid of square subdomains (ranksXPart == ranksYPart,
 *  totalRanks == ranksXPart * ranksXPart).  Each part is an nCells x nCells
 *  hex slab (one cell thick in z).  Boundary patches that sit on the global
 *  domain boundary remain regular; patches shared with a neighbouring partition
 *  become processor faces.
 */
UnstructuredMesh create2DUniformMeshPart(
    const Executor exec, const localIdx nCells, const localIdx totalRanks, const localIdx rank
)
{
    // totalRanks == ranksXPart * ranksXPart and ranksXPart == ranksYPart.
    localIdx ranksXPart = 1;
    while (ranksXPart * ranksXPart < totalRanks)
    {
        ++ranksXPart;
    }
    NF_ASSERT(
        ranksXPart * ranksXPart == totalRanks,
        "create2DUniformMeshPart requires totalRanks to be a perfect square"
    );
    const localIdx ranksYPart = ranksXPart;

    const localIdx rankX = rank % ranksXPart;
    const localIdx rankY = rank / ranksXPart;

    // Each part is a square subdomain so that the parts tile the unit square.
    const scalar lx = static_cast<scalar>(1.0) / static_cast<scalar>(ranksXPart);
    const scalar ly = static_cast<scalar>(1.0) / static_cast<scalar>(ranksYPart);

    // the base boundary patches are [xmin, xmax, ymin, ymax]
    const std::vector<PartPatch> patches {
        {rankX != 0, rank - 1},
        {rankX != ranksXPart - 1, rank + 1},
        {rankY != 0, rank - ranksXPart},
        {rankY != ranksYPart - 1, rank + ranksXPart}
    };
    return splitBaseMesh(
        exec,
        create2DUniformMesh(exec, nCells, nCells, lx, ly),
        patches,
        Vec3(static_cast<scalar>(rankX) * lx, static_cast<scalar>(rankY) * ly, 0)
    );
}

/** @brief Builds the local 2D mesh partition for a given rank using x-only decomposition.
 *
 *  The global domain is the unit square [0,1] x [0,1] partitioned into
 *  totalRanks x 1 strips along x.  Each part is an nCells x nCells hex slab
 *  (one cell thick in z) of width 1/totalRanks.  ymin and ymax patches are
 *  always regular; xmin is regular only on rank 0 and xmax only on the last rank.
 */
UnstructuredMesh create2DUniformMeshPartX(
    const Executor exec, const localIdx nCells, const localIdx totalRanks, const localIdx rank
)
{
    const scalar lx = static_cast<scalar>(1.0) / static_cast<scalar>(totalRanks);

    // the base boundary patches are [xmin, xmax, ymin, ymax]
    const std::vector<PartPatch> patches {
        {rank != 0, rank - 1}, {rank != totalRanks - 1, rank + 1}, {false, -1}, {false, -1}
    };
    return splitBaseMesh(
        exec,
        create2DUniformMesh(exec, nCells, nCells, lx, 1.0),
        patches,
        Vec3(static_cast<scalar>(rank) * lx, 0, 0)
    );
}

CommunicationPattern computeCommunicationPattern(const UnstructuredMesh& mesh)
{
    if (!mesh.isDistributed())
    {
        return {};
    }

    // one entry per rank and the total, so the counts are not empty on a rank without processor
    // faces, which takes part in the distributed solve
    const mpi::Environment mpiEnviron;
    std::vector<int> sendCounts(static_cast<sizeType>(mpiEnviron.sizeRank()) + 1, 0);
    const auto& patches = mesh.procPatches();
    for (sizeType patchi = 0; patchi < patches.neighbourRank.size(); ++patchi)
    {
        // several patches can share a neighbour rank
        const auto patchSize =
            static_cast<int>(patches.offset[patchi + 1] - patches.offset[patchi]);
        sendCounts[static_cast<sizeType>(patches.neighbourRank[patchi])] += patchSize;
        sendCounts.back() += patchSize;
    }

    // the global ids of the cells behind the processor faces, in processor face order as the
    // off-diagonal sparsity reads them
    const auto nInternalFaces = static_cast<localIdx>(mesh.nInternalFaces());
    const auto globalOffset = mesh.globalOffset();
    Vector<int> ownerIds(mesh.exec(), mesh.nProcFaces());
    const auto [ids, owners] = views(ownerIds, mesh.faceOwners());
    parallelFor(
        mesh.exec(),
        {0, static_cast<localIdx>(mesh.nProcFaces())},
        NEON_LAMBDA(const localIdx i) {
            ids[i] = static_cast<int>(owners[nInternalFaces + i] + globalOffset);
        },
        "packOwnerGlobalIds"
    );
    const auto neighbourIds = neighbourFaceValues<int>(mesh, ownerIds.view()).copyToHost();
    const auto received = neighbourIds.view();

    return {sendCounts, {received.begin(), received.end()}, {}, mpiEnviron};
}

} // namespace NeoN
