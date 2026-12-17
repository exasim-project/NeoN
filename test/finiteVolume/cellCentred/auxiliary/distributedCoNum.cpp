// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"
#include "NeoN/distributed/communicationPattern.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace
{

/* mesh as a part of a decomposed mesh, with the processor patches procPatches */
NeoN::UnstructuredMesh
withProcPatches(const NeoN::UnstructuredMesh& mesh, NeoN::ProcessorPatches procPatches)
{
    return {
        mesh.exec(),
        mesh.points(),
        mesh.cellVolumes(),
        mesh.cellCenters(),
        mesh.faceNormals(),
        mesh.faceCenters(),
        mesh.faceAreas(),
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        mesh.boundaryMesh(),
        std::move(procPatches)
    };
}

/* a part of a decomposed mesh without cells, with nPatches empty physical patches */
NeoN::UnstructuredMesh emptyPart(const NeoN::Executor& exec, NeoN::localIdx nPatches)
{
    using namespace NeoN;
    BoundaryMesh boundaryMesh(
        exec,
        labelVector(exec, 0),
        vectorVector(exec, 0),
        vectorVector(exec, 0),
        vectorVector(exec, 0),
        scalarVector(exec, 0),
        vectorVector(exec, 0),
        vectorVector(exec, 0),
        scalarVector(exec, 0),
        scalarVector(exec, 0),
        std::vector<localIdx>(static_cast<sizeType>(nPatches + 1), 0)
    );
    return UnstructuredMesh(
        exec,
        vectorVector(exec, 0),
        scalarVector(exec, 0),
        vectorVector(exec, 0),
        vectorVector(exec, 0),
        vectorVector(exec, 0),
        scalarVector(exec, 0),
        labelVector(exec, 0),
        labelVector(exec, 0),
        boundaryMesh,
        ProcessorPatches {{0}, {}, true}
    );
}

/* the face flux on every face of mesh, the physical patches included */
fvcc::SurfaceField<NeoN::scalar> uniformFlux(const NeoN::UnstructuredMesh& mesh, NeoN::scalar flux)
{
    std::vector<fvcc::SurfaceBoundary<NeoN::scalar>> bcs;
    for (NeoN::localIdx patchi = 0; patchi < static_cast<NeoN::localIdx>(mesh.nBoundaries());
         ++patchi)
    {
        NeoN::Dictionary dict;
        dict.insert("type", std::string("fixedValue"));
        dict.insert("fixedValue", flux);
        bcs.push_back(fvcc::SurfaceBoundary<NeoN::scalar>(mesh, dict, patchi));
    }
    fvcc::SurfaceField<NeoN::scalar> result(mesh.exec(), "flux", mesh, bcs);
    NeoN::fill(result.internalVector(), flux);
    result.correctBoundaryConditions();
    return result;
}

}

TEST_CASE("Distributed Courant Number")
{
    NeoN::mpi::Environment mpiEnviron;

    auto [execName, exec] = GENERATE(allAvailableExecutor());

    SECTION("distributed computeCoNum matches serial result on partitioned 1D mesh: " + execName)
    {
        const NeoN::localIdx nCells = 12; // 3 ranks × 4 cells each

        // Serial reference: non-distributed global mesh, MPI allReduce block is skipped
        auto meshGlobal = NeoN::create1DUniformMesh(exec, nCells);

        std::vector<fvcc::SurfaceBoundary<NeoN::scalar>> bcsGlobal;
        for (auto patchi : I<NeoN::localIdx> {0, 1})
        {
            NeoN::Dictionary dict;
            dict.insert("type", std::string("fixedValue"));
            dict.insert("fixedValue", 1.0);
            bcsGlobal.push_back(fvcc::SurfaceBoundary<NeoN::scalar>(meshGlobal, dict, patchi));
        }
        fvcc::SurfaceField<NeoN::scalar> sfGlobal(exec, "sf", meshGlobal, bcsGlobal);
        NeoN::fill(sfGlobal.internalVector(), 1.0);
        sfGlobal.correctBoundaryConditions();

        const auto [maxCoNumRef, meanCoNumRef] = fvcc::computeCoNum(sfGlobal, 0.01);

        // Distributed: each rank owns nCells/sizeRank cells
        auto meshPart = NeoN::create1DUniformMeshPart(exec, nCells / mpiEnviron.sizeRank());
        auto sfPart = NeoN::oneDPartitionField(sfGlobal, meshPart, mpiEnviron, true);

        const auto [maxCoNum, meanCoNum] = fvcc::computeCoNum(sfPart, 0.01);

        REQUIRE(maxCoNum == Catch::Approx(maxCoNumRef));
        REQUIRE(meanCoNum == Catch::Approx(meanCoNumRef));
    }

    // Ranks 0 and 1 share the unit square, split along x into 2 x 2 cell parts; rank 2 holds a
    // part that touches no other rank. A collective guarded by the local processor faces would
    // leave rank 2 out and hang ranks 0 and 1.
    REQUIRE(mpiEnviron.sizeRank() == 3);
    const auto rank = static_cast<NeoN::localIdx>(mpiEnviron.rank());
    const NeoN::scalar dt = 0.01;

    SECTION("a rank with cells but without processor faces takes part: " + execName)
    {
        // rank 2 has twice the cell size and four times the flux of the strips, so the
        // largest Courant number is rank 2's own
        const auto isolated = NeoN::create2DUniformMesh(exec, 2, 2);
        const auto expectedMax = fvcc::computeCoNum(uniformFlux(isolated, 4.0), dt).first;
        const auto mesh = rank < 2 ? NeoN::create2DUniformMeshPartX(exec, 2, 2, rank)
                                   : withProcPatches(isolated, {{0}, {}, true});

        const auto maxCoNum = fvcc::computeCoNum(uniformFlux(mesh, rank < 2 ? 1.0 : 4.0), dt).first;

        REQUIRE(mesh.isDistributed());
        REQUIRE(mesh.globalOffset() == 4 * rank);
        REQUIRE(NeoN::computeCommunicationPattern(mesh).recvIdx.size() == (rank < 2 ? 2u : 0u));
        REQUIRE(maxCoNum == Catch::Approx(expectedMax));
    }

    SECTION("a rank without cells takes part: " + execName)
    {
        const auto global = NeoN::create2DUniformMesh(exec, 4, 2);
        const auto [maxCoNumRef, meanCoNumRef] = fvcc::computeCoNum(uniformFlux(global, 1.0), dt);
        const auto mesh =
            rank < 2 ? NeoN::create2DUniformMeshPartX(exec, 2, 2, rank) : emptyPart(exec, 3);

        const auto [maxCoNum, meanCoNum] = fvcc::computeCoNum(uniformFlux(mesh, 1.0), dt);

        REQUIRE(mesh.globalOffset() == 4 * rank);
        REQUIRE(NeoN::computeCommunicationPattern(mesh).recvIdx.size() == (rank < 2 ? 2u : 0u));
        REQUIRE(maxCoNum == Catch::Approx(maxCoNumRef));
        REQUIRE(meanCoNum == Catch::Approx(meanCoNumRef));
    }
}
