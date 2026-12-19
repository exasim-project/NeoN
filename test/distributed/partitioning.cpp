// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "../dsl/common.hpp"
#include "partitioning.hpp"

namespace dsl = NeoN::dsl;


namespace NeoN
{

namespace
{

/* @brief the part of one rank: 12 cells with the values 1 to 12 and 11 internal faces with the
 * fluxes 1 to 11, split into three parts with one face per patch
 */
struct PartExpectation
{
    sizeType nBoundaryFaces;
    std::vector<localIdx> neighbourRank;
    std::vector<int> sendCounts;
    std::vector<int> recvIdx;
    std::vector<scalar> cellValues; // the owned cells, then the ghost cells
    std::vector<scalar> faceFluxes; // the internal faces, then the processor faces
    std::vector<localIdx> boundaryRows;
};

const std::vector<PartExpectation> PARTS {
    {1, {1}, {0, 1, 0, 1}, {4}, {1, 2, 3, 4, 5}, {1, 2, 3, 4}, {0, 3}},
    {0, {0, 2}, {1, 0, 1, 2}, {3, 8}, {5, 6, 7, 8, 4, 9}, {5, 6, 7, -4, 8}, {0, 3}},
    {1, {1}, {0, 1, 0, 1}, {7}, {9, 10, 11, 12, 8}, {9, 10, 11, -8}, {3, 0}}
};

std::vector<Vec3> equalComponents(const std::vector<scalar>& values)
{
    std::vector<Vec3> result;
    for (const auto value : values)
    {
        result.push_back(value * one<Vec3>());
    }
    return result;
}

}

TEST_CASE("Distributed")
{
    skipUnlessRanks(3);
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const auto nCells = 12;
    NeoN::mpi::Environment mpiEnviron;
    const auto& expected = PARTS[static_cast<sizeType>(mpiEnviron.rank())];
    auto meshPart = create1DUniformMeshPart(exec, nCells / mpiEnviron.sizeRank());

    SECTION("Has correct partitioned 1d mesh" + execName)
    {
        REQUIRE(meshPart.nCells() == nCells / mpiEnviron.sizeRank());
        REQUIRE(meshPart.nInternalFaces() == 3);
        REQUIRE(meshPart.isDistributed());
        REQUIRE(meshPart.nBoundaryFaces() == expected.nBoundaryFaces);
        REQUIRE(meshPart.nProcFaces() == expected.neighbourRank.size());
        REQUIRE(meshPart.procPatches().neighbourRank == expected.neighbourRank);
    }

    SECTION("Has consistent face geometry " + execName)
    {
        detail::requireConsistentPartGeometry(meshPart, 1.0 / nCells);
    }

    SECTION("Can create correct communication pattern " + execName)
    {
        auto commPattern = computeCommunicationPattern(meshPart);
        REQUIRE(commPattern.sendCounts == expected.sendCounts);
        REQUIRE(commPattern.recvIdx == expected.recvIdx);
    }

    auto mesh = create1DUniformMesh(exec, nCells);
    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh);
    auto uVals =
        std::vector<scalar> {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
    auto u = finiteVolume::cellCentred::VolumeField<scalar>(
        exec, "U", mesh, Vector<scalar>(exec, uVals), volBCs
    );
    auto volVecBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<Vec3>>(mesh);
    auto vecU = finiteVolume::cellCentred::VolumeField<Vec3>(
        exec, "U", mesh, Vector<Vec3>(exec, equalComponents(uVals)), volVecBCs
    );

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto phiInternal =
        Vector<scalar>(exec, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0});
    phi.internalVector() = phiInternal;

    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto uVecPart = detail::oneDPartitionField(vecU, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron, true);
    uPart.correctBoundaryConditions();
    uVecPart.correctBoundaryConditions();

    SECTION("Has correct partitioned VolumeField" + execName)
    {
        // the owned cells, then one ghost cell per processor face
        REQUIRE(uPart.nOwned() == nCells / mpiEnviron.sizeRank());
        REQUIRE(
            uPart.internalVector().size()
            == static_cast<sizeType>(uPart.nOwned()) + meshPart.nProcFaces()
        );
        // only the physical patches remain boundaries
        REQUIRE(uPart.boundaryData().value().size() == meshPart.nBoundaryFaces());
        REQUIRE_THAT(uPart.internalVector(), Equals(expected.cellValues));
        REQUIRE_THAT(
            uVecPart.internalVector(), Equals(equalComponents(expected.cellValues), Approx {1e-32})
        );
        const std::vector<scalar> boundaryValues(expected.nBoundaryFaces, 0.0);
        REQUIRE_THAT(uPart.boundaryData().value(), Equals(boundaryValues));
        REQUIRE_THAT(
            uVecPart.boundaryData().value(), Equals(equalComponents(boundaryValues), Approx {1e-32})
        );
    }

    SECTION("An owned-only vector gets ghost cells that are not exchanged " + execName)
    {
        // the boundary data of an exchanged field, without the ghost values that go with it
        const Vector<scalar> owned(exec, static_cast<sizeType>(uPart.nOwned()), 5.0);

        const fvcc::VolumeField<scalar> field(
            exec, "field", meshPart, owned, uPart.boundaryData(), uPart.boundaryConditions()
        );

        REQUIRE(uPart.boundaryData().ghostsExchanged());
        REQUIRE_FALSE(field.boundaryData().ghostsExchanged());
    }

    SECTION("Has correct partitioned SurfaceField" + execName)
    {
        // the internal faces, then the processor faces; a processor face points out of the rank, so
        // the flux of the global face on the left of a rank changes its sign
        REQUIRE(phiPart.boundaryData().value().size() == meshPart.nBoundaryFaces());
        REQUIRE_THAT(phiPart.internalVector(), Equals(expected.faceFluxes));
    }

    SECTION("Can produce correct sparsity pattern and face-to-matrix address" + execName)
    {
        using CsrSparsityType = NeoN::la::CsrSparsityPattern<NeoN::localIdx>;
        using CooSparsityType = NeoN::la::CooSparsityPattern<NeoN::localIdx>;

        auto [sp, mi] =
            NeoN::la::createSparsityPatternFaceToMatrixAddress<CsrSparsityType>(meshPart);

        SECTION("Can produce internal rowOffs and colIdx " + execName)
        {
            auto rowPtrExp = std::vector<localIdx> {0, 2, 5, 8, 10};
            auto colIdxExp = std::vector<localIdx> {0, 1, 0, 1, 2, 1, 2, 3, 2, 3};

            REQUIRE_THAT(sp->rowOffs(), Equals(rowPtrExp, EqualInt()));
            REQUIRE_THAT(sp->colIdxs(), Equals(colIdxExp, EqualInt()));
        }

        REQUIRE_THAT(mi->diagOffset(), Equals(I({0, 1, 1, 1}), EqualInt()));
        REQUIRE_THAT(mi->ownerOffset(), Equals(I({1, 2, 2}), EqualInt()));
        REQUIRE_THAT(mi->neighbourOffset(), Equals(I({0, 0, 0}), EqualInt()));

        // boundary sparsity now includes processor faces (layout [physical | processor]) so their
        // diagonal contribution can be reversed by removeBoundaryContributions. rowIdxs lists the
        // owner cell of each physical boundary face followed by each processor boundary face.
        auto bsp = NeoN::la::createBoundarySparsityPattern<CooSparsityType>(meshPart, *mi);
        REQUIRE_THAT(bsp->rowIdxs(), Equals(expected.boundaryRows, EqualInt()));
    }
}

}
