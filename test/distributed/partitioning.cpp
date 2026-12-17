// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <cstdlib>

#include "catch2_common.hpp"

#include "../dsl/common.hpp"
#include "NeoN/mesh/unstructured/haloMap.hpp"

namespace dsl = NeoN::dsl;


namespace NeoN
{

TEST_CASE("Distributed")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const auto nCells = 12;
    NeoN::mpi::Environment mpiEnviron;
    auto meshPart = create1DUniformMeshPart(exec, nCells / mpiEnviron.sizeRank());

    SECTION("Has correct partitioned 1d mesh" + execName)
    {
        REQUIRE(meshPart.nCells() == nCells / mpiEnviron.sizeRank());
        REQUIRE(meshPart.nInternalFaces() == 3);
        REQUIRE(meshPart.isDistributed());

        SECTION_IF(mpiEnviron.rank() == 0, "Rank == 0 has correct proc boundary " + execName)
        {
            REQUIRE(meshPart.nBoundaryFaces() == 1);
            REQUIRE(meshPart.nProcFaces() == 1);
            REQUIRE(meshPart.procPatches().nPatches() == 1);
        }
        SECTION_IF(mpiEnviron.rank() == 1, "Rank 1 has correct proc boundary " + execName)
        {
            REQUIRE(meshPart.nBoundaryFaces() == 0);
            REQUIRE(meshPart.nProcFaces() == 2);
            REQUIRE(meshPart.procPatches().nPatches() == 2);
        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank == 2 has correct proc boundary " + execName)
        {
            REQUIRE(meshPart.nBoundaryFaces() == 1);
            REQUIRE(meshPart.nProcFaces() == 1);
            REQUIRE(meshPart.procPatches().nPatches() == 1);
        }
    }

    SECTION("Has consistent local boundary geometry " + execName)
    {
        const scalar tol = 100 * std::numeric_limits<scalar>::epsilon();
        const auto& bMesh = meshPart.boundaryMesh();
        const auto owners = bMesh.faceOwners().copyToHost();
        const auto faceCenters = bMesh.faceCenters().copyToHost();
        const auto ownerCenters = bMesh.ownerCellCenters().copyToHost();
        const auto normals = bMesh.faceNormals().copyToHost();
        const auto delta = bMesh.delta().copyToHost();
        const auto deltaCoeffs = bMesh.deltaCoeffs().copyToHost();
        const auto cellCenters = meshPart.cellCenters().copyToHost();

        for (localIdx bfi = 0; bfi < meshPart.nBoundaryFaces(); ++bfi)
        {
            const auto d = faceCenters.view()[bfi] - ownerCenters.view()[bfi];
            REQUIRE(mag(ownerCenters.view()[bfi] - cellCenters.view()[owners.view()[bfi]]) < tol);
            REQUIRE(mag(delta.view()[bfi] - d) < tol);
            REQUIRE((d & normals.view()[bfi]) > 0);
            REQUIRE(deltaCoeffs.view()[bfi] * mag(d) == Catch::Approx(1.0));
        }
    }

    SECTION("Has consistent processor face geometry " + execName)
    {
        // a processor face points out of its owner, its neighbour is the ghost cell behind it
        const scalar tol = 100 * std::numeric_limits<scalar>::epsilon();
        const auto nInternal = meshPart.nInternalFaces();
        const auto owners = meshPart.faceOwners().copyToHost();
        const auto neighbours = meshPart.faceNeighbors().copyToHost();
        const auto faceCenters = meshPart.faceCenters().copyToHost();
        const auto normals = meshPart.faceNormals().copyToHost();
        const auto cellCenters = meshPart.cellCenters().copyToHost();
        REQUIRE(meshPart.faceOwners().size() == nInternal + meshPart.nProcFaces());
        REQUIRE(neighbours.size() == nInternal + meshPart.nProcFaces());

        for (localIdx g = 0; g < static_cast<localIdx>(meshPart.nProcFaces()); ++g)
        {
            const auto facei = static_cast<localIdx>(nInternal) + g;
            REQUIRE(neighbours.view()[facei] == static_cast<label>(meshPart.nCells()) + g);
            const auto d = faceCenters.view()[facei] - cellCenters.view()[owners.view()[facei]];
            REQUIRE((d & normals.view()[facei]) > 0);
            REQUIRE(mag(d) == Catch::Approx(0.5 / static_cast<scalar>(nCells)).margin(tol));
        }
    }

    SECTION("Can create correct communication pattern " + execName)
    {
        auto commPattern = computeCommunicationPattern(meshPart);
        SECTION_IF(mpiEnviron.rank() == 0, "Rank 0 has correct proc boundary " + execName)
        {
            auto sendCountsExp = std::vector<int> {0, 1, 0, 1};
            auto neighRanksExp = std::vector<localIdx> {1};
            auto recvIdxExp = std::vector<int> {4};
            REQUIRE(meshPart.procPatches().neighbourRank == neighRanksExp);
            REQUIRE(commPattern.sendCounts == sendCountsExp);
            REQUIRE(commPattern.recvIdx == recvIdxExp);
        }
        SECTION_IF(mpiEnviron.rank() == 1, "Rank 1 has correct proc boundary " + execName)
        {
            auto sendCountsExp = std::vector<int> {1, 0, 1, 2};
            auto neighRanksExp = std::vector<localIdx> {0, 2};
            auto recvIdxExp = std::vector<int> {3, 8};
            REQUIRE(meshPart.procPatches().neighbourRank == neighRanksExp);
            REQUIRE(commPattern.sendCounts == sendCountsExp);
            REQUIRE(commPattern.recvIdx == recvIdxExp);
        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank 2 has correct proc boundary " + execName)
        {
            auto sendCountsExp = std::vector<int> {0, 1, 0, 1};
            auto neighRanksExp = std::vector<localIdx> {1};
            auto recvIdxExp = std::vector<int> {7};
            REQUIRE(meshPart.procPatches().neighbourRank == neighRanksExp);
            REQUIRE(commPattern.sendCounts == sendCountsExp);
            REQUIRE(commPattern.recvIdx == recvIdxExp);
        }
    }

    auto mesh = create1DUniformMesh(exec, nCells);
    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh);
    auto uVals =
        std::vector<scalar> {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
    auto u = finiteVolume::cellCentred::VolumeField<scalar>(
        exec, "U", mesh, Vector<scalar>(exec, uVals), volBCs
    );
    auto volVecBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<Vec3>>(mesh);
    auto o = one<Vec3>();
    auto vecVals = std::vector<Vec3> {
        1 * o, 2 * o, 3 * o, 4 * o, 5 * o, 6 * o, 7 * o, 8 * o, 9 * o, 10 * o, 11 * o, 12 * o
    };
    auto vecU = finiteVolume::cellCentred::VolumeField<Vec3>(
        exec, "U", mesh, Vector<Vec3>(exec, vecVals), volVecBCs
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
        SECTION_IF(mpiEnviron.rank() == 0, "Rank 0 has correct " + execName)
        {
            // the owned cells, then the ghost cell 5 behind the processor face
            auto uPartExp = std::vector<scalar> {1.0, 2.0, 3.0, 4.0, 5.0};
            auto uVecPartExp = std::vector<Vec3> {
                1.0 * one<Vec3>(),
                2.0 * one<Vec3>(),
                3.0 * one<Vec3>(),
                4.0 * one<Vec3>(),
                5.0 * one<Vec3>()
            };
            REQUIRE_THAT(uPart.internalVector(), Equals(uPartExp));
            REQUIRE_THAT(uVecPart.internalVector(), Equals(uVecPartExp, Approx {1e-32}));
            auto uPartBoundExp = std::vector<scalar> {0.0};
            auto uVecPartBoundExp = std::vector<Vec3> {0.0 * one<Vec3>()};
            REQUIRE_THAT(uPart.boundaryData().value(), Equals(uPartBoundExp));
            REQUIRE_THAT(uVecPart.boundaryData().value(), Equals(uVecPartBoundExp, Approx {1e-32}));
        }
        SECTION_IF(mpiEnviron.rank() == 1, "Rank 1 has correct " + execName)
        {
            auto uPartExp = std::vector<scalar> {5.0, 6.0, 7.0, 8.0, 4.0, 9.0};
            auto uVecPartExp = std::vector<Vec3> {
                5.0 * one<Vec3>(),
                6.0 * one<Vec3>(),
                7.0 * one<Vec3>(),
                8.0 * one<Vec3>(),
                4.0 * one<Vec3>(),
                9.0 * one<Vec3>()
            };
            REQUIRE_THAT(uPart.internalVector(), Equals(uPartExp));
            REQUIRE_THAT(uVecPart.internalVector(), Equals(uVecPartExp, Approx {1e-32}));

        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank 2 has correct " + execName)
        {
            auto uPartExp = std::vector<scalar> {9.0, 10.0, 11.0, 12.0, 8.0};
            auto uVecPartExp = std::vector<Vec3> {
                9.0 * one<Vec3>(),
                10.0 * one<Vec3>(),
                11.0 * one<Vec3>(),
                12.0 * one<Vec3>(),
                8.0 * one<Vec3>()
            };
            REQUIRE_THAT(uPart.internalVector(), Equals(uPartExp));
            REQUIRE_THAT(uVecPart.internalVector(), Equals(uVecPartExp, Approx {1e-32}));
            auto uPartBoundExp = std::vector<scalar> {0.0};
            auto uVecPartBoundExp = std::vector<Vec3> {0.0 * one<Vec3>()};
            REQUIRE_THAT(uPart.boundaryData().value(), Equals(uPartBoundExp));
            REQUIRE_THAT(uVecPart.boundaryData().value(), Equals(uVecPartBoundExp, Approx {1e-32}));
        }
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

    SECTION("A field built from a pending exchange copies its result " + execName)
    {
        // staged through host buffers, a GPU field's ghost cells change only when the exchange
        // completes, so a copy taken before that keeps the old ones
        setenv("NEON_FORCE_HOST_BUFFER", "1", 1);
        const auto rank = static_cast<scalar>(mpiEnviron.rank());
        fill(uPart.internalVector(), 100.0 + rank, {0, uPart.nOwned()});
        uPart.boundaryData().startHaloExchange(
            cellHaloMap(meshPart), uPart.internalVector().view(), uPart.ghostView()
        );

        const fvcc::VolumeField<scalar> field(
            exec, "field", meshPart, uPart.internalVector(), uPart.boundaryData(), volBCs
        );
        unsetenv("NEON_FORCE_HOST_BUFFER");

        // the owned cells, then one ghost per neighbour rank in rank order
        std::vector<scalar> expected(static_cast<sizeType>(uPart.nOwned()), 100.0 + rank);
        for (const auto neighbour : meshPart.procPatches().neighbourRank)
        {
            expected.push_back(100.0 + static_cast<scalar>(neighbour));
        }
        REQUIRE_THAT(field.internalVector(), Equals(expected));
    }

    SECTION("Has correct partitioned SurfaceField" + execName)
    {
        // the internal faces, then the processor faces; a processor face points out of the rank, so
        // the flux of the global face on the left of a rank changes its sign
        REQUIRE(phiPart.boundaryData().value().size() == meshPart.nBoundaryFaces());
        SECTION_IF(mpiEnviron.rank() == 0, "Rank 0 has correct proc boundary " + execName)
        {
            auto phiExp = std::vector<scalar> {1.0, 2.0, 3.0, 4.0};
            REQUIRE_THAT(phiPart.internalVector(), Equals(phiExp));
        }
        SECTION_IF(mpiEnviron.rank() == 1, "Rank 1 has correct proc boundary " + execName)
        {
            auto phiExp = std::vector<scalar> {5.0, 6.0, 7.0, -4.0, 8.0};
            REQUIRE_THAT(phiPart.internalVector(), Equals(phiExp));
        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank 2 has correct proc boundary " + execName)
        {
            auto phiExp = std::vector<scalar> {9.0, 10.0, 11.0, -8.0};
            REQUIRE_THAT(phiPart.internalVector(), Equals(phiExp));
        }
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

        const auto& diagOffset = mi->diagOffset();
        const auto& ownerOffset = mi->ownerOffset();
        const auto& neighOffset = mi->neighbourOffset();

        SECTION_IF(mpiEnviron.rank() == 0, "Rank 0 has correct offsets " + execName)
        {
            REQUIRE_THAT(diagOffset, Equals(I({0, 1, 1, 1}), EqualInt()));
            REQUIRE_THAT(ownerOffset, Equals(I({1, 2, 2}), EqualInt()));
            REQUIRE_THAT(neighOffset, Equals(I({0, 0, 0}), EqualInt()));
        }
        SECTION_IF(mpiEnviron.rank() == 1, "Rank 1 has correct offsets " + execName)
        {
            REQUIRE_THAT(diagOffset, Equals(I({0, 1, 1, 1}), EqualInt()));
            REQUIRE_THAT(ownerOffset, Equals(I({1, 2, 2}), EqualInt()));
            REQUIRE_THAT(neighOffset, Equals(I({0, 0, 0}), EqualInt()));
        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank 2 has correct offsets " + execName)
        {
            REQUIRE_THAT(diagOffset, Equals(I({0, 1, 1, 1}), EqualInt()));
            REQUIRE_THAT(ownerOffset, Equals(I({1, 2, 2}), EqualInt()));
            REQUIRE_THAT(neighOffset, Equals(I({0, 0, 0}), EqualInt()));
        }

        // boundary sparsity now includes processor faces (layout [physical | processor]) so their
        // diagonal contribution can be reversed by removeBoundaryContributions. rowIdxs lists the
        // owner cell of each physical boundary face followed by each processor boundary face.
        auto bsp = NeoN::la::createBoundarySparsityPattern<CooSparsityType>(meshPart, *mi);
        SECTION_IF(mpiEnviron.rank() == 0, "Rank 0 has correct boundary sparsity " + execName)
        {
            REQUIRE_THAT(bsp->rowIdxs(), Equals(I({0, 3}), EqualInt()));
        }
        SECTION_IF(mpiEnviron.rank() == 1, "Rank 1 has correct boundary sparsity " + execName)
        {
            REQUIRE_THAT(bsp->rowIdxs(), Equals(I({0, 3}), EqualInt()));
        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank 2 has correct boundary sparsity " + execName)
        {
            REQUIRE_THAT(bsp->rowIdxs(), Equals(I({3, 0}), EqualInt()));
        }
    }
}

}
