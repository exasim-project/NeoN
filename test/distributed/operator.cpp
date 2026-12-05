// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "../dsl/common.hpp"
#include "NeoN/linearAlgebra/rowAccess.hpp"

namespace dsl = NeoN::dsl;
using Catch::randomizeVector;

namespace NeoN
{

auto GENERATE_INPUT = [](std::string scheme, std::string post)
{
    auto constructDiv = [](auto post) { return "div(phi" + post + ",U" + post + ")"; };
    auto constructGamma = [](auto post) { return "laplacian(gamma" + post + ",U" + post + ")"; };

    return NeoN::Dictionary {
        {
            "laplacianSchemes",
            NeoN::Dictionary {
                {constructGamma(post),
                 NeoN::TokenList(
                     {std::string("Gauss"), std::string("linear"), std::string("uncorrected")}
                 )}
            },
        },
        {"divSchemes",
         NeoN::Dictionary {{constructDiv(post), NeoN::TokenList({std::string("Gauss"), scheme})}}}
    };
};

TEST_CASE("Distributed Operator - scalar")
{
    float epsilon = 1e-32;

    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto input = GENERATE_INPUT("upwind", "");
    auto inputPart = GENERATE_INPUT("upwind", "Part");

    auto nCells = 12;
    auto meshGlobal = create1DUniformMesh(exec, nCells);
    auto mesh = create1DUniformMesh(exec, nCells);

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh);
    auto u = finiteVolume::cellCentred::VolumeField<scalar>(
        exec, "U", mesh, Vector<scalar>(exec, nCells, 2.0 * one<scalar>()), volBCs
    );
    auto p = finiteVolume::cellCentred::VolumeField<scalar>(
        exec, "p", mesh, Vector<scalar>(exec, nCells, 2.0 * one<scalar>()), volBCs
    );

    srand(42);
    randomizeVector(u);
    randomizeVector(p);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);

    fill(phi.internalVector(), 1.0);
    srand(42);
    randomizeVector(phi.internalVector());
    fill(gamma.internalVector(), 2.0);

    // assembly on global mesh
    auto expr = dsl::imp::div(phi, u) - dsl::imp::laplacian(gamma, u);
    expr.read(input);
    dsl::SetReference<scalar, localIdx> setRef(0, 0.0);
    auto ls = expr.assemble(mesh, 1.0, 1.0, {&setRef});

    NeoN::mpi::Environment mpiEnviron;
    auto meshPart = create1DUniformMeshPart(exec, meshGlobal.nCells() / mpiEnviron.sizeRank());

    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto pPart = detail::oneDPartitionField(p, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto exprDist = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart);

    exprDist.read(inputPart);

    // in the distributed system global cell 0 is on rank 0
    dsl::SetReference<scalar, localIdx> setRefDist(
        mpiEnviron.rank() == 0 ? std::optional<localIdx>(0) : std::nullopt, 0.0
    );
    auto lsDst = exprDist.assemble(meshPart, 1.0, 1.0, {&setRefDist});

    fill(ls.rhs(), 2.0);
    fill(lsDst.rhs(), 2.0);

    localIdx firstElement = 0;
    localIdx lastElement = 0;
    SECTION_IF(mpiEnviron.rank() == 0, "Correct mtx on rank 0")
    {
        lastElement = 10;
        REQUIRE_THAT(
            lsDst.matrix().values(), Equals(take(ls.matrix().values(), {firstElement, lastElement}))
        );
    }
    SECTION_IF(mpiEnviron.rank() == 1, "Correct mtx on rank 1")
    {
        firstElement = 12;
        lastElement = 22;
        REQUIRE_THAT(
            lsDst.matrix().values(), Equals(take(ls.matrix().values(), {firstElement, lastElement}))
        );
    }
    SECTION_IF(mpiEnviron.rank() == 2, "Correct mtx on rank 2")
    {
        firstElement = 24;
        lastElement = 34;
        REQUIRE_THAT(
            lsDst.matrix().values(), Equals(take(ls.matrix().values(), {firstElement, lastElement}))
        );
    }

    // The global 12-cell 1D CSR matrix has 34 values (row 0: 2 entries, rows 1-10: 3 each,
    // row 11: 2 entries). Proc-boundary off-diagonal entries sit at:
    //   off(3,4)=global[10], off(4,3)=global[11], off(7,8)=global[22], off(8,7)=global[23].
    // These are excluded from each rank's main matrix and stored in offDiagonalMatrix instead.
    //
    // rowIdxs are stored as LOCAL row indices (no global offset applied), colIdxs stay global as
    // they identify the remote neighbour cell.
    SECTION("Correct offDiagonalMatrix on partitioned mesh")
    {
        SECTION_IF(mpiEnviron.rank() == 0, "Rank 0 offDiagonalMatrix matches off(3,4)")
        {
            REQUIRE_THAT(
                lsDst.offDiagonalMatrix().values(), Equals(take(ls.matrix().values(), {10, 11}))
            );
            std::shared_ptr<const NeoN::la::CooSparsityPattern<localIdx>> cooSparsity =
                lsDst.offDiagonalMatrix().sparsity();
            // global offset on rank 0 is 0, so local row index equals global cell 3
            REQUIRE_THAT(cooSparsity->rowIdxs(), Equals(I {3}, EqualInt()));
            REQUIRE_THAT(cooSparsity->colIdxs(), Equals(I {4}, EqualInt()));
        }
        SECTION_IF(mpiEnviron.rank() == 1, "Rank 1 offDiagonalMatrix matches off(4,3) and off(7,8)")
        {
            auto globalHost = ls.matrix().values().copyToHost();
            auto globalView = globalHost.view();
            std::vector<scalar> expected = {globalView[11], globalView[22]};
            REQUIRE_THAT(lsDst.offDiagonalMatrix().values(), Equals(expected));
            std::shared_ptr<const NeoN::la::CooSparsityPattern<localIdx>> cooSparsity =
                lsDst.offDiagonalMatrix().sparsity();
            // global offset on rank 1 is 4, so global cells 4 and 7 map to local rows 0 and 3
            REQUIRE_THAT(cooSparsity->rowIdxs(), Equals(I {0, 3}, EqualInt()));
            REQUIRE_THAT(cooSparsity->colIdxs(), Equals(I {3, 8}, EqualInt()));
        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank 2 offDiagonalMatrix matches off(8,7)")
        {
            REQUIRE_THAT(
                lsDst.offDiagonalMatrix().values(), Equals(take(ls.matrix().values(), {23, 24}))
            );
            std::shared_ptr<const NeoN::la::CooSparsityPattern<localIdx>> cooSparsity =
                lsDst.offDiagonalMatrix().sparsity();
            // global offset on rank 2 is 8, so global cell 8 maps to local row 0
            REQUIRE_THAT(cooSparsity->rowIdxs(), Equals(I {0}, EqualInt()));
            REQUIRE_THAT(cooSparsity->colIdxs(), Equals(I {7}, EqualInt()));
        }
    }

#if NF_WITH_GINKGO
    Dictionary solverDict {
        {{"solver", std::string {"Ginkgo"}},
         {"type", "solver::Gmres"},
         {"criteria", Dictionary {{{"iteration", 200}, {"relative_residual_norm", 1e-7}}}}}
    };

    auto solver = NeoN::la::Solver(exec, solverDict);
    auto x = Vector<scalar>(exec, 12);
    fill(x, 0.0);

    auto xPart = Vector<scalar>(exec, 4);
    fill(xPart, 0.0);

    auto solverStats = solver.solve(ls, x);
    auto solverStatsDist = solver.solve(lsDst, xPart);

    scalar finalResNorm = solverStats.entries[0].finalResNorm;
    scalar finalResNormDist = solverStatsDist.entries[0].finalResNorm;

    REQUIRE(finalResNormDist == Catch::Approx(finalResNorm).margin(1e-6));

    SECTION_IF(mpiEnviron.rank() == 0, "Correct solution on rank 0")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {0, 4}), Approx {1e-4}));
    }
    SECTION_IF(mpiEnviron.rank() == 1, "Correct solution on rank 1")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {4, 8}), Approx {1e-4}));
    }
    SECTION_IF(mpiEnviron.rank() == 2, "Correct solution on rank 2")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {8, 12}), Approx {1e-4}));
    }
#endif
}

TEST_CASE("Distributed Operator - vec3")
{
    float epsilon = 1e-32;

    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto input = GENERATE_INPUT("upwind", "");
    auto inputPart = GENERATE_INPUT("upwind", "Part");

    auto nCells = 12;
    auto meshGlobal = create1DUniformMesh(exec, nCells);
    auto mesh = create1DUniformMesh(exec, nCells);

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<Vec3>>(mesh);
    auto u = finiteVolume::cellCentred::VolumeField<Vec3>(
        exec, "U", mesh, Vector<Vec3>(exec, nCells, 2.0 * one<Vec3>()), volBCs
    );

    srand(42);
    randomizeVector(u);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);

    fill(phi.internalVector(), 1.0);
    srand(42);
    randomizeVector(phi.internalVector());
    fill(gamma.internalVector(), 2.0);

    // assembly on global mesh
    auto expr = dsl::imp::div(phi, u) - dsl::imp::laplacian(gamma, u);
    expr.read(input);
    dsl::SetReference<Vec3, localIdx> setRef(0, zero<Vec3>());
    auto ls = expr.assemble(mesh, 1.0, 1.0, {&setRef});

    NeoN::mpi::Environment mpiEnviron;
    auto meshPart = create1DUniformMeshPart(exec, meshGlobal.nCells() / mpiEnviron.sizeRank());

    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto exprDist = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart);

    exprDist.read(inputPart);

    // in the distributed system global cell 0 is on rank 0
    dsl::SetReference<Vec3, localIdx> setRefDist(
        mpiEnviron.rank() == 0 ? std::optional<localIdx>(0) : std::nullopt, zero<Vec3>()
    );
    auto lsDst = exprDist.assemble(meshPart, 1.0, 1.0, {&setRefDist});

    fill(ls.rhs(), 2.0 * one<Vec3>());
    fill(lsDst.rhs(), 2.0 * one<Vec3>());

    localIdx firstElement = 0;
    localIdx lastElement = 0;
    SECTION_IF(mpiEnviron.rank() == 0, "Correct mtx on rank 0")
    {
        lastElement = 10;
        REQUIRE_THAT(
            lsDst.matrix().values(), Equals(take(ls.matrix().values(), {firstElement, lastElement}))
        );
    }
    SECTION_IF(mpiEnviron.rank() == 1, "Correct mtx on rank 1")
    {
        firstElement = 12;
        lastElement = 22;
        REQUIRE_THAT(
            lsDst.matrix().values(), Equals(take(ls.matrix().values(), {firstElement, lastElement}))
        );
    }
    SECTION_IF(mpiEnviron.rank() == 2, "Correct mtx on rank 2")
    {
        firstElement = 24;
        lastElement = 34;
        REQUIRE_THAT(
            lsDst.matrix().values(), Equals(take(ls.matrix().values(), {firstElement, lastElement}))
        );
    }

    // The global 12-cell 1D CSR matrix has 34 values (row 0: 2 entries, rows 1-10: 3 each,
    // row 11: 2 entries). Proc-boundary off-diagonal entries sit at:
    //   off(3,4)=global[10], off(4,3)=global[11], off(7,8)=global[22], off(8,7)=global[23].
    // These are excluded from each rank's main matrix and stored in offDiagonalMatrix instead.
    SECTION("Correct offDiagonalMatrix on partitioned mesh")
    {
        SECTION_IF(mpiEnviron.rank() == 0, "Rank 0 offDiagonalMatrix matches global off(3,4)")
        {
            REQUIRE_THAT(
                lsDst.offDiagonalMatrix().values(), Equals(take(ls.matrix().values(), {10, 11}))
            );
            std::shared_ptr<const NeoN::la::CooSparsityPattern<localIdx>> cooSparsity =
                lsDst.offDiagonalMatrix().sparsity();
            REQUIRE_THAT(cooSparsity->rowIdxs(), Equals(I {3}, EqualInt()));
            REQUIRE_THAT(cooSparsity->colIdxs(), Equals(I {4}, EqualInt()));
        }
        SECTION_IF(
            mpiEnviron.rank() == 1, "Rank 1 offDiagonalMatrix matches global off(4,3) and off(7,8)"
        )
        {
            auto globalHost = ls.matrix().values().copyToHost();
            auto globalView = globalHost.view();
            std::vector<Vec3> expected = {globalView[11], globalView[22]};
            REQUIRE_THAT(lsDst.offDiagonalMatrix().values(), Equals(expected));
            std::shared_ptr<const NeoN::la::CooSparsityPattern<localIdx>> cooSparsity =
                lsDst.offDiagonalMatrix().sparsity();
            // rowIdxs are LOCAL row indices; global offset on rank 1 is 4, so global cells
            // 4 and 7 map to local rows 0 and 3 (already in ascending order after sorting).
            REQUIRE_THAT(cooSparsity->rowIdxs(), Equals(I {0, 3}, EqualInt()));
            REQUIRE_THAT(cooSparsity->colIdxs(), Equals(I {3, 8}, EqualInt()));
        }
        SECTION_IF(mpiEnviron.rank() == 2, "Rank 2 offDiagonalMatrix matches global off(8,7)")
        {
            REQUIRE_THAT(
                lsDst.offDiagonalMatrix().values(), Equals(take(ls.matrix().values(), {23, 24}))
            );
            std::shared_ptr<const NeoN::la::CooSparsityPattern<localIdx>> cooSparsity =
                lsDst.offDiagonalMatrix().sparsity();
            // rowIdxs are LOCAL row indices; global offset on rank 2 is 8, so global cell
            // 8 maps to local row 0.
            REQUIRE_THAT(cooSparsity->rowIdxs(), Equals(I {0}, EqualInt()));
            REQUIRE_THAT(cooSparsity->colIdxs(), Equals(I {7}, EqualInt()));
        }
    }

#if NF_WITH_GINKGO
    Dictionary solverDict {
        {{"solver", std::string {"Ginkgo"}},
         {"type", "solver::Gmres"},
         {"criteria", Dictionary {{{"iteration", 200}, {"relative_residual_norm", 1e-7}}}}}
    };

    auto solver = NeoN::la::Solver(exec, solverDict);
    auto x = Vector<Vec3>(exec, 12);
    fill(x, zero<Vec3>());

    auto xPart = Vector<Vec3>(exec, 4);
    fill(xPart, zero<Vec3>());

    auto solverStats = solver.solve(ls, x);
    auto solverStatsDist = solver.solve(lsDst, xPart);

    scalar finalResNorm = solverStats.entries[0].finalResNorm;
    scalar finalResNormDist = solverStatsDist.entries[0].finalResNorm;

    REQUIRE(finalResNormDist == Catch::Approx(finalResNorm).margin(1e-6));

    SECTION_IF(mpiEnviron.rank() == 0, "Correct solution on rank 0")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {0, 4}), Approx {1e-4}));
    }
    SECTION_IF(mpiEnviron.rank() == 1, "Correct solution on rank 1")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {4, 8}), Approx {1e-4}));
    }
    SECTION_IF(mpiEnviron.rank() == 2, "Correct solution on rank 2")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {8, 12}), Approx {1e-4}));
    }
#endif
}

// Validates the distributed scalar-matrix / Vec3-rhs solve (segregated vector solve):
// GinkgoSolver::solveDist(LinearSystem<scalar, Vec3, ...>, Vector<Vec3>). The matrix
// coefficients are scalar and shared across the three rhs components; the distributed
// solution and per-component convergence must match the serial solve of the same global system.
TEST_CASE("Distributed Operator - scalar matrix, Vec3 rhs")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto input = GENERATE_INPUT("upwind", "");
    auto inputPart = GENERATE_INPUT("upwind", "Part");

    auto nCells = 12;
    auto meshGlobal = create1DUniformMesh(exec, nCells);
    auto mesh = create1DUniformMesh(exec, nCells);

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<Vec3>>(mesh);
    auto u = finiteVolume::cellCentred::VolumeField<Vec3>(
        exec, "U", mesh, Vector<Vec3>(exec, nCells, 2.0 * one<Vec3>()), volBCs
    );
    srand(42);
    randomizeVector(u);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    fill(phi.internalVector(), 1.0);
    srand(42);
    randomizeVector(phi.internalVector());
    fill(gamma.internalVector(), 2.0);

    // assemble into a scalar coefficient matrix with a Vec3 rhs (segregated vector-solve form).
    // SetReference pins cell 0 to remove the constant null space; for scalar-matrix assembly the
    // post-assembly functor is dispatched via PostAssemblyBase::applyScalarMatrix.
    dsl::SetReference<Vec3, localIdx> setRef(0, zero<Vec3>());
    auto expr = dsl::imp::div(phi, u) - dsl::imp::laplacian(gamma, u);
    expr.read(input);
    auto ls = expr.template assemble<scalar>(mesh, 1.0, 1.0, {&setRef});

    NeoN::mpi::Environment mpiEnviron;
    auto meshPart = create1DUniformMeshPart(exec, meshGlobal.nCells() / mpiEnviron.sizeRank());

    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto exprDist = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart);
    exprDist.read(inputPart);
    // in the distributed system global cell 0 is on rank 0
    dsl::SetReference<Vec3, localIdx> setRefDist(
        mpiEnviron.rank() == 0 ? std::optional<localIdx>(0) : std::nullopt, zero<Vec3>()
    );
    auto lsDst = exprDist.template assemble<scalar>(meshPart, 1.0, 1.0, {&setRefDist});

    fill(ls.rhs(), 2.0 * one<Vec3>());
    fill(lsDst.rhs(), 2.0 * one<Vec3>());

    // matrix coefficients are scalar while the rhs holds Vec3 values
    static_assert(std::is_same_v<
                  std::decay_t<decltype(lsDst.matrix().values())>,
                  NeoN::Vector<NeoN::scalar>>);
    static_assert(std::is_same_v<std::decay_t<decltype(lsDst.rhs())>, NeoN::Vector<NeoN::Vec3>>);

#if NF_WITH_GINKGO
    Dictionary solverDict {
        {{"solver", std::string {"Ginkgo"}},
         {"type", "solver::Gmres"},
         {"criteria", Dictionary {{{"iteration", 200}, {"relative_residual_norm", 1e-7}}}}}
    };

    auto solver = NeoN::la::Solver(exec, solverDict);
    auto x = Vector<Vec3>(exec, 12);
    fill(x, zero<Vec3>());
    auto xPart = Vector<Vec3>(exec, 4);
    fill(xPart, zero<Vec3>());

    // serial scalar-matrix solve on the global system (one scalar matrix, three rhs components)
    auto solverStats = solver.solve(ls, x);
    // distributed scalar-matrix solve -> GinkgoSolver::solveDist(scalar mtx, Vec3 rhs)
    auto solverStatsDist = solver.solve(lsDst, xPart);

    // one solve per velocity component (Ux, Uy, Uz) sharing the scalar matrix
    REQUIRE(solverStats.entries.size() == 3);
    REQUIRE(solverStatsDist.entries.size() == 3);

    // distributed per-component convergence matches the serial reference (same arithmetic,
    // partitioned vs global operator)
    for (sizeType i = 0; i < 3; ++i)
    {
        REQUIRE(
            solverStatsDist.entries[i].finalResNorm
            == Catch::Approx(solverStats.entries[i].finalResNorm).margin(1e-6)
        );
    }

    // the distributed solution slice matches the serial global solution on every rank
    SECTION_IF(mpiEnviron.rank() == 0, "Correct solution on rank 0")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {0, 4}), Approx {1e-4}));
    }
    SECTION_IF(mpiEnviron.rank() == 1, "Correct solution on rank 1")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {4, 8}), Approx {1e-4}));
    }
    SECTION_IF(mpiEnviron.rank() == 2, "Correct solution on rank 2")
    {
        REQUIRE_THAT(xPart, Equals(take(x, {8, 12}), Approx {1e-4}));
    }
#endif
}

#if NF_WITH_GINKGO
TEST_CASE("createGkoMtxDist - local CSR block holds zero-copy view of Matrix values_")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    auto inputPart = GENERATE_INPUT("upwind", "Part");

    constexpr int nCells = 12;
    auto meshGlobal = create1DUniformMesh(exec, nCells);

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(meshGlobal);
    auto u = finiteVolume::cellCentred::VolumeField<scalar>(
        exec, "U", meshGlobal, Vector<scalar>(exec, nCells, 2.0 * one<scalar>()), volBCs
    );
    srand(42);
    randomizeVector(u);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(meshGlobal);
    auto phi = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "phi", meshGlobal, surfaceBCs);
    auto gamma =
        finiteVolume::cellCentred::SurfaceField<scalar>(exec, "gamma", meshGlobal, surfaceBCs);
    fill(phi.internalVector(), 1.0);
    randomizeVector(phi.internalVector());
    fill(gamma.internalVector(), 2.0);

    dsl::SetReference<scalar, localIdx> setRef(0, 0.0);

    NeoN::mpi::Environment mpiEnviron;
    auto meshPart = create1DUniformMeshPart(exec, meshGlobal.nCells() / mpiEnviron.sizeRank());
    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto exprDist = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart);
    exprDist.read(inputPart);
    // in the distributed system global cell 0 is on rank 0
    dsl::SetReference<scalar, localIdx> setRefDist(
        mpiEnviron.rank() == 0 ? std::optional<localIdx>(0) : std::nullopt, 0.0
    );
    auto lsDst = exprDist.assemble(meshPart, 1.0, 1.0, {&setRefDist});

    // Build the distributed Ginkgo matrix
    auto gkoExec = NeoN::la::ginkgo::getGkoExecutor(exec);
    const CommunicationPattern& commPattern = lsDst.commPattern();
    auto comm = gko::experimental::mpi::communicator(
        commPattern.env.comm(), !commPattern.env.gpuAwareMpi()
    );
    std::shared_ptr<gko::experimental::distributed::index_map<NeoN::label, gko::int64>> imapCache;
    std::shared_ptr<gko::matrix::Coo<NeoN::scalar, NeoN::localIdx>> nonLocalMtxCache;
    std::shared_ptr<const gko::LinOp> distMtxCache;
    const scalar* localValPtrCache = nullptr;
    auto createMtx = [&]()
    {
        return NeoN::la::ginkgo::createGkoMtxDist(
            gkoExec,
            comm,
            lsDst.matrix(),
            lsDst.offDiagonalMatrix(),
            commPattern,
            imapCache,
            nonLocalMtxCache,
            distMtxCache,
            localValPtrCache
        );
    };
    auto gkoMtx = createMtx();

    // The local CSR block must share memory with lsDst.matrix().values_
    using dist_mtx = gko::experimental::distributed::Matrix<scalar, label, gko::int64>;
    const auto* distMtxPtr = gko::as<const dist_mtx>(gkoMtx.get());
    auto localLinOp = distMtxPtr->get_local_matrix();
    const auto* localCsr = gko::as<const gko::matrix::Csr<scalar, localIdx>>(localLinOp.get());

    REQUIRE(localCsr->get_const_values() == lsDst.matrix().values().data());

    SECTION("Unchanged value buffer reuses the cached wrapper with refreshed off-diagonal values")
    {
        auto offDiagValues = lsDst.offDiagonalMatrix().values().view();
        const auto nOffDiag = static_cast<localIdx>(offDiagValues.size());
        parallelFor(
            exec,
            {0, nOffDiag},
            NEON_LAMBDA(const localIdx i) { offDiagValues[i] *= 2.0; },
            "scaleOffDiag"
        );

        REQUIRE(createMtx() == gkoMtx);

        const auto* nonLocalCoo = gko::as<const gko::matrix::Coo<scalar, localIdx>>(
            distMtxPtr->get_non_local_matrix().get()
        );
        auto cachedValues =
            gko::make_const_array_view(gkoExec, nOffDiag, nonLocalCoo->get_const_values())
                .copy_to_array();
        cachedValues.set_executor(gkoExec->get_master());
        auto expected = lsDst.offDiagonalMatrix().values().copyToHost();
        for (localIdx i = 0; i < nOffDiag; ++i)
        {
            REQUIRE(cachedValues.get_const_data()[i] == expected.view()[i]);
        }
    }

    SECTION("Changed value buffer rebuilds the wrapper")
    {
        localValPtrCache = nullptr;
        REQUIRE(createMtx() != gkoMtx);
    }

    SECTION("Changed value buffer on one rank rebuilds the wrapper on all ranks")
    {
        // The rebuild is collective: a cache hit on the other ranks must not leave rank 0 alone in
        // the setup collectives.
        if (mpiEnviron.rank() == 0) localValPtrCache = nullptr;
        REQUIRE(createMtx() != gkoMtx);
    }
}

// Distributed counterpart of the serial implicit transform-BC solver test: a scalar matrix with a
// Vec3 RHS and a per-component diagonal correction, solved across ranks via solveDist. The
// off-diagonals (including the halo/offDiagonalMatrix) are left zero so each rank's diagonal block
// is decoupled and the per-rank answer is analytic: x_c = b_c / (D - diagCmpt_c). Covers both the
// standard and the l1ScaledResidual stopping criteria.
TEST_CASE("Distributed implicit transform diagonal solve")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    NeoN::mpi::Environment mpiEnviron;

    const localIdx nCellsLocal = 4;
    auto meshPart = create1DUniformMeshPart(exec, nCellsLocal);
    auto ls = la::createEmptyLinearSystem<scalar, Vec3>(meshPart);
    const localIdx n = ls.rhs().size();

    // a populated communication pattern is what routes Solver::solve to solveDist
    REQUIRE_FALSE(ls.commPattern().sendCounts.empty());

    // diagonal D·I (off-diagonals and halo left zero → decoupled per rank)
    const scalar D = 10.0;
    {
        auto values = ls.matrix().values().view();
        const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view());
        parallelFor(
            exec, {0, n}, NEON_LAMBDA(const localIdx c) { values[ma.diagIdx(c)] = D; }, "setDiag"
        );
    }
    const Vec3 dc(1.0, 2.0, 3.0);
    fill(ls.ensureDiagCmpt(), dc);
    const scalar bVal = 6.0;
    fill(ls.rhs(), Vec3(bVal, bVal, bVal));

    auto requireAnalytic = [&](const Vector<Vec3>& sol)
    {
        auto host = sol.copyToHost();
        auto v = host.view();
        for (localIdx i = 0; i < n; ++i)
        {
            REQUIRE(v[i][0] == Catch::Approx(bVal / (D - dc[0])).margin(1e-8));
            REQUIRE(v[i][1] == Catch::Approx(bVal / (D - dc[1])).margin(1e-8));
            REQUIRE(v[i][2] == Catch::Approx(bVal / (D - dc[2])).margin(1e-8));
        }
    };

    SECTION("standard stopping criterion")
    {
        Dictionary solverDict {
            {{"solver", std::string {"Ginkgo"}},
             {"type", "solver::Cg"},
             {"criteria", Dictionary {{{"iteration", 50}, {"relative_residual_norm", 1e-10}}}}}
        };
        auto solver = la::Solver(exec, solverDict);
        Vector<Vec3> x(exec, n, Vec3(0.0, 0.0, 0.0));
        auto stats = solver.solve(ls, x);
        REQUIRE(stats.entries.size() == 3); // three segregated component solves
        requireAnalytic(x);
    }

    SECTION("l1ScaledResidual stopping criterion")
    {
        Dictionary solverDict {
            {{"solver", std::string {"Ginkgo"}},
             {"type", "solver::Cg"},
             {"l1ScaledResidual", true},
             {"criteria", Dictionary {{{"iteration", 50}, {"absolute_residual_norm", 1e-10}}}}}
        };
        auto solver = la::Solver(exec, solverDict);
        Vector<Vec3> x(exec, n, Vec3(0.0, 0.0, 0.0));
        auto stats = solver.solve(ls, x);
        REQUIRE(stats.entries.size() == 3);
        requireAnalytic(x);
    }
}
#endif // NF_WITH_GINKGO

// Validates the linearUpwind deferred correction across processor boundaries AND through the fused
// div-laplacian operator. The correction is isolated as rhs(linearUpwind) - rhs(upwind) (everything
// else in the fused operator is identical), and the partitioned correction must match the global
// serial correction slice on every rank. The proc-face owner-side-correction exchange reproduces
// the global internal-face correction (a randomised field gives a non-trivial gradient).
TEST_CASE("Distributed Operator - linearUpwind deferred correction (fused)")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const auto nCells = 12;
    auto meshGlobal = create1DUniformMesh(exec, nCells);
    auto mesh = create1DUniformMesh(exec, nCells);

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh);
    auto u = finiteVolume::cellCentred::VolumeField<scalar>(
        exec, "U", mesh, Vector<scalar>(exec, nCells, 2.0 * one<scalar>()), volBCs
    );
    srand(42);
    randomizeVector(u);
    u.correctBoundaryConditions();

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    fill(phi.internalVector(), 1.0);
    srand(42);
    randomizeVector(phi.internalVector());
    fill(gamma.internalVector(), 2.0);

    auto assembleRhsHost =
        [&](UnstructuredMesh& m, auto& uF, auto& phiF, auto& gammaF, const NeoN::Dictionary& inp)
    {
        auto e = dsl::imp::div(phiF, uF) - dsl::imp::laplacian(gammaF, uF);
        e.read(inp);
        return e.assemble(m, 1.0, 1.0, {}).rhs().copyToHost();
    };

    auto rhsUpw = assembleRhsHost(mesh, u, phi, gamma, GENERATE_INPUT("upwind", ""));
    auto rhsLin = assembleRhsHost(mesh, u, phi, gamma, GENERATE_INPUT("linearUpwind", ""));

    NeoN::mpi::Environment mpiEnviron;
    auto meshPart = create1DUniformMeshPart(exec, meshGlobal.nCells() / mpiEnviron.sizeRank());
    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto rhsUpwP =
        assembleRhsHost(meshPart, uPart, phiPart, gammaPart, GENERATE_INPUT("upwind", "Part"));
    auto rhsLinP = assembleRhsHost(
        meshPart, uPart, phiPart, gammaPart, GENERATE_INPUT("linearUpwind", "Part")
    );

    const auto localCells = nCells / mpiEnviron.sizeRank();
    const localIdx offset = static_cast<localIdx>(mpiEnviron.rank()) * localCells;
    for (localIdx i = 0; i < localCells; ++i)
    {
        const scalar globalCorr = rhsLin.view()[offset + i] - rhsUpw.view()[offset + i];
        const scalar partCorr = rhsLinP.view()[i] - rhsUpwP.view()[i];
        INFO("rank " << mpiEnviron.rank() << " local cell " << i);
        REQUIRE(partCorr == Catch::Approx(globalCorr).margin(1e-9));
    }
}

// The linearUpwindV counterpart for a vector field: the directional limiter must also be applied on
// processor faces, so the partitioned correction matches the global serial correction on every
// rank. On a random field the limiter is active on some faces, including faces cut by the
// decomposition.
TEST_CASE("Distributed Operator - linearUpwindV deferred correction (fused)")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const auto nCells = 12;
    auto meshGlobal = create1DUniformMesh(exec, nCells);
    auto mesh = create1DUniformMesh(exec, nCells);

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<Vec3>>(mesh);
    auto u = finiteVolume::cellCentred::VolumeField<Vec3>(
        exec, "U", mesh, Vector<Vec3>(exec, nCells, 2.0 * one<Vec3>()), volBCs
    );
    srand(42);
    randomizeVector(u);
    u.correctBoundaryConditions();

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = finiteVolume::cellCentred::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    fill(phi.internalVector(), 1.0);
    srand(42);
    randomizeVector(phi.internalVector());
    fill(gamma.internalVector(), 2.0);

    auto assembleRhsHost =
        [&](UnstructuredMesh& m, auto& uF, auto& phiF, auto& gammaF, const NeoN::Dictionary& inp)
    {
        auto e = dsl::imp::div(phiF, uF) - dsl::imp::laplacian(gammaF, uF);
        e.read(inp);
        return e.assemble(m, 1.0, 1.0, {}).rhs().copyToHost();
    };

    auto rhsUpw = assembleRhsHost(mesh, u, phi, gamma, GENERATE_INPUT("upwind", ""));
    auto rhsLin = assembleRhsHost(mesh, u, phi, gamma, GENERATE_INPUT("linearUpwindV", ""));

    NeoN::mpi::Environment mpiEnviron;
    auto meshPart = create1DUniformMeshPart(exec, meshGlobal.nCells() / mpiEnviron.sizeRank());
    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto rhsUpwP =
        assembleRhsHost(meshPart, uPart, phiPart, gammaPart, GENERATE_INPUT("upwind", "Part"));
    auto rhsLinP = assembleRhsHost(
        meshPart, uPart, phiPart, gammaPart, GENERATE_INPUT("linearUpwindV", "Part")
    );

    const auto localCells = nCells / mpiEnviron.sizeRank();
    const localIdx offset = static_cast<localIdx>(mpiEnviron.rank()) * localCells;
    for (localIdx i = 0; i < localCells; ++i)
    {
        const Vec3 globalCorr = rhsLin.view()[offset + i] - rhsUpw.view()[offset + i];
        const Vec3 partCorr = rhsLinP.view()[i] - rhsUpwP.view()[i];
        INFO("rank " << mpiEnviron.rank() << " local cell " << i);
        for (sizeType cmpt = 0; cmpt < 3; ++cmpt)
        {
            REQUIRE(partCorr[cmpt] == Catch::Approx(globalCorr[cmpt]).margin(1e-9));
        }
    }
}

// The relaxation sign is taken from the diagonal summed over all ranks. The last rank's diagonal is
// positive while the system's is negative, so with a rank-local sum the last rank would keep its
// rows positive; with the global sum every row is relaxed with the negative sign, as in serial.
TEST_CASE("Distributed relaxation uses the global sign of the system")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    NeoN::mpi::Environment mpiEnviron;
    REQUIRE(mpiEnviron.sizeRank() > 1);

    const localIdx nCellsLocal = 4;
    auto meshPart = create1DUniformMeshPart(exec, nCellsLocal);
    auto ls = la::createEmptyLinearSystem<scalar>(meshPart);
    const localIdx n = ls.rhs().size();

    const bool lastRank = mpiEnviron.rank() == mpiEnviron.sizeRank() - 1;
    const scalar d = lastRank ? 1.0 : -4.0;
    {
        auto values = ls.matrix().values().view();
        const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view());
        parallelFor(
            exec, {0, n}, NEON_LAMBDA(const localIdx c) { values[ma.diagIdx(c)] = d; }, "setDiag"
        );
    }

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(meshPart);
    fvcc::VolumeField<scalar> psi(exec, "psi", meshPart, Vector<scalar>(exec, n, 1.0), volBCs);

    dsl::applyMatrixRelaxation(ls, psi, 0.5);

    // The off-diagonals are zero, so the non-zero values are exactly the n diagonals.
    auto valuesH = ls.matrix().values().copyToHost();
    localIdx nDiag = 0;
    for (localIdx i = 0; i < valuesH.size(); ++i)
    {
        const scalar v = valuesH.view()[i];
        if (v == 0.0) continue;
        INFO("rank " << mpiEnviron.rank() << " value " << i);
        REQUIRE(v == Catch::Approx(-2.0 * std::abs(d)));
        ++nDiag;
    }
    REQUIRE(nDiag == n);
}

// On a partitioned system RowAccess gives each row its coefficients to the neighbouring ranks
// (offDiagonalMatrix) and reports its processor faces as coupled. Local plus remote off-diagonals
// of a row add up to the off-diagonals of the same row of the serial system.
TEST_CASE("Distributed RowAccess")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    NeoN::mpi::Environment mpiEnviron;
    REQUIRE(mpiEnviron.sizeRank() > 1);

    const localIdx nCells = 12;
    auto mesh = create1DUniformMesh(exec, nCells);
    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh);
    auto u = fvcc::VolumeField<scalar>(exec, "U", mesh, Vector<scalar>(exec, nCells, 1.0), volBCs);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = fvcc::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = fvcc::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    fill(phi.internalVector(), 20.0);
    fill(gamma.internalVector(), 2.0);

    auto expr = dsl::imp::div(phi, u) - dsl::imp::laplacian(gamma, u);
    expr.read(GENERATE_INPUT("upwind", ""));
    auto ls = expr.assemble(mesh, 1.0, 1.0, {});

    const localIdx nCellsLocal = nCells / mpiEnviron.sizeRank();
    auto meshPart = create1DUniformMeshPart(exec, nCellsLocal);
    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto exprPart = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart);
    exprPart.read(GENERATE_INPUT("upwind", "Part"));
    auto lsPart = exprPart.assemble(meshPart, 1.0, 1.0, {});
    REQUIRE(lsPart.offDiagonalMatrix().nNonZeros() > 0);

    // per row: local off-diagonal sum, remote sum and count, sum of the coupled iC and the number
    // of physical and coupled boundary faces
    Vector<scalar> offSum(exec, nCellsLocal);
    Vector<scalar> remoteSum(exec, nCellsLocal);
    Vector<localIdx> remoteCount(exec, nCellsLocal);
    Vector<scalar> coupledSum(exec, nCellsLocal);
    Vector<localIdx> physicalCount(exec, nCellsLocal);
    Vector<localIdx> coupledCount(exec, nCellsLocal);
    {
        const auto ra = la::rowAccess(lsPart);
        auto [offSumV, remoteSumV, remoteCountV, coupledSumV, physicalCountV, coupledCountV] =
            views(offSum, remoteSum, remoteCount, coupledSum, physicalCount, coupledCount);
        parallelFor(
            exec,
            {0, nCellsLocal},
            NEON_LAMBDA(const localIdx row) {
                scalar off = 0;
                ra.forEachOffDiagonal(row, [&](const scalar a) { off += a; });
                offSumV[row] = off;

                scalar remote = 0;
                localIdx nRemote = 0;
                ra.forEachRemote(
                    row,
                    [&](const scalar a)
                    {
                        remote += a;
                        ++nRemote;
                    }
                );
                remoteSumV[row] = remote;
                remoteCountV[row] = nRemote;

                scalar coupled = 0;
                localIdx nPhysical = 0;
                localIdx nCoupled = 0;
                ra.forEachBoundary(
                    row,
                    [&](const scalar iC, bool isCoupled)
                    {
                        if (isCoupled)
                        {
                            coupled += iC;
                            ++nCoupled;
                        }
                        else
                        {
                            ++nPhysical;
                        }
                    }
                );
                coupledSumV[row] = coupled;
                physicalCountV[row] = nPhysical;
                coupledCountV[row] = nCoupled;
            },
            "distributedRowAccess"
        );
    }

    const auto offSumH = offSum.copyToHost();
    const auto remoteSumH = remoteSum.copyToHost();
    const auto remoteCountH = remoteCount.copyToHost();
    const auto coupledSumH = coupledSum.copyToHost();
    const auto physicalCountH = physicalCount.copyToHost();
    const auto coupledCountH = coupledCount.copyToHost();

    // expected remote coefficients and coupled iC, grouped by row on the host
    const auto remoteRowsH = lsPart.offDiagonalMatrix().sparsity()->rowIdxs().copyToHost();
    const auto remoteValuesH = lsPart.offDiagonalMatrix().values().copyToHost();
    const auto bndRowsH = lsPart.boundaryMatrix().sparsity()->rowIdxs().copyToHost();
    const auto bndValuesH = lsPart.boundaryMatrix().values().copyToHost();
    const auto nPhysicalFaces = toLocalIdx(meshPart.nBoundaryFaces());
    std::vector<scalar> expectedRemoteSum(static_cast<sizeType>(nCellsLocal), 0.0);
    std::vector<localIdx> expectedRemoteCount(static_cast<sizeType>(nCellsLocal), 0);
    std::vector<scalar> expectedCoupledSum(static_cast<sizeType>(nCellsLocal), 0.0);
    for (localIdx i = 0; i < toLocalIdx(remoteRowsH.size()); ++i)
    {
        const auto row = static_cast<sizeType>(remoteRowsH.view()[i]);
        expectedRemoteSum[row] += remoteValuesH.view()[i];
        ++expectedRemoteCount[row];
    }
    for (localIdx face = nPhysicalFaces; face < toLocalIdx(bndRowsH.size()); ++face)
    {
        expectedCoupledSum[static_cast<sizeType>(bndRowsH.view()[face])] -= bndValuesH.view()[face];
    }

    auto serialH = ls.copyToHost();
    const auto serialV = serialH.view();
    const localIdx first = mpiEnviron.rank() * nCellsLocal;
    for (localIdx row = 0; row < nCellsLocal; ++row)
    {
        const localIdx globalRow = first + row;
        const bool physical = globalRow == 0 || globalRow == nCells - 1;
        const bool coupled =
            (row == 0 && globalRow != 0) || (row == nCellsLocal - 1 && globalRow != nCells - 1);
        INFO("rank " << mpiEnviron.rank() << " row " << row);

        REQUIRE(remoteCountH.view()[row] == (coupled ? 1 : 0));
        REQUIRE(remoteCountH.view()[row] == expectedRemoteCount[static_cast<sizeType>(row)]);
        REQUIRE(
            remoteSumH.view()[row]
            == Catch::Approx(expectedRemoteSum[static_cast<sizeType>(row)]).margin(1e-12)
        );
        REQUIRE(physicalCountH.view()[row] == (physical ? 1 : 0));
        REQUIRE(coupledCountH.view()[row] == (coupled ? 1 : 0));
        REQUIRE(
            coupledSumH.view()[row]
            == Catch::Approx(expectedCoupledSum[static_cast<sizeType>(row)]).margin(1e-12)
        );

        scalar serialOff = 0;
        for (localIdx idx = serialV.matrix.sparsity.rowOffs[globalRow];
             idx < serialV.matrix.sparsity.rowOffs[globalRow + 1];
             ++idx)
        {
            if (serialV.matrix.sparsity.colIdxs[idx] != globalRow)
            {
                serialOff += serialV.matrix.values[idx];
            }
        }
        REQUIRE(
            offSumH.view()[row] + remoteSumH.view()[row] == Catch::Approx(serialOff).margin(1e-9)
        );
    }
}

}
