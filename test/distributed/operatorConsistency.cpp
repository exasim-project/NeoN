// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "../dsl/common.hpp"
#include "partitioning.hpp"

namespace dsl = NeoN::dsl;
using Catch::randomizeVector;

namespace NeoN
{

TEST_CASE("Distributed operators match serial")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const scalar tol = 1000 * std::numeric_limits<scalar>::epsilon();

    NeoN::mpi::Environment mpiEnviron;
    const localIdx cellsPerRank = 4;
    const localIdx nCells = cellsPerRank * mpiEnviron.sizeRank();
    const localIdx offset = cellsPerRank * mpiEnviron.rank();

    auto mesh = create1DUniformMesh(exec, nCells);
    auto meshPart = create1DUniformMeshPart(exec, cellsPerRank);

    auto u = fvcc::VolumeField<scalar>(
        exec, "u", mesh, fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh)
    );
    srand(42);
    randomizeVector(u);
    u.correctBoundaryConditions();
    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    uPart.correctBoundaryConditions();

    const auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto gamma = fvcc::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 0.01);
    fill(gamma.boundaryData().value(), 0.01);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    const scalar direction = GENERATE(scalar(1), scalar(-1));
    auto phi = fvcc::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    fill(phi.internalVector(), direction);
    {
        auto phiB = phi.boundaryData().value().copyToHost();
        phiB.view()[0] = -direction;
        phiB.view()[1] = direction;
        phi.boundaryData().value() = phiB.copyToExecutor(exec);
    }
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron, true);

    auto requireMatchesSerial = [&](const Vector<scalar>& serial, const Vector<scalar>& parallel)
    {
        // CHECK instead of REQUIRE, so all ranks still reach the same communication calls
        const auto serialH = serial.copyToHost();
        const auto parallelH = parallel.copyToHost();
        for (localIdx i = 0; i < cellsPerRank; ++i)
        {
            CHECK(
                parallelH.view()[i]
                == Catch::Approx(serialH.view()[offset + i]).epsilon(tol).margin(tol)
            );
        }
    };

    auto schemes = [](const std::string& post)
    {
        return Dictionary {
            {"divSchemes",
             Dictionary {
                 {"div(phi" + post + ",u" + post + ")",
                  TokenList({std::string("Gauss"), std::string("linear")})}
             }},
            {"laplacianSchemes",
             Dictionary {
                 {"laplacian(gamma" + post + ",u" + post + ")",
                  TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")})
                 }
             }}
        };
    };

    SECTION("explicit div with flux " + std::to_string(direction) + " on " + execName)
    {
        const auto scheme = GENERATE(
            TokenList({std::string("Gauss"), std::string("upwind")}),
            TokenList({std::string("Gauss"), std::string("linearUpwind")}),
            TokenList({std::string("Gauss"), std::string("limitedLinear"), scalar(1)}),
            TokenList({std::string("Gauss"), std::string("vanLeer")})
        );
        auto serialOp = fvcc::DivOperator(dsl::Operator::Type::Explicit, phi, u, scheme);
        auto parallelOp = fvcc::DivOperator(dsl::Operator::Type::Explicit, phiPart, uPart, scheme);
        Vector<scalar> serial(exec, nCells, zero<scalar>());
        Vector<scalar> parallel(exec, cellsPerRank, zero<scalar>());
        serialOp.explicitOperation(serial);
        parallelOp.explicitOperation(parallel);
        requireMatchesSerial(serial, parallel);
    }

    SECTION("explicit laplacian on " + execName)
    {
        const Input scheme =
            TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")});
        dsl::SpatialOperator serialOp = dsl::exp::laplacian(gamma, u);
        dsl::SpatialOperator parallelOp = dsl::exp::laplacian(gammaPart, uPart);
        serialOp.read(scheme);
        parallelOp.read(scheme);
        Vector<scalar> serial(exec, nCells, zero<scalar>());
        Vector<scalar> parallel(exec, cellsPerRank, zero<scalar>());
        serialOp.explicitOperation(serial);
        parallelOp.explicitOperation(parallel);
        requireMatchesSerial(serial, parallel);
    }

    SECTION("matrix relaxation with flux " + std::to_string(direction) + " on " + execName)
    {
        // central convection dominates, so the relaxed diagonal is the off-diagonal sum
        auto expr = dsl::imp::div(phi, u) - dsl::imp::laplacian(gamma, u);
        expr.read(schemes(""));
        auto ls = expr.assemble(mesh, 1.0, 1.0, {});
        auto exprPart = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart);
        exprPart.read(schemes("Part"));
        auto lsPart = exprPart.assemble(meshPart, 1.0, 1.0, {});

        dsl::applyMatrixRelaxation(ls, u, 0.7);
        dsl::applyMatrixRelaxation(lsPart, uPart, 0.7);

        requireMatchesSerial(ls.matrix().diag(), lsPart.matrix().diag());
        requireMatchesSerial(ls.rhs(), lsPart.rhs());
    }

    SECTION("reference cell on rank 1 with flux " + std::to_string(direction) + " on " + execName)
    {
        const localIdx refCell = 1;
        const scalar refValue = 4.25;
        dsl::SetReference<scalar> setRef(cellsPerRank + refCell, refValue);
        dsl::SetReference<scalar> setRefPart(
            mpiEnviron.rank() == 1 ? std::optional<localIdx>(refCell) : std::nullopt, refValue
        );

        auto expr = dsl::imp::div(phi, u) - dsl::imp::laplacian(gamma, u);
        expr.read(schemes(""));
        auto ls = expr.assemble(mesh, 1.0, 1.0, {&setRef});
        auto exprPart = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart);
        exprPart.read(schemes("Part"));
        auto lsPart = exprPart.assemble(meshPart, 1.0, 1.0, {&setRefPart});
        auto lsPartUnpinned = exprPart.assemble(meshPart, 1.0, 1.0, {});

        requireMatchesSerial(ls.matrix().diag(), lsPart.matrix().diag());
        requireMatchesSerial(ls.rhs(), lsPart.rhs());

        // only the reference row changes
        const auto diag = lsPart.matrix().diag().copyToHost();
        const auto diagUnpinned = lsPartUnpinned.matrix().diag().copyToHost();
        const auto rhs = lsPart.rhs().copyToHost();
        const auto rhsUnpinned = lsPartUnpinned.rhs().copyToHost();
        for (localIdx i = 0; i < cellsPerRank; ++i)
        {
            const bool pinned = mpiEnviron.rank() == 1 && i == refCell;
            const scalar d = diagUnpinned.view()[i];
            const scalar r = rhsUnpinned.view()[i];
            CHECK(diag.view()[i] == Catch::Approx(pinned ? 2 * d : d).epsilon(tol).margin(tol));
            CHECK(
                rhs.view()[i]
                == Catch::Approx(pinned ? r + d * refValue : r).epsilon(tol).margin(tol)
            );
        }
    }
}

}
