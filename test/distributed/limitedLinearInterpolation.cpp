// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace NeoN
{

TEST_CASE("Distributed limitedLinearV interpolation and weights match serial")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const scalar k = GENERATE(1.0, 0.5);
    const scalar direction = GENERATE(1.0, -1.0);
    const scalar slope = GENERATE(1.5, 2.0);
    INFO("executor: " << execName << ", k = " << k << ", flux sign = " << direction);
    INFO("directional slope = " << slope);
    const scalar tol = 1000 * std::numeric_limits<scalar>::epsilon();

    mpi::Environment mpiEnviron;
    const localIdx cellsPerRank = 4;
    const localIdx nCells = cellsPerRank * mpiEnviron.sizeRank();
    const localIdx offset = cellsPerRank * mpiEnviron.rank();
    auto mesh = create1DUniformMesh(exec, nCells);
    auto meshPart = create1DUniformMeshPart(exec, cellsPerRank);

    // At each partition interface dU = (2,1,0) and G_upwind & d = (slope,0,0).
    // Both adjacent cell gradients use a processor-face contribution. The two slopes
    // exercise fractional and fully central blends, unlike a fixed-direction field.
    std::vector<Vec3> values(static_cast<sizeType>(nCells));
    for (localIdx i = 0; i < nCells; ++i)
    {
        values[static_cast<sizeType>(i)] = Vec3(2 * i, i % 2 == 0 ? 1 : 0, 0);
    }
    for (localIdx split = cellsPerRank; split < nCells; split += cellsPerRank)
    {
        const scalar base = 2 * (split - 1);
        values[static_cast<sizeType>(split - 2)] = Vec3(base + 2 - 2 * slope, 1, 0);
        values[static_cast<sizeType>(split + 1)] = Vec3(base + 2 * slope, 0, 0);
    }

    fvcc::VolumeField<Vec3> u(
        exec, "u", mesh, fvcc::createCalculatedBCs<fvcc::VolumeBoundary<Vec3>>(mesh)
    );
    u.internalVector() = Vector<Vec3>(exec, values);
    fill(u.boundaryData().value(), zero<Vec3>());
    u.correctBoundaryConditions();
    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    uPart.correctBoundaryConditions();

    fvcc::SurfaceField<scalar> flux(
        exec, "flux", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh)
    );
    fill(flux.internalVector(), direction);
    auto fluxBoundary = flux.boundaryData().value().copyToHost();
    fluxBoundary.view()[0] = -direction;
    fluxBoundary.view()[1] = direction;
    flux.boundaryData().value() = fluxBoundary.copyToExecutor(exec);
    auto fluxPart = detail::oneDPartitionField(flux, meshPart, mpiEnviron);

    fvcc::SurfaceInterpolation<Vec3> scheme(
        exec, mesh, TokenList({std::string("limitedLinearV"), k})
    );
    fvcc::SurfaceInterpolation<Vec3> schemePart(
        exec, meshPart, TokenList({std::string("limitedLinearV"), k})
    );
    fvcc::SurfaceField<Vec3> out(
        exec, "out", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<Vec3>>(mesh)
    );
    fvcc::SurfaceField<Vec3> outPart(
        exec,
        "outPart",
        meshPart,
        fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<Vec3>>(meshPart)
    );
    fvcc::SurfaceField<scalar> weights(
        exec, "weights", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh)
    );
    fvcc::SurfaceField<scalar> weightsPart(
        exec,
        "weightsPart",
        meshPart,
        fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(meshPart)
    );

    // Repeated evaluations also exercise reuse of the cached processor displacement.
    scheme.interpolate(flux, u, out);
    schemePart.interpolate(fluxPart, uPart, outPart);
    scheme.weight(flux, u, weights);
    schemePart.weight(fluxPart, uPart, weightsPart);

    const auto serial = out.internalVector().copyToHost();
    const auto parallel = outPart.internalVector().copyToHost();
    const auto serialWeights = weights.internalVector().copyToHost();
    const auto parallelWeights = weightsPart.internalVector().copyToHost();
    for (localIdx i = 0; i < meshPart.nInternalFaces(); ++i)
    {
        INFO("internal face: " << i);
        for (sizeType c = 0; c < 3; ++c)
        {
            CHECK(
                parallel.view()[i][c]
                == Catch::Approx(serial.view()[offset + i][c]).margin(tol)
            );
        }
        CHECK(
            parallelWeights.view()[i]
            == Catch::Approx(serialWeights.view()[offset + i]).margin(tol)
        );
    }

    const auto boundary = outPart.boundaryData().value().copyToHost();
    const auto boundaryWeights = weightsPart.boundaryData().value().copyToHost();
    const auto owners = meshPart.boundaryMesh().faceOwners().copyToHost();
    const auto nPhysical = meshPart.nBoundaryFaces();
    const scalar limiter = std::min(2 * (4 * slope / 5 - 1) / k, scalar(1));
    for (localIdx pfi = 0; pfi < meshPart.nProcBoundaryFaces(); ++pfi)
    {
        const auto bfi = nPhysical + pfi;
        const bool leftInterface = owners.view()[bfi] == 0;
        const localIdx face = offset + owners.view()[bfi] - (leftInterface ? 1 : 0);
        INFO("processor face: " << pfi << ", serial face: " << face);
        const Vec3 lower = values[static_cast<sizeType>(face)];
        const Vec3 upper = values[static_cast<sizeType>(face + 1)];
        const Vec3 upwind = direction > 0 ? lower : upper;
        const Vec3 expected = limiter * (scalar(0.5) * (lower + upper)) + (1 - limiter) * upwind;
        for (sizeType c = 0; c < 3; ++c)
        {
            // CHECK keeps every rank participating in subsequent test-generator iterations.
            CHECK(boundary.view()[bfi][c] == Catch::Approx(serial.view()[face][c]).margin(tol));
            CHECK(boundary.view()[bfi][c] == Catch::Approx(expected[c]).margin(tol));
        }
        const scalar expectedWeight =
            leftInterface ? 1 - serialWeights.view()[face] : serialWeights.view()[face];
        CHECK(boundaryWeights.view()[bfi] == Catch::Approx(expectedWeight).margin(tol));
    }

    const auto serialBoundary = out.boundaryData().value().copyToHost();
    for (localIdx bfi = 0; bfi < nPhysical; ++bfi)
    {
        const localIdx serialBfi = mpiEnviron.rank() == 0 ? 0 : 1;
        for (sizeType c = 0; c < 3; ++c)
        {
            CHECK(
                boundary.view()[bfi][c]
                == Catch::Approx(serialBoundary.view()[serialBfi][c]).margin(tol)
            );
        }
        CHECK(boundaryWeights.view()[bfi] == Catch::Approx(1).margin(tol));
    }
}

} // namespace NeoN
