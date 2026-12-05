// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"
#include "NeoN/linearAlgebra/rowAccess.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoN
{

namespace
{

// Per-row results of one RowAccess kernel, copied to the host.
template<typename ValueType>
struct RowResults
{
    Vector<ValueType> diag;
    Vector<ValueType> offSum;
    Vector<localIdx> offCount;
    Vector<ValueType> remoteSum;
    Vector<localIdx> remoteCount;
    Vector<ValueType> boundarySum;
    Vector<localIdx> boundaryCount;
    Vector<localIdx> coupledCount;
};

// A free function, not a lambda in the test case: nvcc rejects a device lambda inside a generic
// lambda.
template<typename ValueType, typename LinearSystemType>
RowResults<ValueType> visitRows(LinearSystemType& ls)
{
    const auto exec = ls.exec();
    const localIdx n = ls.rhs().size();
    RowResults<ValueType> r {
        Vector<ValueType>(exec, n),
        Vector<ValueType>(exec, n),
        Vector<localIdx>(exec, n),
        Vector<ValueType>(exec, n),
        Vector<localIdx>(exec, n),
        Vector<ValueType>(exec, n),
        Vector<localIdx>(exec, n),
        Vector<localIdx>(exec, n)
    };
    const auto ra = la::rowAccess(ls);
    REQUIRE(ra.nRows() == n);
    auto
        [diag, offSum, offCount, remoteSum, remoteCount, boundarySum, boundaryCount, coupledCount] =
            views(
                r.diag,
                r.offSum,
                r.offCount,
                r.remoteSum,
                r.remoteCount,
                r.boundarySum,
                r.boundaryCount,
                r.coupledCount
            );
    parallelFor(
        exec,
        {0, n},
        NEON_LAMBDA(const localIdx row) {
            diag[row] = ra.diagonal(row);

            auto sum = zero<ValueType>();
            localIdx count = 0;
            ra.forEachOffDiagonal(
                row,
                [&](const ValueType& a)
                {
                    sum = sum + a;
                    ++count;
                }
            );
            offSum[row] = sum;
            offCount[row] = count;

            sum = zero<ValueType>();
            count = 0;
            ra.forEachRemote(
                row,
                [&](const ValueType& a)
                {
                    sum = sum + a;
                    ++count;
                }
            );
            remoteSum[row] = sum;
            remoteCount[row] = count;

            sum = zero<ValueType>();
            count = 0;
            localIdx coupled = 0;
            ra.forEachBoundary(
                row,
                [&](const ValueType& iC, bool isCoupled)
                {
                    sum = sum + iC;
                    ++count;
                    if (isCoupled) ++coupled;
                }
            );
            boundarySum[row] = sum;
            boundaryCount[row] = count;
            coupledCount[row] = coupled;
        },
        "visitRows"
    );
    return r;
}

template<typename ValueType>
void requireClose(const ValueType& got, const ValueType& expected)
{
    if constexpr (std::is_same_v<ValueType, scalar>)
    {
        REQUIRE(got == Catch::Approx(expected).margin(1e-12));
    }
    else
    {
        for (int cmpt = 0; cmpt < 3; ++cmpt)
        {
            REQUIRE(got[cmpt] == Catch::Approx(expected[cmpt]).margin(1e-12));
        }
    }
}

}

// A Laplacian with fixedValue on every patch puts a boundary contribution on the diagonal of each
// boundary cell. On the 2D mesh the corner cells own two boundary faces and the boundary faces are
// stored patch by patch, so the rows of the boundary matrix are not sorted.
TEMPLATE_TEST_CASE("RowAccess", "[template]", scalar, Vec3)
{
    using ValueType = TestType;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto mesh = create2DUniformMesh(exec, 3, 2);
    const localIdx nCells = mesh.nCells();

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 1.0);
    fill(gamma.boundaryData().value(), 1.0);

    std::vector<fvcc::VolumeBoundary<ValueType>> bcs;
    for (localIdx patchi = 0; patchi < toLocalIdx(mesh.nBoundaries()); ++patchi)
    {
        bcs.push_back(fvcc::VolumeBoundary<ValueType>(
            mesh,
            Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", one<ValueType>()}}),
            patchi
        ));
    }
    auto psi = fvcc::VolumeField<ValueType>(exec, "psi", mesh, bcs);
    fill(psi.internalVector(), one<ValueType>());
    psi.correctBoundaryConditions();

    auto ls = la::createEmptyLinearSystem<ValueType>(mesh);
    dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, psi);
    lapOp.read(TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")})
    );
    lapOp.implicitOperation(ls);

    // Give each off-diagonal coefficient a distinct value so a missed or repeated one shows in
    // the row sums.
    {
        auto values = ls.matrix().values().view();
        const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view());
        const auto rowOffs = ls.matrix().rowOffs().view();
        parallelFor(
            exec,
            {0, nCells},
            NEON_LAMBDA(const localIdx row) {
                for (localIdx idx = rowOffs[row]; idx < rowOffs[row + 1]; ++idx)
                {
                    if (idx != ma.diagIdx(row)) values[idx] = scalar(idx + 1) * one<ValueType>();
                }
            },
            "distinctOffDiagonals"
        );
    }

    auto lsH = ls.copyToHost();
    const auto lsHV = lsH.view();
    const auto diagH = ls.matrix().diag().copyToHost();
    const auto bndRowsH = ls.boundaryMatrix().sparsity()->rowIdxs().copyToHost();
    const auto bndValuesH = ls.boundaryMatrix().values().copyToHost();
    REQUIRE(bndValuesH.size() == mesh.nBoundaryFaces());

    SECTION("visits the assembled coefficients of each row on " + execName)
    {
        const auto r = visitRows<ValueType>(ls);
        const auto diag = r.diag.copyToHost();
        const auto offSum = r.offSum.copyToHost();
        const auto offCount = r.offCount.copyToHost();
        const auto remoteCount = r.remoteCount.copyToHost();
        const auto boundarySum = r.boundarySum.copyToHost();
        const auto boundaryCount = r.boundaryCount.copyToHost();
        const auto coupledCount = r.coupledCount.copyToHost();

        localIdx nCornerRows = 0;
        for (localIdx row = 0; row < nCells; ++row)
        {
            INFO("row " << row);
            requireClose(diag.view()[row], diagH.view()[row]);

            auto expectedOffSum = zero<ValueType>();
            localIdx expectedOffCount = 0;
            for (localIdx idx = lsHV.matrix.sparsity.rowOffs[row];
                 idx < lsHV.matrix.sparsity.rowOffs[row + 1];
                 ++idx)
            {
                if (lsHV.matrix.sparsity.colIdxs[idx] == row) continue;
                expectedOffSum = expectedOffSum + lsHV.matrix.values[idx];
                ++expectedOffCount;
            }
            requireClose(offSum.view()[row], expectedOffSum);
            REQUIRE(offCount.view()[row] == expectedOffCount);

            // iC is the boundaryMatrix value un-negated: the face's contribution to the diagonal
            auto expectedBoundarySum = zero<ValueType>();
            localIdx expectedBoundaryCount = 0;
            for (localIdx face = 0; face < toLocalIdx(bndRowsH.size()); ++face)
            {
                if (bndRowsH.view()[face] != row) continue;
                expectedBoundarySum = expectedBoundarySum - bndValuesH.view()[face];
                ++expectedBoundaryCount;
            }
            requireClose(boundarySum.view()[row], expectedBoundarySum);
            REQUIRE(boundaryCount.view()[row] == expectedBoundaryCount);
            REQUIRE(coupledCount.view()[row] == 0);
            REQUIRE(remoteCount.view()[row] == 0);
            if (expectedBoundaryCount == 2) ++nCornerRows;
        }
        REQUIRE(nCornerRows == 4);
    }

    SECTION("diagonal minus the boundary iC is the diagonal without boundary on " + execName)
    {
        const auto r = visitRows<ValueType>(ls);
        const auto diag = r.diag.copyToHost();
        const auto boundarySum = r.boundarySum.copyToHost();
        const auto interiorDiag = la::removeBoundaryContributions(ls).matrix().diag().copyToHost();
        for (localIdx row = 0; row < nCells; ++row)
        {
            INFO("row " << row);
            requireClose(diag.view()[row] - boundarySum.view()[row], interiorDiag.view()[row]);
        }
    }

    SECTION("writing through diagonal changes the matrix on " + execName)
    {
        {
            const auto ra = la::rowAccess(ls);
            parallelFor(
                exec,
                {0, nCells},
                NEON_LAMBDA(const localIdx row) {
                    ra.diagonal(row) = scalar(100 * (row + 1)) * one<ValueType>();
                },
                "writeDiagonal"
            );
        }
        auto after = ls.copyToHost();
        const auto afterV = after.view();
        for (localIdx row = 0; row < nCells; ++row)
        {
            INFO("row " << row);
            for (localIdx idx = afterV.matrix.sparsity.rowOffs[row];
                 idx < afterV.matrix.sparsity.rowOffs[row + 1];
                 ++idx)
            {
                const auto expected = afterV.matrix.sparsity.colIdxs[idx] == row
                                        ? scalar(100 * (row + 1)) * one<ValueType>()
                                        : lsHV.matrix.values[idx];
                requireClose(afterV.matrix.values[idx], expected);
            }
        }
    }
}

// The fused div+Laplacian (dsl::optimize) records its boundary contribution like the un-fused
// operators, so RowAccess hands out the same iC for both. fixedValue patches carry the Laplacian
// part of iC and fixedGradient outflow patches the upwind div part.
TEST_CASE("RowAccess iC of a fused div+Laplacian system matches the unfused one")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto mesh = create2DUniformMesh(exec, 3, 2);
    const localIdx nCells = mesh.nCells();

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 2.0);
    fill(gamma.boundaryData().value(), 2.0);
    fvcc::SurfaceField<scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    fill(faceFlux.internalVector(), 1.0);
    fill(faceFlux.boundaryData().value(), 1.0);

    std::vector<fvcc::VolumeBoundary<scalar>> bcs;
    for (localIdx patchi = 0; patchi < toLocalIdx(mesh.nBoundaries()); ++patchi)
    {
        bcs.push_back(fvcc::VolumeBoundary<scalar>(
            mesh,
            patchi % 2 == 0
                ? Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", scalar(1.0)}})
                : Dictionary(
                    {{"type", std::string("fixedGradient")}, {"fixedGradient", scalar(1.0)}}
                ),
            patchi
        ));
    }
    auto psi = fvcc::VolumeField<scalar>(exec, "psi", mesh, bcs);
    fill(psi.internalVector(), 1.0);
    psi.correctBoundaryConditions();

    Dictionary fvSchemes;
    fvSchemes.insert(
        "divSchemes",
        Dictionary {{"div(faceFlux,psi)", TokenList({std::string("Gauss"), std::string("upwind")})}}
    );
    fvSchemes.insert(
        "laplacianSchemes",
        Dictionary {
            {"laplacian(gamma,psi)",
             TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")})}
        }
    );

    auto unfused = dsl::imp::div(faceFlux, psi) + dsl::imp::laplacian(gamma, psi);
    unfused.read(fvSchemes);
    auto fused = dsl::optimize(dsl::imp::div(faceFlux, psi) + dsl::imp::laplacian(gamma, psi));
    fused.read(fvSchemes);
    REQUIRE(fused.size() < unfused.size()); // the optimizer fused the two operators

    auto lsU = unfused.template assemble<scalar>(mesh, 1.0, 1.0);
    auto lsF = fused.template assemble<scalar>(mesh, 1.0, 1.0);
    const auto rU = visitRows<scalar>(lsU);
    const auto rF = visitRows<scalar>(lsF);
    const auto boundaryU = rU.boundarySum.copyToHost();
    const auto boundaryF = rF.boundarySum.copyToHost();
    const auto diagF = rF.diag.copyToHost();
    const auto interiorDiagF = la::removeBoundaryContributions(lsF).matrix().diag().copyToHost();
    for (localIdx row = 0; row < nCells; ++row)
    {
        INFO("row " << row);
        requireClose(boundaryF.view()[row], boundaryU.view()[row]);
        requireClose(diagF.view()[row] - boundaryF.view()[row], interiorDiagF.view()[row]);
    }
}

}
