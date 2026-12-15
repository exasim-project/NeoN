// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/operators/ddtFluxCorr.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"

// Kernels of ddtFluxCorr.
// They live in a source file rather than the header because NEON_LAMBDA must not be used in
// headers, see the note at its definition in parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred::detail
{

KOKKOS_INLINE_FUNCTION
scalar ddtFluxCorrLimiter(const scalar fluxMag, const scalar corrMag)
{
    constexpr scalar small = 1.0e-30;
    const auto ratio = corrMag / (fluxMag + small);
    return scalar(1) - Kokkos::min(ratio, scalar(1));
}

void ddtFluxCorrBDF1Kernel(
    const Executor& exec,
    const UnstructuredMesh& mesh,
    const SurfScalarField& flux0,
    const SurfaceField<Vec3>& uf0,
    SurfScalarField& fluxCorr,
    scalar dt
)
{
    const scalar a1 = scalar(1) / dt;
    const auto faces = ghostFaceAddressing(mesh);

    // mesh.faceNormals() is OF-full but its leading nInternalFaces entries coincide with the
    // compressed internal-face Sf. Boundary and processor faces use the compressed
    // boundary-mesh Sf instead: the OF-full one reads the wrong face when empty/wedge patches
    // are present. The processor value has to be set here, the processor-patch BC is
    // 'calculated' and keeps it through fluxCorr.correctBoundaryConditions(); without it
    // phiHbyA (and the Courant number) is wrong on distributed runs.
    auto [outV, flux0V, uf0V, SfV] = views(
        fluxCorr.internalVector(), flux0.internalVector(), uf0.internalVector(), mesh.faceNormals()
    );
    auto [outBV, flux0BV, uf0BV] = views(
        fluxCorr.boundaryData().value(), flux0.boundaryData().value(), uf0.boundaryData().value()
    );
    const auto bFaceNormals = mesh.boundaryMesh().faceNormals().view();
    const auto correction = NEON_LAMBDA(const scalar flux0, const Vec3& Sf, const Vec3& uf0)
    {
        const auto corr = flux0 - (Sf & uf0);
        return ddtFluxCorrLimiter(mag(flux0), mag(corr)) * a1 * corr;
    };

    // internal and processor faces
    parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx i) {
            faces.face(outV, outBV, i) = correction(
                faces.face(flux0V, flux0BV, i),
                faces.face(SfV, bFaceNormals, i),
                faces.face(uf0V, uf0BV, i)
            );
        },
        "ddtFluxCorr::BDF1::internal"
    );

    parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            outBV[bfi] = correction(flux0BV[bfi], bFaceNormals[bfi], uf0BV[bfi]);
        },
        "ddtFluxCorr::BDF1::boundary"
    );
}

void ddtFluxCorrBDF2Kernel(
    const Executor& exec,
    const UnstructuredMesh& mesh,
    const SurfScalarField& flux0,
    const SurfScalarField& flux00,
    const SurfaceField<Vec3>& uf0,
    const SurfaceField<Vec3>& uf00,
    SurfScalarField& fluxCorr,
    scalar dt
)
{
    const scalar a1 = 2.0 / dt;
    const scalar a2 = -0.5 / dt;
    const auto faces = ghostFaceAddressing(mesh);

    // Sf and the processor faces as in the BDF1 kernel
    auto [outV, flux0V, flux00V, uf0V, uf00V, SfV] = views(
        fluxCorr.internalVector(),
        flux0.internalVector(),
        flux00.internalVector(),
        uf0.internalVector(),
        uf00.internalVector(),
        mesh.faceNormals()
    );
    auto [outBV, flux0BV, flux00BV, uf0BV, uf00BV] = views(
        fluxCorr.boundaryData().value(),
        flux0.boundaryData().value(),
        flux00.boundaryData().value(),
        uf0.boundaryData().value(),
        uf00.boundaryData().value()
    );
    const auto bFaceNormals = mesh.boundaryMesh().faceNormals().view();
    const auto correction = NEON_LAMBDA(
        const scalar flux0, const scalar flux00, const Vec3& Sf, const Vec3& uf0, const Vec3& uf00
    )
    {
        const auto corr1 = flux0 - (Sf & uf0);
        const auto corr2 = flux00 - (Sf & uf00);
        return ddtFluxCorrLimiter(mag(flux0), mag(corr1)) * a1 * corr1
             + ddtFluxCorrLimiter(mag(flux00), mag(corr2)) * a2 * corr2;
    };

    // internal and processor faces
    parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx i) {
            faces.face(outV, outBV, i) = correction(
                faces.face(flux0V, flux0BV, i),
                faces.face(flux00V, flux00BV, i),
                faces.face(SfV, bFaceNormals, i),
                faces.face(uf0V, uf0BV, i),
                faces.face(uf00V, uf00BV, i)
            );
        },
        "ddtFluxCorr::BDF2::internal"
    );

    parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            outBV[bfi] =
                correction(flux0BV[bfi], flux00BV[bfi], bFaceNormals[bfi], uf0BV[bfi], uf00BV[bfi]);
        },
        "ddtFluxCorr::BDF2::boundary"
    );
}

} // namespace NeoN::finiteVolume::cellCentred::detail
