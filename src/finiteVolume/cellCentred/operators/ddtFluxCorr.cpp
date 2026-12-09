// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/operators/ddtFluxCorr.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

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
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();

    // Internal faces. mesh.faceNormals() is OF-full but its leading nInternalFaces
    // entries coincide with the compressed internal-face Sf, so indexing by i is fine.
    auto [outV, flux0V, uf0V, SfV] = views(
        fluxCorr.internalVector(), flux0.internalVector(), uf0.internalVector(), mesh.faceNormals()
    );
    parallelFor(
        exec,
        {sizeType(0), nInternalFaces},
        NEON_LAMBDA(const localIdx i) {
            const auto d = (SfV[i] & uf0V[i]);
            const auto corr = flux0V[i] - d;
            const scalar limiter = ddtFluxCorrLimiter(mag(flux0V[i]), mag(corr));
            outV[i] = limiter * a1 * corr;
        },
        "ddtFluxCorr::BDF1::internal"
    );

    // Boundary + processor faces.
    // boundaryData().value() stores [physical boundary | processor] faces; the
    // boundary-mesh Sf (mesh.boundaryMesh().faceNormals()) is the matching COMPRESSED
    // face-area-normal field spanning the same range, so it is indexed directly by bfi.
    // The previous code used the OF-full mesh.faceNormals()[nInternalFaces + bfi] and
    // only looped over nBoundaryFaces: that reads the wrong face when empty/wedge
    // patches are present, and never touched the processor tail at all -- leaving the
    // ddt flux correction unset on processor faces and corrupting phiHbyA (hence the
    // inflated Courant number) on distributed runs. The processor-patch BC is
    // 'calculated' (no-op correctBoundaryCondition), so this locally computed proc-tail
    // value survives the fluxCorr.correctBoundaryConditions() call below. See
    // project_neon_compressed_face_indexing and the matching proc-face loop in
    // pressureVelocityCoupling::flux.
    auto [outBV, flux0BV, uf0BV] = views(
        fluxCorr.boundaryData().value(), flux0.boundaryData().value(), uf0.boundaryData().value()
    );
    const auto bFaceNormals = mesh.boundaryMesh().faceNormals().view();
    parallelFor(
        exec,
        {sizeType(0), nBoundaryFaces + nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            const auto d = (bFaceNormals[bfi] & uf0BV[bfi]);
            const auto corr = flux0BV[bfi] - d;
            const scalar limiter = ddtFluxCorrLimiter(mag(flux0BV[bfi]), mag(corr));
            outBV[bfi] = limiter * a1 * corr;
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
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();

    // Internal faces
    {
        auto [outV, flux0V, flux00V, uf0V, uf00V, SfV] = views(
            fluxCorr.internalVector(),
            flux0.internalVector(),
            flux00.internalVector(),
            uf0.internalVector(),
            uf00.internalVector(),
            mesh.faceNormals()
        );
        parallelFor(
            exec,
            {sizeType(0), nInternalFaces},
            NEON_LAMBDA(const localIdx i) {
                const auto d1 = (SfV[i] & uf0V[i]);
                const auto corr1 = flux0V[i] - d1;

                const auto d2 = (SfV[i] & uf00V[i]);
                const auto corr2 = flux00V[i] - d2;

                const scalar limiter1 = ddtFluxCorrLimiter(mag(flux0V[i]), mag(corr1));
                const scalar limiter2 = ddtFluxCorrLimiter(mag(flux00V[i]), mag(corr2));

                outV[i] = limiter1 * a1 * corr1 + limiter2 * a2 * corr2;
            },
            "ddtFluxCorr::BDF2::internal"
        );
    }

    // Boundary + processor faces. Compressed boundary-mesh Sf indexed by bfi over the
    // [physical | processor] range; mirrors the BDF1 kernel (see its comment for why the
    // OF-full mesh.faceNormals() must not be used here and why the processor tail must be
    // included for correct distributed phiHbyA / Courant number).
    {
        auto outBV = fluxCorr.boundaryData().value().view();
        auto flux0BV = flux0.boundaryData().value().view();
        auto flux00BV = flux00.boundaryData().value().view();
        auto uf0BV = uf0.boundaryData().value().view();
        auto uf00BV = uf00.boundaryData().value().view();
        const auto bFaceNormals = mesh.boundaryMesh().faceNormals().view();
        parallelFor(
            exec,
            {sizeType(0), nBoundaryFaces + nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) {
                const auto d1 = (bFaceNormals[bfi] & uf0BV[bfi]);
                const auto corr1 = flux0BV[bfi] - d1;

                const auto d2 = (bFaceNormals[bfi] & uf00BV[bfi]);
                const auto corr2 = flux00BV[bfi] - d2;

                const scalar limiter1 = ddtFluxCorrLimiter(mag(flux0BV[bfi]), mag(corr1));
                const scalar limiter2 = ddtFluxCorrLimiter(mag(flux00BV[bfi]), mag(corr2));

                outBV[bfi] = limiter1 * a1 * corr1 + limiter2 * a2 * corr2;
            },
            "ddtFluxCorr::BDF2::boundary"
        );
    }
}

} // namespace NeoN::finiteVolume::cellCentred::detail
