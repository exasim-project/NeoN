// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/operators/reconstruct.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <utility>

#include "NeoN/core/atomicOps.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/accumulateFaces.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief Sf (x) Sf / |Sf|, the contribution of a face to the tensor of reconstruct */
NEON_INLINE_FUNCTION
Tensor faceTensor(const Vec3& sf, const scalar magSf)
{
    const scalar im = 1.0 / magSf;
    Tensor t;
    for (sizeType i = 0; i < 3; ++i)
    {
        for (sizeType j = 0; j < 3; ++j)
        {
            t(i, j) = sf[i] * sf[j] * im;
        }
    }
    return t;
}

VolumeField<Vec3> reconstruct(const SurfaceField<scalar>& ssf, const LoopStrategy loopStrategy)
{
    const auto& mesh = ssf.mesh();
    const auto exec = ssf.exec();
    const auto nCells = mesh.nCells();
    const auto nBnd = mesh.nBoundaryFaces();
    const auto nProc = mesh.nProcBoundaryFaces();

    const auto sf = mesh.faceNormals().view();  // Vec3 area vectors
    const auto magSf = mesh.faceAreas().view(); // |Sf|
    const auto ssfI = ssf.internalVector().view();
    const auto bOwn = mesh.boundaryMesh().faceOwners().view();
    const auto bSf = mesh.boundaryMesh().faceNormals().view();
    const auto bMag = mesh.boundaryMesh().faceAreas().view();
    const auto ssfB = ssf.boundaryData().value().view();

    // Per-cell symmetric 3x3 accumulator and rhs Vec3.
    NeoN::Vector<Tensor> gVec(exec, nCells, zero<Tensor>());
    NeoN::Vector<NeoN::Vec3> b(exec, nCells, NeoN::Vec3 {0.0, 0.0, 0.0});
    auto gv = gVec.view();
    auto bv = b.view();
    const auto atomic = atomicOps(exec);

    // surfaceSum: every internal face adds the same value to its owner and its neighbour
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        gv,
        NEON_LAMBDA(const localIdx f, const localIdx, const bool) {
            return faceTensor(sf[f], magSf[f]);
        },
        "reconstruct::tensorInternal"
    );
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        bv,
        NEON_LAMBDA(const localIdx f, const localIdx, const bool) {
            return NeoN::Vec3(sf[f] * (1.0 / magSf[f]) * ssfI[f]);
        },
        "reconstruct::rhsInternal"
    );

    auto scatter =
        NEON_LAMBDA(const NeoN::localIdx c, const NeoN::Vec3& sf, NeoN::scalar mg, NeoN::scalar val)
    {
        atomic(gv[c]) += faceTensor(sf, mg);
        atomic(bv[c]) += sf * (1.0 / mg) * val;
    };

    // Physical boundary faces: bSf points out of the owner cell and the stored face value is
    // already the outward flux, so no sign correction is needed.
    NeoN::parallelFor(
        exec,
        {0, nBnd},
        NEON_LAMBDA(const NeoN::localIdx bf) { scatter(bOwn[bf], bSf[bf], bMag[bf], ssfB[bf]); },
        "reconstruct::scatterBoundary"
    );
    if (nProc > 0)
    {
        // Processor (coupled) faces occupy the trailing boundary slots. Skipping them would
        // make the reconstruction decomposition-dependent for cells on a partition interface.
        // bSf points out of the LOCAL cell, but the stored flux keeps the global owner->neighbour
        // sense, so flip it where the local cell is the neighbour of the cross-rank face.
        // boundaryMesh().weights() carries that sign (same convention as BoundedDiv).
        const auto isOwnerV = mesh.boundaryMesh().weights().view();
        NeoN::parallelFor(
            exec,
            {0, nProc},
            NEON_LAMBDA(const NeoN::localIdx procFacei) {
                const auto bf = nBnd + procFacei;
                const auto val = (isOwnerV[bf] > 0.0) ? ssfB[bf] : -ssfB[bf];
                scatter(bOwn[bf], bSf[bf], bMag[bf], val);
            },
            "reconstruct::scatterProcBoundary"
        );
    }

    // 'extrapolated' on physical patches + 'processor' on coupled patches: the trailing
    // correctBoundaryConditions() then fills physical boundary values from the owner cell and
    // exchanges the neighbour value across rank boundaries. A plain 'calculated' BC is a no-op
    // and would leave the whole boundary field at zero.
    VolumeField<Vec3> res(
        exec,
        "reconstruct(" + ssf.name + ")",
        mesh,
        createExtrapolatedBCs<VolumeBoundary<NeoN::Vec3>>(mesh)
    );
    auto r = res.internalVector().view();
    NeoN::parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const NeoN::localIdx c) {
            // invert symmetric [[a,d,e],[d,ff,g],[e,g,h]] & b
            const Tensor gc = gv[c];
            const NeoN::scalar a0 = gc(0, 0), f0 = gc(1, 1), h0 = gc(2, 2);
            const NeoN::scalar d = gc(0, 1), e = gc(0, 2), g = gc(1, 2);
            const NeoN::scalar tr = a0 + f0 + h0;
            const NeoN::Vec3 rhs = bv[c];

            // Regularise empty (zero-area) directions so the in-plane block still inverts on 2D
            // meshes. A planar mesh contributes no face area along its empty direction, leaving a
            // zero diagonal there (e.g. gzz==0 on a z-normal mesh) and hence a singular tensor.
            // Setting that decoupled diagonal to the trace makes det!=0 while leaving the in-plane
            // 2x2 result (and the ~0 empty-direction result) unchanged. Only coordinate-aligned
            // null components are stripped this way; an oblique one falls through to the ridge
            // below.
            const NeoN::scalar reg = 1e-9 * tr;
            NeoN::scalar a = (a0 < reg) ? tr : a0;
            NeoN::scalar ff = (f0 < reg) ? tr : f0;
            NeoN::scalar h = (h0 < reg) ? tr : h0;

            NeoN::scalar det = a * (ff * h - g * g) + d * (e * g - d * h) + e * (d * g - e * ff);

            // The axis-aligned strip above cannot see a null direction that is oblique to the
            // coordinate axes (a rank-deficient mesh in a rotated plane keeps all three diagonals
            // above reg while the tensor stays singular). Fall back to an isotropic ridge in that
            // case: it is rotation invariant and perturbs the well-resolved directions by only
            // O(1e-8) relative, while the (numerically ~zero) null component stays negligible.
            // Without it det==0 and the whole cell would be forced to zero.
            if (!(NeoN::fabs(det) > 1e-12 * tr * tr * tr))
            {
                const NeoN::scalar ridge = 1e-8 * tr;
                a = a0 + ridge;
                ff = f0 + ridge;
                h = h0 + ridge;
                det = a * (ff * h - g * g) + d * (e * g - d * h) + e * (d * g - e * ff);
            }

            const NeoN::scalar c00 = ff * h - g * g;
            const NeoN::scalar c01 = e * g - d * h;
            const NeoN::scalar c02 = d * g - e * ff;
            const NeoN::scalar id = (NeoN::fabs(det) > 1e-300) ? 1.0 / det : 0.0;
            const NeoN::scalar c11 = a * h - e * e;
            const NeoN::scalar c12 = e * d - a * g;
            const NeoN::scalar c22 = a * ff - d * d;
            r[c][0] = id * (c00 * rhs[0] + c01 * rhs[1] + c02 * rhs[2]);
            r[c][1] = id * (c01 * rhs[0] + c11 * rhs[1] + c12 * rhs[2]);
            r[c][2] = id * (c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]);
        },
        "reconstruct::solve"
    );
    res.correctBoundaryConditions();
    return res;
}

} // namespace NeoN::finiteVolume::cellCentred
