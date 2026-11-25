// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once


#include <optional>
#include <memory>
#include <string>
#include <unordered_map>

#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"

namespace NeoN
{
class UnstructuredMesh;
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

class GeometrySchemeFactory
{

public:

    GeometrySchemeFactory();

    virtual ~GeometrySchemeFactory() = default;

    virtual void updateWeights(const Executor& exec, SurfaceField<scalar>& weights) = 0;

    virtual void
    updateNonOrthDeltaCoeffs(const Executor& exec, SurfaceField<scalar>& nonOrthDeltaCoeffs) = 0;

    // nonOrthDeltaCoeffs is the precomputed 1/(n.d) field (must be updated first); the
    // correction vectors read it rather than re-deriving the formula, keeping a single
    // source of truth for the coefficient.
    virtual void updateNonOrthCorrectionVec3s(
        const Executor& exec,
        const SurfaceField<scalar>& nonOrthDeltaCoeffs,
        SurfaceField<Vec3>& nonOrthCorrectionVec3s
    ) = 0;
};

/* @class GeometryScheme
 * @brief Implements access to compute weights and nonOrthDeltaCoeffs
 *
 * Where:
 *  - weight: the distance of the cell centre to face normalized by the distance to the neighbour
 * cell
 *  - nonOrthDeltaCoeff: 1 / (faceNormal . cellToCellDist), the over-relaxed (non-orthogonal)
 * inverse distance, floored at 1 / (0.05 * |cellToCellDist|)
 */
class GeometryScheme
{
public:

    GeometryScheme(
        const Executor& exec,
        std::unique_ptr<GeometrySchemeFactory> kernel,
        const SurfaceField<scalar>& weights,
        const SurfaceField<scalar>& nonOrthDeltaCoeffs,
        const SurfaceField<Vec3>& nonOrthCorrectionVec3s
    );

    GeometryScheme(
        const Executor& exec,
        const UnstructuredMesh& mesh,
        std::unique_ptr<GeometrySchemeFactory> kernel
    );

    GeometryScheme(const UnstructuredMesh& mesh // will lookup the kernel
    );

    virtual ~GeometryScheme() = default;

    const SurfaceField<scalar>& weights() const;

    const SurfaceField<scalar>& nonOrthDeltaCoeffs() const;

    const SurfaceField<Vec3>& nonOrthCorrectionVec3s() const;

    // Vector from the owner cell centre to the face centre (Cf - C_own), one per internal face.
    // Eagerly computed and cached by update(); schemes that
    // need a cell-to-face offset (e.g. linearUpwind's gradient correction) read it from here.
    const SurfaceField<Vec3>& faceDeltaOwner() const;

    // Vector from the neighbour cell centre to the face centre (Cf - C_nei), one per internal face.
    const SurfaceField<Vec3>& faceDeltaNeighbour() const;

    // Safety-net trigger for the faceDelta* fields: builds them from the mesh centres if update()
    // has not already (it normally has, since update() computes them eagerly). Idempotent; const so
    // it is reachable through the shared (read-only) GeometryScheme handle. No-op cost once the
    // deltas exist is a single bool check.
    void ensureFaceDeltas() const;

    // Leaves the mesh's points and centres as they are: the mesh's callers read them after the
    // scheme is built (output, coupling, a moving mesh). TODO: to save device memory, compute the
    // geometry-scheme data before the mesh and pass it in, instead of keeping both.
    void update();

    std::string name() const;

    // add selection mechanism via dictionary later
    static const std::shared_ptr<GeometryScheme> readOrCreate(const UnstructuredMesh& mesh);

private:

    const Executor exec_;
    const UnstructuredMesh& mesh_;
    std::unique_ptr<GeometrySchemeFactory> kernel_;

    SurfaceField<scalar> weights_;
    SurfaceField<scalar> nonOrthDeltaCoeffs_;
    SurfaceField<Vec3> nonOrthCorrectionVec3s_;

    // Populated (from the mesh centres) eagerly by update(); ensureFaceDeltas() is a fallback that
    // fills them if update() somehow hasn't. std::optional so they are built on demand, and
    // mutable so the const accessors / ensureFaceDeltas() can populate them through the shared
    // handle. Each holds nInternalFaces * sizeof(Vec3) of device memory.
    mutable std::optional<SurfaceField<Vec3>> faceDeltaOwner_;
    mutable std::optional<SurfaceField<Vec3>> faceDeltaNeighbour_;
    mutable bool faceDeltasComputed_ = false;
};

} // namespace NeoN
