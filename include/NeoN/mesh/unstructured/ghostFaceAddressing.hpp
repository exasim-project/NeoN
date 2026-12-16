// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{

/**
 * @class GhostFaceAddressing
 * @brief Device-side addressing that treats processor faces as internal faces with a ghost
 * neighbour cell, see https://github.com/exasim-project/NeoN/issues/770.
 *
 * Faces [0, nInternalFaces) are the internal faces, faces [nInternalFaces, nFaces()) the
 * processor faces: face nInternalFaces + i is processor face i, i.e. boundary face
 * nBoundaryFaces + i. Its owner is the local cell and its neighbour the ghost cell nCells + i,
 * whose value a volume field stores behind its owned cells, see requireGhostCells().
 * flux() returns processor-face fluxes oriented from the owner to the ghost cell, so a single
 * kernel over [0, nFaces()) handles both conventions of boundaryMesh.hpp like an internal face.
 *
 * Writes to the neighbour have to be skipped for ghost cells (neighbour >= nCells). The branches
 * are coherent, the processor faces form one contiguous block at the end of the range.
 *
 * The fields still store the processor faces in their boundary data, and a copy of the ghost
 * cells in its processor-face slots.
 */
struct GhostFaceAddressing
{
    localIdx nCells;
    localIdx nInternalFaces;
    localIdx nBoundaryFaces;
    localIdx nProcFaces;
    View<const label> owners;
    View<const label> neighbours;
    View<const label> bOwners;
    /** boundary weights, > 0 if the stored processor-face flux points out of the local cell */
    View<const scalar> bWeights;

    /** @brief internal plus processor faces */
    NEON_INLINE_FUNCTION localIdx nFaces() const { return nInternalFaces + nProcFaces; }

    NEON_INLINE_FUNCTION bool isProc(const localIdx facei) const { return facei >= nInternalFaces; }

    /** @brief boundary face index of the processor face facei */
    NEON_INLINE_FUNCTION localIdx bFace(const localIdx facei) const
    {
        return nBoundaryFaces + facei - nInternalFaces;
    }

    NEON_INLINE_FUNCTION localIdx owner(const localIdx facei) const
    {
        return static_cast<localIdx>(isProc(facei) ? bOwners[bFace(facei)] : owners[facei]);
    }

    /** @brief neighbour cell, a ghost cell >= nCells for processor faces */
    NEON_INLINE_FUNCTION localIdx neighbour(const localIdx facei) const
    {
        return isProc(facei) ? nCells + facei - nInternalFaces
                             : static_cast<localIdx>(neighbours[facei]);
    }

    NEON_INLINE_FUNCTION bool isGhost(const localIdx celli) const { return celli >= nCells; }

    /** @brief face value from the internal and boundary values of a surface field */
    template<typename ValueType>
    NEON_INLINE_FUNCTION ValueType&
    face(View<ValueType> internal, View<ValueType> boundary, const localIdx facei) const
    {
        return isProc(facei) ? boundary[bFace(facei)] : internal[facei];
    }

    /** @brief face flux oriented from owner to neighbour, also on processor faces */
    NEON_INLINE_FUNCTION scalar
    flux(View<const scalar> internal, View<const scalar> boundary, const localIdx facei) const
    {
        if (!isProc(facei)) return internal[facei];
        const auto bfi = bFace(facei);
        return bWeights[bfi] > 0 ? boundary[bfi] : -boundary[bfi];
    }

    /** @brief interpolation weight of the owner value, matching the orientation of flux() */
    NEON_INLINE_FUNCTION scalar ownerWeight(
        View<const scalar> internal, View<const scalar> boundary, const localIdx facei
    ) const
    {
        if (!isProc(facei)) return internal[facei];
        const auto bfi = bFace(facei);
        return bWeights[bfi] > 0 ? boundary[bfi] : scalar(1) - boundary[bfi];
    }
};

/**
 * @brief Check that the internal vector of a volume field holds valid ghost cells, so kernels can
 * index it with owner() and neighbour().
 * @note completes the field's halo exchange in flight first
 */
template<typename FieldType>
void requireGhostCells(const FieldType& field, const GhostFaceAddressing& faces)
{
    NF_ASSERT(
        faces.nProcFaces == 0 || field.boundaryData().ghostsExchanged(),
        "the field has no ghost cells: correct its boundary conditions before reading them"
    );
    NF_ASSERT(
        field.internalVector().size() == static_cast<sizeType>(faces.nCells + faces.nProcFaces),
        "the field does not hold the owned and ghost cells of the mesh"
    );
    field.boundaryData().waitAll();
}

inline GhostFaceAddressing ghostFaceAddressing(const UnstructuredMesh& mesh)
{
    return {
        static_cast<localIdx>(mesh.nCells()),
        static_cast<localIdx>(mesh.nInternalFaces()),
        static_cast<localIdx>(mesh.nBoundaryFaces()),
        static_cast<localIdx>(mesh.nProcBoundaryFaces()),
        mesh.faceOwners().view(),
        mesh.faceNeighbors().view(),
        mesh.boundaryMesh().faceOwners().view(),
        mesh.boundaryMesh().weights().view()
    };
}

} // namespace NeoN
