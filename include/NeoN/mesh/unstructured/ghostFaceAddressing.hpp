// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{

/**
 * @class GhostFaceAddressing
 * @brief Device-side addressing of the internal and processor faces, see
 * https://github.com/exasim-project/NeoN/issues/770.
 *
 * Faces [0, nInternalFaces) are the internal faces, faces [nInternalFaces, nFaces()) the
 * processor faces, see ProcessorPatches: the owner is the local cell and the neighbour the ghost
 * cell nCells + i of processor face nInternalFaces + i, whose value a volume field stores behind
 * its owned cells, see requireGhostCells(). Surface fields store both in their internal vector,
 * so a single kernel over [0, nFaces()) handles a processor face like an internal face.
 *
 * Writes to the neighbour have to be skipped for ghost cells (neighbour >= nCells). The branches
 * are coherent, the processor faces form one contiguous block at the end of the range.
 */
struct GhostFaceAddressing
{
    localIdx nCells;
    localIdx nInternalFaces;
    localIdx nBoundaryFaces;
    localIdx nProcFaces;
    View<const label> owners;
    View<const label> neighbours;

    /** @brief internal plus processor faces */
    NEON_INLINE_FUNCTION localIdx nFaces() const { return nInternalFaces + nProcFaces; }

    NEON_INLINE_FUNCTION localIdx owner(const localIdx facei) const
    {
        return static_cast<localIdx>(owners[facei]);
    }

    /** @brief neighbour cell, a ghost cell >= nCells for processor faces */
    NEON_INLINE_FUNCTION localIdx neighbour(const localIdx facei) const
    {
        return static_cast<localIdx>(neighbours[facei]);
    }

    NEON_INLINE_FUNCTION bool isGhost(const localIdx celli) const { return celli >= nCells; }
};

/**
 * @brief Check that the internal vector of a volume field holds valid ghost cells, so kernels can
 * index it with owner() and neighbour().
 * @note completes the field's halo exchange in flight first
 */
template<typename FieldType>
void requireGhostCells(const FieldType& field, const GhostFaceAddressing& faces)
{
    // a throw, not an exit: a Python caller sees the missing exchange as an exception
    NF_ASSERT_THROW(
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
        static_cast<localIdx>(mesh.nProcFaces()),
        mesh.faceOwners().view(),
        mesh.faceNeighbors().view()
    };
}

} // namespace NeoN
