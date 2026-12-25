// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/core/segmentedVector.hpp"

namespace NeoN::finiteVolume::cellCentred
{


class CellToFaceStencil
{
public:

    CellToFaceStencil(const UnstructuredMesh& mesh);

    /** @brief computes the internal mesh stencil
     *
     * Ie for each cell the faceIdxs of the internal faceIdxs are stored in order
     */
    SegmentedVector<localIdx, localIdx> computeInternalStencil() const;

    /** @brief computes the mesh stencil with processor and boundary faces
     *
     * Ie for each owned cell its internal, then its processor, then its physical boundary faces,
     * each in order. Processor faces are numbered as in GhostFaceAddressing, boundary faces as
     * nInternalFaces + nProcFaces + index into the boundaryMesh. Ghost cells have no entry.
     */
    SegmentedVector<localIdx, localIdx> computeStencil() const;

private:

    const UnstructuredMesh& mesh_;
};

/** @brief returns CellToFaceStencil::computeStencil() of the mesh, built once and cached in
 * mesh.stencilDB()
 */
std::shared_ptr<const SegmentedVector<localIdx, localIdx>>
readOrCreateCellFaces(const UnstructuredMesh& mesh);

} // namespace NeoN::finiteVolume::cellCentred
