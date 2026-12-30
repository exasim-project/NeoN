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

    /** @brief computes the mesh stencil with boundary faces
     *
     * Ie for each cell its internal faceIdxs in order, then its boundary faces (processor faces
     * included) in order, stored as nInternalFaces + index into the boundaryMesh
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
