// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{

/**
 * @brief Fill the ghost cells with the values of the neighbour ranks' cells.
 * @param cells the nCells() owned cells, then the nGhostCells() ghost cells
 * @note a volume field has its own exchangeGhostCells(), which keeps the message buffers
 */
template<typename ValueType>
void exchangeGhostCells(const UnstructuredMesh& mesh, Vector<ValueType>& cells);

/**
 * @brief The values the neighbour ranks hold on the processor faces.
 * @param procFaces the nProcFaces() values of this rank
 */
template<typename ValueType>
Vector<ValueType>
neighbourFaceValues(const UnstructuredMesh& mesh, View<const ValueType> procFaces);

} // namespace NeoN
