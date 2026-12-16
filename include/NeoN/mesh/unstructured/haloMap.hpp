// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/fields/haloExchange.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{

/**
 * @brief The halo of the processor faces: ghost i takes the value the neighbour rank sends for
 * processor face i, one block per processor patch.
 * @param sendCells whether a processor face sends the value of its owner cell or its own value,
 * i.e. the source of the exchange is indexed by cells or by processor faces
 */
HaloMap procFaceHaloMap(const UnstructuredMesh& mesh, bool sendCells);

/** @brief procFaceHaloMap(mesh, true), built once per mesh */
const HaloMap& cellHaloMap(const UnstructuredMesh& mesh);

/** @brief procFaceHaloMap(mesh, false), built once per mesh */
const HaloMap& faceHaloMap(const UnstructuredMesh& mesh);

} // namespace NeoN
