// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/mpi/operators.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::mpi
{

/**
 * @brief Reduce value over the ranks that share the decomposed mesh, in place.
 *
 * value is a number, a Vec3 or a std::array of numbers, whose entries go in one message. Does
 * nothing on a mesh that is not distributed or without MPI. All ranks of a distributed mesh have to
 * call it, also one without cells.
 */
template<typename ValueType>
void reduce(
    [[maybe_unused]] const UnstructuredMesh& mesh,
    [[maybe_unused]] ValueType& value,
    [[maybe_unused]] const ReduceOp op
)
{
#ifdef NF_WITH_MPI_SUPPORT
    if (mesh.isDistributed()) allReduce(value, op, Environment {}.comm());
#endif
}

} // namespace NeoN::mpi
