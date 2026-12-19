// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <array>

#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/mpi/operators.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::mpi
{

/**
 * @brief Reduce value over the ranks that share the decomposed mesh, in place.
 *
 * Does nothing on a mesh that is not distributed or without MPI. All ranks of a distributed mesh
 * have to call it, also one without cells.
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

/** @brief Reduce every entry of values in one message, see reduce() */
template<typename ValueType, std::size_t size>
void reduce(
    [[maybe_unused]] const UnstructuredMesh& mesh,
    [[maybe_unused]] std::array<ValueType, size>& values,
    [[maybe_unused]] const ReduceOp op
)
{
#ifdef NF_WITH_MPI_SUPPORT
    if (!mesh.isDistributed()) return;
    MPI_Allreduce(
        MPI_IN_PLACE,
        values.data(),
        static_cast<mpi_label_t>(size),
        getType<ValueType>(),
        getOp(op),
        Environment {}.comm()
    );
#endif
}

} // namespace NeoN::mpi
