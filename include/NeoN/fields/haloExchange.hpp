// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#ifdef NF_WITH_MPI_SUPPORT
#include <mpi.h>
#endif
#include <vector>

#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::detail
{

/**
 * @class HaloExchange
 * @brief The messages and buffers of an exchange over the processor faces, one value per face.
 *
 * Every start() is followed by finish() in the same function; work that does not touch the
 * exchanged values can run in between. On a GPU executor without GPU-aware MPI the messages go
 * through host buffers of the size of the halo. An owner keeps the buffers between exchanges.
 */
template<typename ValueType>
class HaloExchange
{
public:

    explicit HaloExchange(const Executor& exec) : exec_(exec), send_(exec, 0) {}

    HaloExchange(const HaloExchange&) = delete;
    HaloExchange& operator=(const HaloExchange&) = delete;

    // messages are in flight here only if an exception skipped finish()
    ~HaloExchange() { finish(); }

    /**
     * @brief send the owner-cell value of each processor face, receive into the ghost cells
     * @param cells the nCells() owned cells, then the nGhostCells() ghost cells
     */
    void start(const UnstructuredMesh& mesh, View<ValueType> cells);

    /** @brief send procFaces, receive into neighbourFaces, both with nProcFaces() entries */
    void start(
        const UnstructuredMesh& mesh,
        View<const ValueType> procFaces,
        View<ValueType> neighbourFaces
    );

    /** @brief wait for the messages, the halo then holds the received values */
    void finish();

private:

#ifdef NF_WITH_MPI_SUPPORT
    std::vector<MPI_Request> requests_;
#endif
    Executor exec_;
    Vector<ValueType> send_;
    View<ValueType> recv_; ///< the halo the messages in flight write
    std::vector<ValueType> hostSend_;
    std::vector<ValueType> hostRecv_;
    bool staged_ = false;
};

} // namespace NeoN::detail
