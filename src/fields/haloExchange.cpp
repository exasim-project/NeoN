// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/fields/haloExchange.hpp"

#include <algorithm>
#include <variant>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/macros.hpp"
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/mpi/operators.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/symmTensor.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/fields/ghostCells.hpp"

namespace NeoN
{

namespace
{
/* @brief send[i] is the value of the owner cell of processor face i */
template<typename ValueType>
void packOwnerCells(
    const UnstructuredMesh& mesh, View<const ValueType> cells, Vector<ValueType>& sendVector
)
{
    const auto nInternalFaces = static_cast<localIdx>(mesh.nInternalFaces());
    const auto [send, owners] = views(sendVector, mesh.faceOwners());
    parallelFor(
        sendVector.exec(),
        {0, static_cast<localIdx>(mesh.nProcFaces())},
        NEON_LAMBDA(const localIdx i) { send[i] = cells[owners[nInternalFaces + i]]; },
        "packOwnerCells"
    );
}
}

template<typename ValueType>
void detail::HaloExchange<ValueType>::start(const UnstructuredMesh& mesh, View<ValueType> cells)
{
    NF_ASSERT(
        cells.size() == mesh.nCells() + mesh.nGhostCells(),
        "the cell values do not cover the owned and ghost cells of the mesh"
    );
    if (mesh.nProcFaces() == 0) return;
    if (send_.size() != mesh.nProcFaces()) send_ = Vector<ValueType>(exec_, mesh.nProcFaces());
    packOwnerCells<ValueType>(mesh, cells, send_);
    start(mesh, send_.view(), cells.subview(mesh.nCells(), mesh.nGhostCells()));
}

template<typename ValueType>
void detail::HaloExchange<ValueType>::start(
    [[maybe_unused]] const UnstructuredMesh& mesh,
    [[maybe_unused]] View<const ValueType> procFaces,
    [[maybe_unused]] View<ValueType> neighbourFaces
)
{
#ifdef NF_WITH_MPI_SUPPORT
    finish();
    const auto nProcFaces = mesh.nProcFaces();
    NF_ASSERT(
        procFaces.size() == nProcFaces && neighbourFaces.size() == nProcFaces,
        "the halo needs one value per processor face"
    );
    if (nProcFaces == 0) return;
    const mpi::Environment mpiEnv;
    const auto& patches = mesh.procPatches();
    // messages to the own rank match by posting order only, a patch would receive its own values
    NF_ASSERT_THROW(
        std::ranges::count(patches.neighbourRank, static_cast<localIdx>(mpiEnv.rank())) == 0,
        "a processor patch has the own rank " << mpiEnv.rank() << " as neighbour"
    );
    // MPI is not ordered with kernels: the values to send have to be computed, and no kernel may
    // still use the halo the receive overwrites.
    fence(exec_);

    recv_ = neighbourFaces;
    staged_ = std::holds_alternative<GPUExecutor>(exec_) && !mpiEnv.gpuAwareMpi();
    const ValueType* send = procFaces.data();
    ValueType* recv = neighbourFaces.data();
    if (staged_)
    {
        hostSend_.resize(nProcFaces);
        hostRecv_.resize(nProcFaces);
        std::visit(
            deepCopyVisitor(nProcFaces, send, hostSend_.data()), exec_, Executor(SerialExecutor {})
        );
        send = hostSend_.data();
        recv = hostRecv_.data();
    }

    constexpr mpi_label_t tag = 0; // patches to the same rank match in posting order
    for (sizeType patchi = 0; patchi < patches.neighbourRank.size(); ++patchi)
    {
        const auto rank = static_cast<mpi_label_t>(patches.neighbourRank[patchi]);
        const auto first = patches.offset[patchi];
        const auto bytes = static_cast<mpi_label_t>(patches.offset[patchi + 1] - first)
                         * static_cast<mpi_label_t>(sizeof(ValueType));
        auto* recvBytes = reinterpret_cast<char*>(recv + first);
        const auto* sendBytes = reinterpret_cast<const char*>(send + first);
        mpi::irecv(recvBytes, bytes, rank, tag, mpiEnv.comm(), &requests_.emplace_back());
        mpi::isend(sendBytes, bytes, rank, tag, mpiEnv.comm(), &requests_.emplace_back());
    }
#endif
}

template<typename ValueType>
void detail::HaloExchange<ValueType>::finish()
{
#ifdef NF_WITH_MPI_SUPPORT
    if (requests_.empty()) return;
    mpi::waitAll(requests_);
    requests_.clear();
    if (staged_)
    {
        // a blocking copy, so the halo is complete on the device when finish returns
        std::visit(
            deepCopyVisitor(hostRecv_.size(), hostRecv_.data(), recv_.data()),
            Executor(SerialExecutor {}),
            exec_
        );
    }
#endif
}

template<typename ValueType>
void exchangeGhostCells(const UnstructuredMesh& mesh, Vector<ValueType>& cells)
{
    detail::HaloExchange<ValueType> exchange(cells.exec());
    exchange.start(mesh, cells.view());
    exchange.finish();
}

template<typename ValueType>
Vector<ValueType> neighbourFaceValues(const UnstructuredMesh& mesh, View<const ValueType> procFaces)
{
    Vector<ValueType> neighbourFaces(mesh.exec(), mesh.nProcFaces());
    detail::HaloExchange<ValueType> exchange(mesh.exec());
    exchange.start(mesh, procFaces, neighbourFaces.view());
    exchange.finish();
    return neighbourFaces;
}

#define NN_DECLARE_HALO_EXCHANGE(TYPENAME)                                                         \
    template class detail::HaloExchange<TYPENAME>;                                                 \
    template void exchangeGhostCells<TYPENAME>(const UnstructuredMesh&, Vector<TYPENAME>&);        \
    template Vector<TYPENAME>                                                                      \
    neighbourFaceValues<TYPENAME>(const UnstructuredMesh&, View<const TYPENAME>)

NN_FOR_ALL_VALUE_TYPES(NN_DECLARE_HALO_EXCHANGE);
NN_DECLARE_HALO_EXCHANGE(int); // global cell ids

} // namespace NeoN
