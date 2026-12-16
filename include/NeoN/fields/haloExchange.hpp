// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <variant>
#include <vector>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"

#ifdef NF_WITH_MPI_SUPPORT
#include <algorithm>
#include <mpi.h>
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/mpi/operators.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#endif

namespace NeoN
{

/**
 * @struct HaloMap
 * @brief The entries a rank sends to and receives from its neighbour ranks.
 *
 * Block b goes to and comes from ranks[b]: it sends source[sendIdx[k]] for k in
 * [sendOffsets[b], sendOffsets[b + 1]) and receives into halo[recvOffsets[b], recvOffsets[b + 1]).
 * The partner rank posts the matching block with as many entries in the opposite direction. The
 * send lists are arbitrary indices, so a halo can hold values that belong to no processor face.
 */
struct HaloMap
{
    std::vector<int> ranks;
    std::vector<localIdx> sendOffsets;
    Vector<localIdx> sendIdx;
    std::vector<localIdx> recvOffsets;

    localIdx nBlocks() const { return static_cast<localIdx>(ranks.size()); }

    localIdx nHalo() const { return recvOffsets.back(); }
};

#ifdef NF_WITH_MPI_SUPPORT
namespace detail
{
/* Kernel of HaloExchange::start: gathers the entries to send. A named functor rather than a
 * lambda, see the note at NEON_LAMBDA's definition.
 */
template<typename ValueType>
struct PackHaloKernel
{
    View<ValueType> send;
    View<const ValueType> source;
    View<const localIdx> sendIdx;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx k) const { send[k] = source[sendIdx[k]]; }
};
}
#endif

/**
 * @class HaloExchange
 * @brief Fills a halo from the neighbour ranks with non-blocking MPI.
 *
 * The halo is either a given view, e.g. the ghost cells at the end of a field's internal vector,
 * or a buffer the exchange owns, see halo().
 * start() packs the entries to send on the executor and posts the messages, finish() waits for
 * them; halo() finishes first. On a GPU executor without GPU-aware MPI the messages go through
 * host buffers that hold only the packed entries and the halo, never a whole field. The send and
 * receive buffers are kept between exchanges.
 */
template<typename ValueType>
class HaloExchange
{
public:

    explicit HaloExchange(const Executor& exec) : exec_(exec), halo_(exec, 0), send_(exec, 0) {}

    HaloExchange(const Executor& exec, const HaloExchange& rhs)
        : exec_(exec), halo_(exec, rhs.halo()), send_(exec, 0)
    {}

    HaloExchange(const HaloExchange& rhs) : HaloExchange(rhs.exec_, rhs) {}

    HaloExchange(HaloExchange&& rhs)
        : exec_((rhs.finish(), rhs.exec_)), halo_(std::move(rhs.halo_)), send_(exec_, 0)
    {}

    HaloExchange& operator=(const HaloExchange& rhs)
    {
        finish();
        halo_ = rhs.halo();
        return *this;
    }

    HaloExchange& operator=(HaloExchange&& rhs)
    {
        finish();
        rhs.finish();
        halo_ = std::move(rhs.halo_);
        return *this;
    }

    // pending messages refer to the buffers
    ~HaloExchange() { finish(); }

    /** @brief whether messages are in flight */
    bool pending() const { return !requests_.empty(); }

    /** @brief the halo values, after the exchange in flight completed */
    const Vector<ValueType>& halo() const
    {
        finish();
        return halo_;
    }

#ifdef NF_WITH_MPI_SUPPORT
    /** @brief pack source[map.sendIdx] and post the messages of all blocks of map into halo() */
    void start(const HaloMap& map, View<const ValueType> source)
    {
        finish();
        const auto nHalo = static_cast<sizeType>(map.nHalo());
        if (halo_.size() != nHalo) halo_ = Vector<ValueType>(exec_, nHalo);
        start(map, source, halo_.view());
    }

    /**
     * @brief pack source[map.sendIdx] and post the messages of all blocks of map into dest
     * @param dest map.nHalo() entries, written until finish() returns; may be the tail of the
     * vector source points into
     */
    void start(const HaloMap& map, View<const ValueType> source, View<ValueType> dest)
    {
        finish();
        const auto nSend = static_cast<sizeType>(map.sendOffsets.back());
        const auto nHalo = static_cast<sizeType>(map.nHalo());
        NF_ASSERT(dest.size() == nHalo, "the halo does not match the halo map");
        dest_ = dest;
        if (send_.size() != nSend) send_ = Vector<ValueType>(exec_, nSend);
        if (map.nBlocks() == 0) return;
        parallelFor(
            exec_,
            {0, static_cast<localIdx>(nSend)},
            detail::PackHaloKernel<ValueType> {send_.view(), source, map.sendIdx.view()},
            "haloExchangePack"
        );
        // MPI is not ordered with kernels: the pack has to be done before the send reads it,
        // and no kernel may still read the halo the receive overwrites.
        fence(exec_);

        mpi::Environment mpiEnv;
        staged_ = std::holds_alternative<GPUExecutor>(exec_) && !mpiEnv.gpuAwareMpi();
        const ValueType* sendPtr = send_.data();
        ValueType* recvPtr = dest.data();
        if (staged_)
        {
            hostSend_.resize(nSend);
            hostRecv_.resize(nHalo);
            std::visit(
                detail::deepCopyVisitor(nSend, send_.data(), hostSend_.data()),
                exec_,
                Executor(SerialExecutor {})
            );
            sendPtr = hostSend_.data();
            recvPtr = hostRecv_.data();
        }
        post(map, mpiEnv, sendPtr, recvPtr);
    }
#endif

    /** @brief wait for the messages in flight, the halo then holds the received values */
    void finish() const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!pending()) return;
        mpi::waitAll(requests_);
        requests_.clear();
        if (staged_)
        {
            // a blocking copy, so the halo is complete on the device when finish returns
            std::visit(
                detail::deepCopyVisitor(hostRecv_.size(), hostRecv_.data(), dest_.data()),
                Executor(SerialExecutor {}),
                exec_
            );
        }
#endif
    }

private:

#ifdef NF_WITH_MPI_SUPPORT
    void
    post(const HaloMap& map, const mpi::Environment& mpiEnv, const ValueType* send, ValueType* recv)
    {
        const auto nProcs = static_cast<mpi_label_t>(mpiEnv.sizeRank());
        const auto myRank = static_cast<mpi_label_t>(mpiEnv.rank());
        const auto bytes = [](localIdx n)
        { return static_cast<mpi_label_t>(n) * static_cast<mpi_label_t>(sizeof(ValueType)); };
        for (localIdx b = 0; b < map.nBlocks(); ++b)
        {
            const auto rank = static_cast<mpi_label_t>(map.ranks[static_cast<sizeType>(b)]);
            // one tag per unordered rank pair, the same on both sides; blocks to the same rank
            // match in posting order
            const auto tag = std::min(myRank, rank) * nProcs + std::max(myRank, rank);
            const auto sb = static_cast<sizeType>(b);
            requests_.emplace_back();
            mpi::irecv<char>(
                reinterpret_cast<char*>(recv + map.recvOffsets[sb]),
                bytes(map.recvOffsets[sb + 1] - map.recvOffsets[sb]),
                rank,
                tag,
                mpiEnv.comm(),
                &requests_.back()
            );
            requests_.emplace_back();
            mpi::isend<char>(
                reinterpret_cast<const char*>(send + map.sendOffsets[sb]),
                bytes(map.sendOffsets[sb + 1] - map.sendOffsets[sb]),
                rank,
                tag,
                mpiEnv.comm(),
                &requests_.back()
            );
        }
    }

    mutable std::vector<MPI_Request> requests_;
#else
    // without MPI nothing is ever in flight
    std::vector<int> requests_;
#endif

    Executor exec_;
    mutable Vector<ValueType> halo_; ///< the halo of start(map, source)
    View<ValueType> dest_;           ///< the halo the messages in flight write
    Vector<ValueType> send_;
    std::vector<ValueType> hostSend_;
    std::vector<ValueType> hostRecv_;
    bool staged_ = false;
};

} // namespace NeoN
