// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/vector/vector.hpp"

#include <vector>
#include <utility>
#include <cstdio>
#include <algorithm>

#ifdef NF_WITH_MPI_SUPPORT
#include <mpi.h>
#include <optional>
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/mpi/operators.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/helpers/exceptions.hpp"
#endif

namespace NeoN
{

#ifdef NF_WITH_MPI_SUPPORT
namespace detail
{
/* @brief Kernel of BoundaryData::waitAll: copies a received halo buffer into the patch.
 * A named functor rather than a lambda, see the note at NEON_LAMBDA's definition. Only the MPI
 * build uses it, and only that build includes parallelAlgorithms.hpp, which defines
 * NEON_INLINE_FUNCTION.
 */
template<typename ValueType>
struct CopyRecvBufferKernel
{
    View<ValueType> dst;
    View<const ValueType> src;
    localIdx start;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx k) const { dst[start + k] = src[k]; }
};
}
#endif

/**
 * @class BoundaryData
 * @brief Represents the boundary fields for a computational domain.
 *
 * The BoundaryData class stores the boundary conditions and related
 * information for a computational domain. It provides access to the computed
 * values, reference values, value fractions, reference gradients, boundary
 * types, offsets, and the number of boundaries and boundary faces.
 *
 * @tparam ValueType The type of the underlying field values
 */
template<typename ValueType>
class BoundaryData
{

public:

    using BoundaryDataType = ValueType;

    ~BoundaryData()
    {
        // commBuffers_ backs the memory of any in-flight MPI_Isend/MPI_Irecv calls.
        // Destroying them while operations are pending is undefined behaviour, so
        // drain all outstanding requests before the storage is freed.
        waitAll();
    }

    /**
     * @brief Copy constructor.
     * @param rhs The boundaryVectors object to be copied.
     */
    BoundaryData(const BoundaryData<ValueType>& rhs)
        : exec_(rhs.exec_), value_(rhs.value_), refValue_(rhs.refValue_),
          valueFraction_(rhs.valueFraction_), refGrad_(rhs.refGrad_),
          boundaryTypes_(rhs.boundaryTypes_), offset_(rhs.offset_), nBoundaries_(rhs.nBoundaries_),
          nBoundaryFaces_(rhs.nBoundaryFaces_)
    {}

    /**
     * @brief Move constructor.
     * @note The user-declared destructor and copy constructor suppress the implicit move
     * constructor, so without this every move (e.g. Field's move constructor) copied all
     * boundary vectors. Completes any in-flight processor-halo exchange of rhs first, so no
     * pending MPI request refers to the moved buffers.
     * @param rhs The boundaryVectors object to be moved from.
     */
    BoundaryData(BoundaryData<ValueType>&& rhs)
        : exec_((rhs.waitAll(), rhs.exec_)), value_(std::move(rhs.value_)),
          refValue_(std::move(rhs.refValue_)), valueFraction_(std::move(rhs.valueFraction_)),
          refGrad_(std::move(rhs.refGrad_)), boundaryTypes_(std::move(rhs.boundaryTypes_)),
          offset_(std::move(rhs.offset_)), nBoundaries_(rhs.nBoundaries_),
          nBoundaryFaces_(rhs.nBoundaryFaces_)
    {}


    /**
     * @brief Copy constructor.
     * @param rhs The boundaryVectors object to be copied.
     */
    BoundaryData(const Executor& exec, const BoundaryData<ValueType>& rhs)
        : exec_(rhs.exec_), value_(exec, rhs.value_), refValue_(exec, rhs.refValue_),
          valueFraction_(exec, rhs.valueFraction_), refGrad_(exec, rhs.refGrad_),
          boundaryTypes_(exec, rhs.boundaryTypes_), offset_(SerialExecutor {}, rhs.offset_),
          nBoundaries_(rhs.nBoundaries_), nBoundaryFaces_(rhs.nBoundaryFaces_)
    {}


    /**
     * @brief constructor with default initialized Vectors from sizes.
     * @param exec - The executor
     * @param nBoundaryFaces - The total number of boundary faces
     * @param nBoundaryType - The total number of boundary patches
     */
    BoundaryData(const Executor& exec, sizeType nBoundaryFaces, localIdx nBoundaryTypes)
        : exec_(exec), value_(exec, nBoundaryFaces, ValueType {}),
          refValue_(exec, nBoundaryFaces, ValueType {}),
          valueFraction_(exec, nBoundaryFaces, scalar(0)),
          refGrad_(exec, nBoundaryFaces, ValueType {}), boundaryTypes_(exec, nBoundaryTypes),
          offset_(SerialExecutor {}, nBoundaryTypes + 1), nBoundaries_(nBoundaryTypes),
          nBoundaryFaces_(nBoundaryFaces)
    {}

    /**
     * @brief constructor from a given offsets vector
     * @warn all members except offsets are default constructed
     * @param exec - The executor
     * @param offsets - The total number of boundary faces
     */
    BoundaryData(const Executor& exec, const std::vector<localIdx>& offsets)
        : BoundaryData(exec, offsets.back(), static_cast<localIdx>(offsets.size() - 1))
    {
        offset_ = Vector(SerialExecutor {}, offsets);
    }


    /** @copydoc BoundaryData::value()*/
    const Vector<ValueType>& value() const
    {
        waitAll();
        return value_;
    }

    /**
     * @brief Get the view storing the computed values from the boundary
     * condition.
     * @note calls waitAll to ensure all boundary data is updated.
     * @return The view storing the computed values.
     */
    Vector<ValueType>& value()
    {
        waitAll();
        return value_;
    }

    /** @copydoc BoundaryData::refValue()*/
    const Vector<ValueType>& refValue() const { return refValue_; }

    /**
     * @brief Get the view storing the Dirichlet boundary values.
     * @return The view storing the Dirichlet boundary values.
     */
    Vector<ValueType>& refValue() { return refValue_; }

    /** @copydoc BoundaryData::valueFraction()*/
    const Vector<scalar>& valueFraction() const { return valueFraction_; }

    /**
     * @brief Get the view storing the fraction of the boundary value.
     * @return The view storing the fraction of the boundary value.
     */
    Vector<scalar>& valueFraction() { return valueFraction_; }

    /** @copydoc BoundaryData::refGrad()*/
    const Vector<ValueType>& refGrad() const { return refGrad_; }

    /**
     * @brief Get the view storing the Neumann boundary values.
     * @return The view storing the Neumann boundary values.
     */
    Vector<ValueType>& refGrad() { return refGrad_; }

    /**
     * @brief Get the view storing the boundary types.
     * @return The view storing the boundary types.
     */
    const Vector<int>& boundaryTypes() const { return boundaryTypes_; }

    /**
     * @brief Get the view storing the offsets of each boundary.
     * @return The view storing the offsets of each boundary.
     */
    const Vector<localIdx>& offset() const { return offset_; }

    /**
     * @brief Get the number of boundaries.
     * @return The number of boundaries.
     */
    sizeType nBoundaries() const { return nBoundaries_; }

    /**
     * @brief Get the number of boundary faces.
     * @return The number of boundary faces.
     */
    sizeType nBoundaryFaces() const { return nBoundaryFaces_; }

    /**
     * @brief Get the number of boundary faces for this patch.
     * @return The number of boundary faces for this patch.
     */
    sizeType nBoundaryFaces(localIdx patchId) const
    {
        return offset_.data()[patchId + 1] - offset_.data()[patchId];
    }

    const Executor& exec() { return exec_; }

    BoundaryData<ValueType>& operator=(const BoundaryData<ValueType>& rhs)
    {

        // TODO maybe dont overwrite nBoundaries and nBoundaryFaces
        // but use them for a sanity check
        nBoundaries_ = rhs.nBoundaries_;
        nBoundaryFaces_ = rhs.nBoundaryFaces_;

        value_ = rhs.value_;
        refValue_ = rhs.refValue_;
        valueFraction_ = rhs.valueFraction_;
        refGrad_ = rhs.refGrad_;
        boundaryTypes_ = rhs.boundaryTypes_;
        offset_ = rhs.offset_;
        return *this;
    }

    // Non-const rvalue: with `const BoundaryData&&` the std::move calls below bound to the Vector
    // copy assignments, so a move assignment copied every boundary vector.
    BoundaryData<ValueType>& operator=(BoundaryData<ValueType>&& rhs)
    {
        // finish pending halo exchanges: ours would write into the replaced vectors, rhs's
        // would refer to the moved buffers
        waitAll();
        rhs.waitAll();

        // TODO maybe dont overwrite nBoundaries and nBoundaryFaces
        // but use them for a sanity check
        nBoundaries_ = rhs.nBoundaries_;
        nBoundaryFaces_ = rhs.nBoundaryFaces_;

        value_ = std::move(rhs.value_);
        refValue_ = std::move(rhs.refValue_);
        valueFraction_ = std::move(rhs.valueFraction_);
        refGrad_ = std::move(rhs.refGrad_);
        boundaryTypes_ = std::move(rhs.boundaryTypes_);
        offset_ = std::move(rhs.offset_);
        return *this;
    }

#ifdef NF_WITH_MPI_SUPPORT
    void communicate(std::pair<localIdx, localIdx> range, int neighborRank)
    {
        const auto [rangeStart, rangeEnd] = range;
        validateInput(
            rangeEnd > rangeStart, "range ending index must be larger than range starting index"
        );
        const localIdx patchSize = rangeEnd - rangeStart;

        mpi::Environment mpiEnv;
        CommBuffer buf;
        buf.rangeStart = rangeStart;
        buf.patchSize = patchSize;

        const auto byteCount =
            static_cast<mpi_label_t>(patchSize) * static_cast<mpi_label_t>(sizeof(ValueType));
        const auto neighborRankLabel = static_cast<mpi_label_t>(neighborRank);

        // Deterministic, symmetric tag for the processor patch shared by (myRank, neighborRank).
        // A unique tag per unordered rank pair, identical on both sides, makes each isend/irecv
        // match its true partner regardless of posting order. min*P+max is symmetric so both
        // ranks of the pair compute the same tag.
        const auto nProcs = static_cast<mpi_label_t>(mpiEnv.sizeRank());
        const auto myRankLabel = static_cast<mpi_label_t>(mpiEnv.rank());
        const mpi_label_t pairTag = std::min(myRankLabel, neighborRankLabel) * nProcs
                                  + std::max(myRankLabel, neighborRankLabel);

        const bool useGpuPath = mpiEnv.gpuAwareMpi() && std::holds_alternative<GPUExecutor>(exec_);

        MPI_Request sendReq, recvReq;
        if (useGpuPath)
        {
            buf.deviceRecvBuf = Vector<ValueType>(exec_, patchSize, ValueType {});
            // The zero-fill above is an asynchronous kernel and MPI does not order against it:
            // without a fence it can overwrite halo data that already arrived through irecv.
            fence(exec_);
            mpi::isend<char>(
                reinterpret_cast<const char*>(value_.data() + rangeStart),
                byteCount,
                neighborRankLabel,
                pairTag,
                mpiEnv.comm(),
                &sendReq
            );
            mpi::irecv<char>(
                reinterpret_cast<char*>(buf.deviceRecvBuf->data()),
                byteCount,
                neighborRankLabel,
                pairTag,
                mpiEnv.comm(),
                &recvReq
            );
        }
        else
        {
            auto valH = value_.copyToHost();
            buf.sendBuf.resize(static_cast<sizeType>(patchSize));
            buf.recvBuf.resize(static_cast<sizeType>(patchSize));
            for (localIdx k = 0; k < patchSize; k++)
                buf.sendBuf[static_cast<sizeType>(k)] = valH.view()[rangeStart + k];
            mpi::isend<char>(
                reinterpret_cast<const char*>(buf.sendBuf.data()),
                byteCount,
                neighborRankLabel,
                pairTag,
                mpiEnv.comm(),
                &sendReq
            );
            mpi::irecv<char>(
                reinterpret_cast<char*>(buf.recvBuf.data()),
                byteCount,
                neighborRankLabel,
                pairTag,
                mpiEnv.comm(),
                &recvReq
            );
        }
        communicating_ = true;
        requests_.push_back(sendReq);
        requests_.push_back(recvReq);
        commBuffers_.push_back(std::move(buf));
    }

    bool isComplete() const
    {
        if (requests_.empty() || !communicating_) return true;
        for (auto& req : requests_)
        {
            if (!mpi::test(&req)) return false;
        }
        communicating_ = false;
        return true;
    }


#endif

    void waitAll() const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (requests_.empty() || !communicating_) return;
        while (!isComplete())
        {
        }
        mpi::Environment mpiEnv;
        const bool useGpuPath = mpiEnv.gpuAwareMpi() && std::holds_alternative<GPUExecutor>(exec_);
        if (useGpuPath)
        {
            for (const auto& buf : commBuffers_)
            {
                auto srcView = buf.deviceRecvBuf->view();
                auto dstView = value_.view();
                const localIdx start = buf.rangeStart;
                parallelFor(
                    exec_,
                    {0, buf.patchSize},
                    detail::CopyRecvBufferKernel<ValueType> {dstView, srcView, start}
                );
            }
            // The copy kernels read deviceRecvBuf, which commBuffers_.clear() below frees; with a
            // memory pool a later irecv could reuse that memory while they still run.
            fence(exec_);
        }
        else if (std::holds_alternative<GPUExecutor>(exec_))
        {
            // GPU executor but not GPU-aware MPI: data was staged through host buffers.
            // Copy received host data back to the device in-place (via copy-assign, not
            // move-assign) so that value_.data() stays the same pointer and any View
            // obtained from value() before the exchange remains valid.
            auto valH = value_.copyToHost();
            for (const auto& buf : commBuffers_)
            {
                for (localIdx k = 0; k < buf.patchSize; k++)
                    valH.view()[buf.rangeStart + k] = buf.recvBuf[static_cast<sizeType>(k)];
            }
            Vector<ValueType> backToDevice = valH.copyToExecutor(exec_);
            value_ = backToDevice; // operator=(const Vector&): setContainer dispatches async kernel
            // Fence before backToDevice goes out of scope: the setContainer kernel reads from
            // backToDevice.data_; freeing it while the kernel runs is a GPU page fault.
            fence(exec_);
        }
        else
        {
            // SerialExecutor or CPUExecutor: value_ lives in host-accessible memory;
            // write received data directly without any intermediate allocation.
            for (const auto& buf : commBuffers_)
            {
                ValueType* dst = value_.data() + buf.rangeStart;
                for (localIdx k = 0; k < buf.patchSize; k++)
                    dst[k] = buf.recvBuf[static_cast<sizeType>(k)];
            }
        }
        requests_.clear();
        communicating_ = false;
        commBuffers_.clear();
#endif
    }

    /**
     * @brief Get the range for a given patchId
     * @return The number of boundary faces.
     */
    std::pair<localIdx, localIdx> range(localIdx patchId) const
    {
        return {offset_.data()[patchId], offset_.data()[patchId + 1]};
    }

private:

    /// Grants NoWaitAccess (and only it) access to valueNoWait().
    friend struct NoWaitAccess;

    /**
     * @brief Non-draining access to the value storage.
     * @warning Does NOT call waitAll(), so any in-flight processor-halo exchange is left pending.
     * Used by the processor boundary condition to SEED the owner value before posting its
     * isend/irecv: seeding must NOT drain a previous patch's exchange, because completing and
     * clearing the comm buffers patch-by-patch (mid correctBoundaryConditions loop) serialises the
     * halo exchange and, on a rank with two proc patches, leaves the second patch's recv
     * unmatched — the halo then silently keeps its owner seed. All patches must post first; the
     * single waitAll() triggered by the next real value() read then completes them together.
     *
     * Deliberately private: bypassing waitAll() is easy to misuse, so access goes through the
     * NoWaitAccess passkey struct, keeping the set of callers auditable.
     */
    Vector<ValueType>& valueNoWait() { return value_; }

    Executor exec_;                   ///< The executor on which the field is stored
    mutable Vector<ValueType> value_; ///< The Vector storing the computed values from the
                                      ///< boundary condition.
    Vector<ValueType> refValue_;      ///< The Vector storing the Dirichlet boundary values.
    Vector<scalar>
        valueFraction_; ///< Fraction between Dirichlet (1.0) and Neuman (0.0) boundary value
    Vector<ValueType> refGrad_; ///< The Vector storing the Neumann boundary values.
    Vector<int> boundaryTypes_; ///< The Vector storing the boundary types.
    Vector<localIdx> offset_;   ///< The Vector storing the offsets of each boundary.
    sizeType nBoundaries_;      ///< The number of boundaries.
    sizeType nBoundaryFaces_;   ///< The number of boundary faces.

#ifdef NF_WITH_MPI_SUPPORT
    struct CommBuffer
    {
        std::vector<ValueType> sendBuf;                 // host staging, used when !gpuAwareMpi
        std::vector<ValueType> recvBuf;                 // host staging, used when !gpuAwareMpi
        std::optional<Vector<ValueType>> deviceRecvBuf; // device buffer, used when gpuAwareMpi
        localIdx rangeStart;
        sizeType patchSize;
    };
    mutable std::vector<MPI_Request>
        requests_; ///< Pending MPI requests (send+recv pairs per patch).
    mutable std::vector<CommBuffer>
        commBuffers_; ///< Send/recv staging buffers for pending requests.
    mutable bool communicating_ = false;
#endif
};

/**
 * @brief Passkey granting non-draining access to BoundaryData's value storage.
 *
 * BoundaryData::valueNoWait() is private because skipping waitAll() leaves in-flight
 * processor-halo exchanges pending and is easy to misuse. Callers that legitimately need it
 * (the processor boundary condition seeding owner values before posting its exchange) go
 * through this struct, so every bypass site is greppable via NoWaitAccess.
 */
struct NoWaitAccess
{
    template<typename ValueType>
    static Vector<ValueType>& value(BoundaryData<ValueType>& in)
    {
        return in.valueNoWait();
    }
};

}
