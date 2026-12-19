// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <complex>
#ifdef NF_WITH_MPI_SUPPORT
#include <mpi.h>
#endif
#include <span>
#include <type_traits>
#include <vector>

#include "NeoN/core/error.hpp"
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/primitives/vec3.hpp"

namespace NeoN
{

namespace mpi
{

/**
 * @brief Enumeration of MPI reduction operations
 */
enum class ReduceOp
{
    Max,
    Min,
    Sum,
    Prod,
    Land,
    Band,
    Lor,
    Bor,
    Maxloc,
    Minloc
};
}

#ifdef NF_WITH_MPI_SUPPORT

namespace mpi
{

namespace detail
{
/**
 * @brief Returns the scalar components of a value as a span: one element, or three for a Vec3.
 */
template<typename valueType>
auto components(valueType& value)
{
    static_assert(!std::is_array_v<valueType>, "pass an array to allReduce as a std::span");
    if constexpr (std::is_same_v<valueType, Vec3>)
    {
        return std::span<scalar, 3>(value.data(), 3);
    }
    else
    {
        return std::span<valueType, 1>(&value, 1);
    }
}
}

#ifdef NF_WITH_MPI_SUPPORT

/**
 * @brief Returns the corresponding MPI_Op for a given ReduceOp
 *
 * @param op The reduction operation
 * @return The corresponding MPI_Op
 */
constexpr MPI_Op getOp(const ReduceOp op)
{
    switch (op)
    {
    case ReduceOp::Max:
        return MPI_MAX;
    case ReduceOp::Min:
        return MPI_MIN;
    case ReduceOp::Sum:
        return MPI_SUM;
    case ReduceOp::Prod:
        return MPI_PROD;
    case ReduceOp::Land:
        return MPI_LAND;
    case ReduceOp::Band:
        return MPI_BAND;
    case ReduceOp::Lor:
        return MPI_LOR;
    case ReduceOp::Bor:
        return MPI_BOR;
    case ReduceOp::Maxloc:
        return MPI_MAXLOC;
    case ReduceOp::Minloc:
        return MPI_MINLOC;
    default:
        NF_ERROR_EXIT("Invalid MPI reduce operation requested.");
        return MPI_LOR; // This is to suppress the warning
    }
}

/**
 * @brief Returns the corresponding MPI_Datatype for a given C++ type
 *
 * @tparam valueType The C++ type
 * @return The corresponding MPI_Datatype
 */
template<typename valueType>
constexpr MPI_Datatype getType()
{
    if constexpr (std::is_same_v<valueType, char>) return MPI_CHAR;
    else if constexpr (std::is_same_v<valueType, wchar_t>)
        return MPI_WCHAR;
    else if constexpr (std::is_same_v<valueType, short>)
        return MPI_SHORT;
    else if constexpr (std::is_same_v<valueType, int>)
        return MPI_INT;
    else if constexpr (std::is_same_v<valueType, long>)
        return MPI_LONG;
    else if constexpr (std::is_same_v<valueType, long long>)
        return MPI_LONG_LONG;
    else if constexpr (std::is_same_v<valueType, unsigned short>)
        return MPI_UNSIGNED_SHORT;
    else if constexpr (std::is_same_v<valueType, unsigned>)
        return MPI_UNSIGNED;
    else if constexpr (std::is_same_v<valueType, unsigned long>)
        return MPI_UNSIGNED_LONG;
    else if constexpr (std::is_same_v<valueType, unsigned long long>)
        return MPI_UNSIGNED_LONG_LONG;
    else if constexpr (std::is_same_v<valueType, float>)
        return MPI_FLOAT;
    else if constexpr (std::is_same_v<valueType, double>)
        return MPI_DOUBLE;
    else if constexpr (std::is_same_v<valueType, long double>)
        return MPI_LONG_DOUBLE;
    else if constexpr (std::is_same_v<valueType, bool>)
        return MPI_CXX_BOOL;
    else if constexpr (std::is_same_v<valueType, std::complex<float>>)
        return MPI_CXX_FLOAT_COMPLEX;
    else if constexpr (std::is_same_v<valueType, std::complex<double>>)
        return MPI_CXX_DOUBLE_COMPLEX;
    else if constexpr (std::is_same_v<valueType, std::complex<long double>>)
        return MPI_CXX_LONG_DOUBLE_COMPLEX;
    else
        NF_ERROR_EXIT("Invalid MPI datatype requested.");
    return MPI_CHAR; // This is to suppress the warning
}

/**
 * @brief Performs a blocking all-reduce operation in place on a span of values across all
 * processes in the communicator.
 *
 * @tparam valueType The type of the values.
 * @param values The values to be all-reduced, element by element.
 * @param op The reduction operation to be performed.
 * @param comm The communicator across which the reduction operation is performed.
 * @note Blocking MPI operation.
 */
template<typename valueType, std::size_t extent>
void allReduce(std::span<valueType, extent> values, const ReduceOp op, MPI_Comm comm)
{
    MPI_Allreduce(
        MPI_IN_PLACE,
        reinterpret_cast<void*>(values.data()),
        static_cast<mpi_label_t>(values.size()),
        getType<valueType>(),
        getOp(op),
        comm
    );
}

/**
 * @brief Performs a blocking all-reduce operation on a value across all processes in the
 * communicator. A Vec3 is reduced per component.
 *
 * @tparam valueType The type of the value.
 * @param value The value to be all-reduced.
 * @param op The reduction operation to be performed.
 * @param comm The communicator across which the reduction operation is performed.
 * @note Blocking MPI operation.
 */
template<typename valueType>
void allReduce(valueType& value, const ReduceOp op, MPI_Comm comm)
{
    allReduce(detail::components(value), op, comm);
}

/** @brief Performs a blocking all-reduce operation on every entry of values, in one message. */
template<typename valueType, std::size_t size>
void allReduce(std::array<valueType, size>& values, const ReduceOp op, MPI_Comm comm)
{
    MPI_Allreduce(
        MPI_IN_PLACE,
        values.data(),
        static_cast<mpi_label_t>(size),
        getType<valueType>(),
        getOp(op),
        comm
    );
}

/**
 * @brief Non-blocking send of a set of scalar values to a remote rank.
 *
 * @tparam valueType The type of the scalar value.
 * @param buffer Pointer to first scalar value to be sent.
 * @param size The size of the send buffer, i.e. number of components/elements.
 * @param rankReceive The receiving rank index.
 * @param tag The tag of the message, used to identify the communication.
 * @param comm The MPI communicator across which the message is sent.
 * @param request Pointer to the MPI_Request object, is populated by the function.
 * @note Non-blocking MPI operation.
 */
template<typename valueType>
void isend(
    const valueType* buffer,
    const mpi_label_t size,
    mpi_label_t rankReceive,
    mpi_label_t tag,
    MPI_Comm comm,
    MPI_Request* request
)
{
    mpi_label_t err =
        MPI_Isend(buffer, size, getType<valueType>(), rankReceive, tag, comm, request);
    NF_DEBUG_ASSERT(err == MPI_SUCCESS, "MPI_Isend failed.");
}

/**
 * @brief Non-blocking receive of a set of scalar values from a remote rank.
 *
 * @tparam valueType The type of the scalar value.
 * @param buffer Pointer to the buffer where the received scalar values will be stored.
 * @param size The size of the receive buffer, i.e. number of components/elements.
 * @param rankSend The rank index of the sender.
 * @param tag The tag of the message, used to identify the communication.
 * @param comm The MPI communicator across which the message is received.
 * @param request Pointer to the MPI_Request object, is populated by the function.
 * @note Non-blocking MPI operation.
 */
template<typename valueType>
void irecv(
    valueType* buffer,
    const mpi_label_t size,
    mpi_label_t rankSend,
    mpi_label_t tag,
    MPI_Comm comm,
    MPI_Request* request
)
{
    mpi_label_t err = MPI_Irecv(buffer, size, getType<valueType>(), rankSend, tag, comm, request);
    NF_DEBUG_ASSERT(err == MPI_SUCCESS, "MPI_Irecv failed.");
}

/**
 * @brief Tests if a non-blocking communication request has completed.
 *
 * @param request Pointer to the MPI_Request object.
 * @return True if the request has completed, false otherwise.
 * @note Non-blocking MPI operation.
 */
inline bool test(MPI_Request* request)
{
    mpi_label_t flag;
    mpi_label_t err = MPI_Test(request, &flag, MPI_STATUS_IGNORE);
    NF_DEBUG_ASSERT(err == MPI_SUCCESS, "MPI_Test failed.");
    return static_cast<bool>(flag);
}

/**
 * @brief Blocks until all of the given non-blocking requests have completed.
 *
 * @param requests Pointer to the first element of a contiguous array of requests.
 * @param count The number of requests in the array.
 * @note Blocking MPI operation; the request statuses are ignored.
 */
inline void waitAll(MPI_Request* requests, const mpi_label_t count)
{
    if (count == 0) return;
    mpi_label_t err = MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
    NF_DEBUG_ASSERT(err == MPI_SUCCESS, "MPI_Waitall failed.");
}

/**
 * @brief Blocks until all requests in the given container have completed.
 *
 * @param requests A contiguous container of requests, e.g. std::vector<MPI_Request>.
 * @note Blocking MPI operation; the request statuses are ignored.
 */
inline void waitAll(std::vector<MPI_Request>& requests)
{
    waitAll(requests.data(), static_cast<mpi_label_t>(requests.size()));
}

/**
 * @brief Blocking all-to-all exchange of equally-sized data between all ranks.
 *
 * @tparam valueType The type of the data elements.
 * @param sendBuf Pointer to the send buffer.
 * @param sendCount Number of elements to send to each rank.
 * @param recvBuf Pointer to the receive buffer.
 * @param recvCount Number of elements to receive from each rank.
 * @param comm The MPI communicator.
 * @note Blocking MPI operation.
 */
template<typename valueType>
void allToAll(
    const valueType* sendBuf,
    mpi_label_t sendCount,
    valueType* recvBuf,
    mpi_label_t recvCount,
    MPI_Comm comm
)
{
    mpi_label_t err = MPI_Alltoall(
        sendBuf, sendCount, getType<valueType>(), recvBuf, recvCount, getType<valueType>(), comm
    );
    NF_DEBUG_ASSERT(err == MPI_SUCCESS, "MPI_Alltoall failed.");
}

/**
 * @brief Blocking all-to-all exchange of variable-length data between all ranks.
 *
 * @tparam valueType The type of the data elements.
 * @param sendBuf Pointer to the send buffer.
 * @param sendCounts Number of elements to send to each rank.
 * @param sendDispls Displacement (in elements) into sendBuf for each rank.
 * @param recvBuf Pointer to the receive buffer.
 * @param recvCounts Number of elements to receive from each rank.
 * @param recvDispls Displacement (in elements) into recvBuf for each rank.
 * @param comm The MPI communicator.
 * @note Blocking MPI operation.
 */
template<typename valueType>
void allToAllV(
    const valueType* sendBuf,
    const mpi_label_t* sendCounts,
    const mpi_label_t* sendDispls,
    valueType* recvBuf,
    const mpi_label_t* recvCounts,
    const mpi_label_t* recvDispls,
    MPI_Comm comm
)
{
    mpi_label_t err = MPI_Alltoallv(
        sendBuf,
        sendCounts,
        sendDispls,
        getType<valueType>(),
        recvBuf,
        recvCounts,
        recvDispls,
        getType<valueType>(),
        comm
    );
    NF_DEBUG_ASSERT(err == MPI_SUCCESS, "MPI_Alltoallv failed.");
}

#endif // NF_WITH_MPI_SUPPORT

/**
 * @brief Performs a blocking all-reduce operation in place on a span of values across all ranks
 * of MPI_COMM_WORLD.
 *
 * Declared in every build, so callers need no preprocessor guard. Without MPI support, or if MPI
 * is not initialized, the values are left unchanged; a distributed run has to initialize MPI
 * before it reduces. The reduction is always over MPI_COMM_WORLD, use the overload taking an
 * MPI_Comm for another communicator. Each call queries a default Environment, which is cheap
 * next to the reduction but not meant for inner loops.
 *
 * @tparam valueType The type of the values.
 * @param values The values to be all-reduced, element by element.
 * @param op The reduction operation to be performed.
 * @note Blocking MPI operation: every rank of MPI_COMM_WORLD has to call it.
 */
template<typename valueType, std::size_t extent>
void allReduce([[maybe_unused]] std::span<valueType, extent> values, [[maybe_unused]] ReduceOp op)
{
#ifdef NF_WITH_MPI_SUPPORT
    Environment env;
    if (env.isInitialized()) allReduce(values, op, env.comm());
#endif
}

/**
 * @brief Performs a blocking all-reduce operation in place on a single value across all ranks of
 * MPI_COMM_WORLD.
 *
 * Declared in every build, so callers need no preprocessor guard. Without MPI support, or if MPI
 * is not initialized, the value is left unchanged. A Vec3 is reduced per component. See the
 * span overload for the communicator.
 *
 * @tparam valueType The type of the value; pass arrays as a std::span.
 * @param value The value to be all-reduced.
 * @param op The reduction operation to be performed.
 * @note Blocking MPI operation: every rank of MPI_COMM_WORLD has to call it.
 */
template<typename valueType>
void allReduce(valueType& value, ReduceOp op)
{
    allReduce(detail::components(value), op);
}

} // namespace mpi

}
