// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/fields/haloExchange.hpp"

#include <vector>
#include <utility>
#include <cstdio>
#include <algorithm>

#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/core/parallelAlgorithms.hpp"
#endif

namespace NeoN
{

#ifdef NF_WITH_MPI_SUPPORT
namespace detail
{
/* @brief Kernel of BoundaryData::waitAll: copies the ghost cells into the processor-face slots.
 * A named functor rather than a lambda, see the note at NEON_LAMBDA's definition. Only the MPI
 * build uses it, and only that build includes parallelAlgorithms.hpp, which defines
 * NEON_INLINE_FUNCTION.
 */
template<typename ValueType>
struct HaloToProcSlotsKernel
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

    /**
     * @brief Copy constructor, completes the halo exchange of rhs first.
     * @param rhs The boundaryVectors object to be copied.
     */
    BoundaryData(const BoundaryData<ValueType>& rhs)
        : exec_((rhs.waitAll(), rhs.exec_)), value_(rhs.value_), refValue_(rhs.refValue_),
          valueFraction_(rhs.valueFraction_), refGrad_(rhs.refGrad_),
          boundaryTypes_(rhs.boundaryTypes_), offset_(rhs.offset_), nBoundaries_(rhs.nBoundaries_),
          nBoundaryFaces_(rhs.nBoundaryFaces_), haloExchange_(rhs.haloExchange_),
          ghostsExchanged_(rhs.ghostsExchanged_)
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
          nBoundaryFaces_(rhs.nBoundaryFaces_), haloExchange_(std::move(rhs.haloExchange_)),
          ghostsExchanged_(rhs.ghostsExchanged_)
    {}


    /**
     * @brief Copy constructor.
     * @param rhs The boundaryVectors object to be copied.
     */
    BoundaryData(const Executor& exec, const BoundaryData<ValueType>& rhs)
        : exec_((rhs.waitAll(), rhs.exec_)), value_(exec, rhs.value_),
          refValue_(exec, rhs.refValue_), valueFraction_(exec, rhs.valueFraction_),
          refGrad_(exec, rhs.refGrad_), boundaryTypes_(exec, rhs.boundaryTypes_),
          offset_(SerialExecutor {}, rhs.offset_), nBoundaries_(rhs.nBoundaries_),
          nBoundaryFaces_(rhs.nBoundaryFaces_), haloExchange_(exec, rhs.haloExchange_),
          ghostsExchanged_(rhs.ghostsExchanged_)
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
          nBoundaryFaces_(nBoundaryFaces), haloExchange_(exec)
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
        // a pending exchange of ours would overwrite the assigned values, rhs's would be missed
        waitAll();
        rhs.waitAll();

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
        haloExchange_ = rhs.haloExchange_;
        ghostsExchanged_ = rhs.ghostsExchanged_;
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
        haloExchange_ = std::move(rhs.haloExchange_);
        ghostsExchanged_ = rhs.ghostsExchanged_;
        return *this;
    }

#ifdef NF_WITH_MPI_SUPPORT
    /**
     * @brief Start the halo exchange of a field: send source[map.sendIdx] to the neighbour
     * ranks and receive into its ghost cells.
     * @param ghosts the ghost cells at the end of the field's internal vector, written until
     * waitAll() returns
     * @param nProcSlots the number of processor-face slots at the end of value(): the ghost cells
     * [0, nProcSlots) are copied into them on completion, as processor patches still read their
     * values there. Any ghost cells after them belong to no processor face.
     */
    void startHaloExchange(
        const HaloMap& map,
        View<const ValueType> source,
        View<ValueType> ghosts,
        localIdx nProcSlots
    )
    {
        waitAll();
        nProcSlots_ = nProcSlots;
        ghosts_ = ghosts;
        haloExchange_.start(map, source, ghosts);
        ghostsExchanged_ = true;
    }
#endif

    /** @brief whether a halo exchange is in flight */
    bool haloExchangePending() const { return haloExchange_.pending(); }

    /** @brief whether a halo exchange filled the ghost cells of the field at least once */
    bool ghostsExchanged() const { return ghostsExchanged_; }

    /**
     * @brief Mark the ghost cells as holding the neighbour values without an exchange
     *
     * Only for a field computed cell by cell from fields whose ghost cells were exchanged: the
     * same pointwise operation on the ghost cells gives the values an exchange would.
     */
    void markGhostsExchanged(bool exchanged) { ghostsExchanged_ = exchanged; }

    /** @brief Complete the halo exchange in flight, if any. */
    void waitAll() const
    {
        if (!haloExchange_.pending()) return;
        haloExchange_.finish();
#ifdef NF_WITH_MPI_SUPPORT
        if (nProcSlots_ == 0) return;
        parallelFor(
            exec_,
            {0, nProcSlots_},
            detail::HaloToProcSlotsKernel<ValueType> {
                value_.view(),
                View<const ValueType>(ghosts_.data(), ghosts_.size()),
                static_cast<localIdx>(nBoundaryFaces_) - nProcSlots_
            },
            "haloToProcSlots"
        );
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

    HaloExchange<ValueType> haloExchange_; ///< The messages of the field's halo exchange.
    View<ValueType> ghosts_;               ///< The ghost cells the exchange in flight writes.
    localIdx nProcSlots_ = 0; ///< The number of processor-face slots the ghosts are copied into.
    bool ghostsExchanged_ = false; ///< Whether an exchange filled the ghost cells.
};


}
