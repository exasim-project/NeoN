// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <iostream>

#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"

#include "NeoN/fields/boundaryData.hpp"

#include <vector>

namespace NeoN
{

/**
 * @class Field
 * @brief Represents the domain fields for a computational domain.
 *
 * The Field class stores the internal fields and boundary information for
 * a computational domain. It provides access to the computed values, reference
 * values, value fractions, reference gradients, boundary types, offsets, and
 * the number of boundaries and boundary faces.
 *
 * The internal vector of a volume field is [owned cells | ghost cells]: its last nGhost()
 * entries are the values of cells owned by other ranks, filled by the halo exchange. Every
 * owned-only operation (reductions, norms, IO, the linear solve) uses ownedView(). Fields
 * without ghosts, e.g. surface fields and all serial fields, have nGhost() == 0.
 *
 * @tparam ValueType The type of the underlying field values
 */
template<typename ValueType>
class Field
{
public:

    Field(const Executor& exec) : exec_(exec), internalVector_(exec, 0), boundaryData_(exec, 0, 0)
    {}

    Field(const Executor& exec, localIdx nCells, const std::vector<localIdx>& offsets)
        : exec_(exec), internalVector_(exec, nCells), boundaryData_(exec, offsets)
    {}

    Field(
        const Executor& exec,
        const Vector<ValueType>& internalVector,
        const BoundaryData<ValueType>& boundaryData
    )
        // internalVector may hold the ghost cells a pending exchange of boundaryData writes
        : exec_(exec), internalVector_(exec, (boundaryData.waitAll(), internalVector)),
          boundaryData_(exec, boundaryData)
    {}

    Field(
        const Executor& exec, const Vector<ValueType>& internalVector, std::vector<localIdx> offsets
    )
        : exec_(exec), internalVector_(exec, internalVector), boundaryData_(exec, offsets)
    {}

    Field(const Executor& exec, localIdx internalSize, localIdx boundarySize)
        : exec_(exec), internalVector_(exec, internalSize), boundaryData_(exec, boundarySize)
    {}


    Field(const Field<ValueType>& rhs)
        : exec_(rhs.exec_), internalVector_((rhs.boundaryData_.waitAll(), rhs.internalVector_)),
          boundaryData_(rhs.boundaryData_), nGhost_(rhs.nGhost_)
    {}


    Field(Field<ValueType>&& rhs)
        : exec_(std::move(rhs.exec_)), internalVector_(std::move(rhs.internalVector_)),
          boundaryData_(std::move(rhs.boundaryData_)), nGhost_(rhs.nGhost_)
    {}


    Field<ValueType>& operator=(const Field<ValueType>& rhs)
    {
        // a pending exchange would write into the replaced internal vector, or miss the copy
        boundaryData_.waitAll();
        rhs.boundaryData_.waitAll();
        internalVector_ = rhs.internalVector_;
        boundaryData_ = rhs.boundaryData_;
        nGhost_ = rhs.nGhost_;
        return *this;
    }


    Field<ValueType>& operator=(Field<ValueType>&& rhs)
    {
        boundaryData_.waitAll();
        rhs.boundaryData_.waitAll();
        internalVector_ = std::move(rhs.internalVector_);
        boundaryData_ = std::move(rhs.boundaryData_);
        nGhost_ = rhs.nGhost_;
        return *this;
    }


    const Vector<ValueType>& internalVector() const { return internalVector_; }


    Vector<ValueType>& internalVector() { return internalVector_; }

    /** @brief the number of ghost cells at the end of the internal vector */
    localIdx nGhost() const { return nGhost_; }

    /** @brief the number of owned entries, the internal vector without its ghost cells */
    localIdx nOwned() const { return static_cast<localIdx>(internalVector_.size()) - nGhost_; }

    /**
     * @brief Set the number of ghost cells: resizes the internal vector to nOwned + nGhost,
     * keeping the owned values. Added ghost cells are not exchanged until the next halo exchange.
     */
    void setGhosts(localIdx nOwned, localIdx nGhost)
    {
        NF_ASSERT(
            internalVector_.size() == static_cast<sizeType>(nOwned)
                || internalVector_.size() == static_cast<sizeType>(nOwned + nGhost),
            "the internal vector has neither the owned nor the owned plus ghost size"
        );
        boundaryData_.waitAll();
        if (internalVector_.size() != static_cast<sizeType>(nOwned + nGhost))
        {
            internalVector_.resize(static_cast<sizeType>(nOwned + nGhost));
            // zero (the value-initialised ValueType) until the first halo exchange, so
            // whole-vector operations stay finite
            fill(internalVector_, ValueType {}, {nOwned, nOwned + nGhost});
            boundaryData_.markGhostsExchanged(false);
        }
        nGhost_ = nGhost;
    }

    /** @brief the owned entries, [0, nOwned()) of the internal vector */
    View<const ValueType> ownedView() const { return internalVector_.view({0, nOwned()}); }

    /** @copydoc ownedView() */
    View<ValueType> ownedView() { return internalVector_.view({0, nOwned()}); }

    /** @brief the ghost cells, [nOwned(), nOwned() + nGhost()) of the internal vector */
    View<const ValueType> ghostView() const
    {
        return internalVector_.view({nOwned(), nOwned() + nGhost_});
    }

    /** @copydoc ghostView() */
    View<ValueType> ghostView() { return internalVector_.view({nOwned(), nOwned() + nGhost_}); }


    const BoundaryData<ValueType>& boundaryData() const { return boundaryData_; }


    BoundaryData<ValueType>& boundaryData() { return boundaryData_; }

    const Executor& exec() const { return exec_; }

private:

    Executor exec_; ///< The executor on which the field is stored
    Vector<ValueType> internalVector_;
    BoundaryData<ValueType> boundaryData_;
    localIdx nGhost_ = 0; ///< The number of ghost cells at the end of internalVector_
};


} // namespace NeoN
