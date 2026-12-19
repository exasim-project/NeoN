// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/fields/boundaryData.hpp"

namespace NeoN
{

/**
 * @brief The owned entries of a field's internal vector, [0, nOwned), without the ghost cells.
 *
 * A non-owning handle: it refers to the field's vector, which must outlive it. The Python
 * bindings return it from a volume field's internal_vector(), so arrays handed to Python hold
 * the owned cells only, and convert a Vector to it: a function bound for an OwnedVector takes both.
 * A writer of the owned values calls markGhostsStale(): the ghost cells no longer hold the
 * neighbour values until the field's next exchange.
 */
template<typename ValueType>
struct OwnedVector
{
    Vector<ValueType>* vector; //!< the field's internal vector, owned cells then ghost cells
    localIdx nOwned;           //!< the number of owned cells
    BoundaryData<ValueType>* boundaryData; //!< the field's, holds ghostsExchanged; may be null

    /** @brief the owned entries of a field's internal vector */
    OwnedVector(
        Vector<ValueType>& fieldVector, localIdx owned, BoundaryData<ValueType>& fieldBoundaryData
    )
        : vector(&fieldVector), nOwned(owned), boundaryData(&fieldBoundaryData)
    {}

    /** @brief all entries of a vector without ghost cells */
    explicit OwnedVector(Vector<ValueType>& allOwned)
        : vector(&allOwned), nOwned(static_cast<localIdx>(allOwned.size())), boundaryData(nullptr)
    {}

    /** @brief clear the field's ghostsExchanged flag, after a write of the owned values */
    void markGhostsStale() const
    {
        if (boundaryData != nullptr) boundaryData->markGhostsExchanged(false);
    }

    /** @brief the executor of the field's vector */
    [[nodiscard]] const Executor& exec() const { return vector->exec(); }

    /** @brief the owned values, the first nOwned entries of the field's vector */
    [[nodiscard]] const ValueType* data() const { return vector->data(); }

    /** @brief the number of owned values */
    [[nodiscard]] localIdx size() const { return nOwned; }

    /** @brief a new vector with the owned values, on the field's executor */
    [[nodiscard]] Vector<ValueType> copy() const
    {
        return {vector->exec(), vector->data(), static_cast<sizeType>(nOwned), vector->exec()};
    }
};

/** @brief the owned entries of @p field's internal vector */
template<typename FieldType>
auto ownedVector(FieldType& field)
{
    using ValueType = typename FieldType::VectorValueType;
    return OwnedVector<ValueType> {field.internalVector(), field.nOwned(), field.boundaryData()};
}

} // namespace NeoN
