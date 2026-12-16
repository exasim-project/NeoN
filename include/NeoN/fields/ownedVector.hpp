// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/vector/vector.hpp"

namespace NeoN
{

/**
 * @brief The owned entries of a field's internal vector, [0, nOwned), without the ghost cells.
 *
 * A non-owning handle: it refers to the field's vector, which must outlive it. The Python
 * bindings return it from a volume field's internal_vector(), so arrays handed to Python hold
 * the owned cells only.
 */
template<typename ValueType>
struct OwnedVector
{
    Vector<ValueType>* vector; //!< the field's internal vector, owned cells then ghost cells
    localIdx nOwned;           //!< the number of owned cells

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
    return OwnedVector<ValueType> {&field.internalVector(), field.nOwned()};
}

} // namespace NeoN
