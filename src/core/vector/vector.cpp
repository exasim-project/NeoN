// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <variant>
#include <vector>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/macros.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/executor/serialExecutor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/symmTensor.hpp"
#include "NeoN/core/primitives/tensor.hpp"

namespace NeoN
{

template<typename ValueType>
Vector<ValueType>::Vector(const Executor& exec, sizeType size)
    // Delegate to the value ctor so a freshly allocated Vector is zero-initialized rather than
    // holding uninitialized pool memory. The pool's alloc<>() does not clear memory, so without
    // this a field read before its first write returns garbage (huge/NaN), which silently poisons
    // any consumer (e.g. surface interpolation reading a not-yet-written boundary). Same zero
    // (ValueType {}) that BoundaryData uses for its members.
    : Vector(exec, size, ValueType {})
{}

template<typename ValueType>
Vector<ValueType>::Vector(
    const Executor& exec, const ValueType* in, sizeType size, Executor hostExec
)
    : size_(size), data_(nullptr), exec_(exec)
{
    void* ptr = nullptr;
    std::visit(
        [&ptr, size](const auto& concreteExec)
        { ptr = concreteExec.template alloc<ValueType>(size); },
        exec_
    );
    data_ = static_cast<ValueType*>(ptr);
    std::visit(detail::deepCopyVisitor<ValueType>(size_, in, data_), hostExec, exec_);
}

template<typename ValueType>
Vector<ValueType>::Vector(const Executor& exec, sizeType size, ValueType value)
    : size_(size), data_(nullptr), exec_(exec)
{
    void* ptr = nullptr;
    std::visit(
        [&ptr, size](const auto& execu) { ptr = execu.template alloc<ValueType>(size); }, exec_
    );
    data_ = static_cast<ValueType*>(ptr);
    NeoN::fill(*this, value);
}

template<typename ValueType>
Vector<ValueType>::Vector(const Executor& exec, std::vector<ValueType> in)
    : Vector(exec, in.data(), in.size())
{}

template<typename ValueType>
Vector<ValueType>::Vector(const Executor& exec, const Vector<ValueType>& in)
    : Vector(exec, in.data(), in.size(), in.exec())
{}

template<typename ValueType>
Vector<ValueType>::Vector(const Vector<ValueType>& rhs)
    : Vector(rhs.exec(), rhs.data(), rhs.size(), rhs.exec())
{}

template<typename ValueType>
Vector<ValueType>::Vector(Vector<ValueType>&& rhs) noexcept
    : size_(rhs.size_), data_(rhs.data_), exec_(rhs.exec_)
{
    rhs.data_ = nullptr;
    rhs.size_ = 0;
}

template<typename ValueType>
Vector<ValueType>::~Vector()
{
    // No fence before free: kernels touching data_ and the allocator free run on the same Kokkos
    // execution-space stream, so the free is already ordered after any in-flight kernel on *this.
    // A device-wide fence here would needlessly serialize every temporary-Vector destruction.
    // Guard against nullptr: move-constructed-from Vectors have data_==nullptr.
    // kokkos_free(nullptr) is implementation-defined (may throw); skip the call.
    if (data_ != nullptr)
    {
        std::visit([this](const auto& exec) { exec.free(data_); }, exec_);
    }
    data_ = nullptr;
}

template<typename ValueType>
[[nodiscard]] Vector<ValueType> Vector<ValueType>::copyToExecutor(Executor dstExec) const
{
    if (dstExec == exec_) return *this;

    Vector<ValueType> result(dstExec, size_);
    std::visit(detail::deepCopyVisitor(size_, data_, result.data()), exec_, dstExec);

    return result;
}

template<typename ValueType>
[[nodiscard]] Vector<ValueType> Vector<ValueType>::copyToHost() const
{
    return copyToExecutor(SerialExecutor());
}

template<typename ValueType>
void Vector<ValueType>::copyToHost(Vector<ValueType>& result)
{
    NF_DEBUG_ASSERT(
        result.size() == size_, "Parsed Vector size not the same as current field size"
    );
    result = copyToExecutor(SerialExecutor());
}

template<typename ValueType>
[[nodiscard]] Vector<ValueType> Vector<ValueType>::makeCopy() const
{
    Executor dstExec = exec_;

    Vector<ValueType> result(dstExec, size_);
    std::visit(detail::deepCopyVisitor(size_, data_, result.data()), exec_, dstExec);

    return result;
}

template<typename ValueType>
void Vector<ValueType>::operator=(const ValueType& rhs)
{
    fill(*this, rhs);
}

template<typename ValueType>
void Vector<ValueType>::operator=(const Vector<ValueType>& rhs)
{
    NF_ASSERT(exec_ == rhs.exec_, "Executors are not the same");
    if (this->size() != rhs.size())
    {
        this->resize(rhs.size());
    }
    setContainer(*this, rhs.view());
}

template<typename ValueType>
Vector<ValueType>& Vector<ValueType>::operator=(Vector<ValueType>&& rhs) noexcept
{
    if (this != &rhs)
    {
        NF_ASSERT(exec_ == rhs.exec_, "Executors are not the same");
        // No fence before free: stream-ordered, same reasoning as the destructor.
        if (data_ != nullptr)
        {
            std::visit([this](const auto& exec) { exec.free(data_); }, exec_);
        }

        data_ = rhs.data_;
        size_ = rhs.size_;
        // exec_ is const — cannot be reassigned; both sides must share the same executor

        rhs.data_ = nullptr;
        rhs.size_ = 0;
    }
    return *this;
}

template<typename ValueType>
Vector<ValueType>& Vector<ValueType>::operator+=(const Vector<ValueType>& rhs)
{
    validateOtherVector(rhs);
    add(*this, rhs);
    return *this;
}

template<typename ValueType>
Vector<ValueType>& Vector<ValueType>::operator-=(const Vector<ValueType>& rhs)
{
    validateOtherVector(rhs);
    sub(*this, rhs);
    return *this;
}

template<typename ValueType>
Vector<ValueType> Vector<ValueType>::operator*(const Vector<ValueType>& rhs)
    requires requires(ValueType a, ValueType b) { a* b; }
{
    validateOtherVector(rhs);
    Vector<ValueType> result(exec_, size_);
    result = *this;
    mul(result, rhs);
    return result;
}

template<typename ValueType>
Vector<ValueType> Vector<ValueType>::operator*(const scalar rhs)
    requires requires(ValueType a, scalar b) { a* b; }
{
    Vector<ValueType> result(exec_, size_);
    result = *this;
    scalarMul(result, rhs);
    return result;
}

template<typename ValueType>
Vector<ValueType>& Vector<ValueType>::operator*=(const Vector<ValueType>& rhs)
    requires requires(ValueType a, ValueType b) { a *= b; }
{
    validateOtherVector(rhs);
    Vector<ValueType>& result = *this;
    mul(result, rhs);
    return result;
}

template<typename ValueType>
Vector<ValueType>& Vector<ValueType>::operator*=(const scalar rhs)
    requires requires(ValueType a, scalar b) { a *= b; }
{
    Vector<ValueType>& result = *this;
    scalarMul(result, rhs);
    return result;
}

template<typename ValueType>
void Vector<ValueType>::resize(const sizeType size)
{
    void* ptr = nullptr;
    if (!empty())
    {
        // No fence before realloc: stream-ordered, same reasoning as the destructor.
        std::visit(
            [this, &ptr, size](const auto& exec)
            { ptr = exec.template realloc<ValueType>(this->data_, size); },
            exec_
        );
    }
    else
    {
        std::visit(
            [&ptr, size](const auto& exec) { ptr = exec.template alloc<ValueType>(size); }, exec_
        );
    }
    data_ = static_cast<ValueType*>(ptr);
    size_ = size;
}

template<typename ValueType>
void Vector<ValueType>::validateOtherVector(const Vector<ValueType>& rhs) const
{
    NF_DEBUG_ASSERT(size() == rhs.size(), "Vectors are not the same size.");
    NF_DEBUG_ASSERT(exec() == rhs.exec(), "Executors are not the same.");
}

template<typename ValueType>
[[nodiscard]] Vector<ValueType> operator+(Vector<ValueType> lhs, const Vector<ValueType>& rhs)
{
    lhs += rhs;
    return lhs;
}

template<typename ValueType>
[[nodiscard]] Vector<ValueType> operator-(Vector<ValueType> lhs, const Vector<ValueType>& rhs)
{
    lhs -= rhs;
    return lhs;
}

#define NN_VECTOR_CLASS_INSTANTIATION(Type) template class Vector<Type>

NN_FOR_ALL_VALUE_TYPES(NN_VECTOR_CLASS_INSTANTIATION);
NN_FOR_ALL_INTEGER_TYPES(NN_VECTOR_CLASS_INSTANTIATION);

// operator instantiation
#define NN_VECTOR_OPERATOR_INSTANTIATION(Type)                                                     \
    /* free function opperators with additional requirements  */                                   \
    template Vector<Type> operator+(Vector<Type> lhs, const Vector<Type>& rhs);                    \
    template Vector<Type> operator-(Vector<Type> lhs, const Vector<Type>& rhs)

NN_FOR_ALL_VALUE_TYPES(NN_VECTOR_OPERATOR_INSTANTIATION);
NN_FOR_ALL_INTEGER_TYPES(NN_VECTOR_OPERATOR_INSTANTIATION);

} // namespace NeoN
