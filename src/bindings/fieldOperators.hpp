// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>

#include <stdexcept>
#include <string>
#include <type_traits>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"

namespace NeoN::bindings
{

// Guard every field-field operation. The kernels iterate over the LEFT operand's size and index
// the right one directly, so mismatched operands would read out of bounds on the device instead
// of raising in Python. Mesh identity is the real precondition (element i must mean the same cell
// or face in both fields); executor and vector sizes are checked too so a mismatch reports the
// specific cause. std::invalid_argument surfaces as a Python ValueError through nanobind.
template<typename FieldA, typename FieldB>
void requireCompatible(const FieldA& a, const FieldB& b, const char* op)
{
    if (&a.mesh() != &b.mesh())
    {
        throw std::invalid_argument(std::string(op) + ": operands must live on the same mesh");
    }
    if (a.exec() != b.exec())
    {
        throw std::invalid_argument(std::string(op) + ": operands must live on the same executor");
    }
    if (a.internalVector().size() != b.internalVector().size()
        || a.boundaryData().value().size() != b.boundaryData().value().size())
    {
        throw std::invalid_argument(
            std::string(op) + ": operands must have matching internal and boundary sizes"
        );
    }
}

// A pointwise result's ghost cells hold the neighbour values only if those of every input do.
template<typename Result, typename Input>
void keepGhostsIfExchanged(Result& result, const Input& input)
{
    result.boundaryData().markGhostsExchanged(
        result.boundaryData().ghostsExchanged() && input.boundaryData().ghostsExchanged()
    );
}

// A copy's ghost cells hold the neighbour values exactly when the source's do.
template<typename Field>
void copyGhostsExchanged(Field& target, const Field& source)
{
    target.boundaryData().markGhostsExchanged(source.boundaryData().ghostsExchanged());
}

// Plain functions with internal linkage, not binding lambdas or templates: NEON_LAMBDA expands to
// an extended __device__ lambda under CUDA, which nvcc forbids inside another lambda, and a
// template instantiated from a binding lambda left the lambda's host wrapper null (segfault).
namespace
{
#define NEON_BINDINGS_SCALE_KERNEL(NAME, ValueType, OP)                                            \
    void NAME(Vector<ValueType>& r, const Vector<scalar>& coeff, std::string label)                \
    {                                                                                              \
        auto [rv, cv] = views(r, coeff);                                                           \
        parallelFor(                                                                               \
            r.exec(),                                                                              \
            {0, r.size()},                                                                         \
            NEON_LAMBDA(const localIdx i) { rv[i] = rv[i] OP cv[i]; },                             \
            std::move(label)                                                                       \
        );                                                                                         \
    }
NEON_BINDINGS_SCALE_KERNEL(scaleByVector, scalar, *)
NEON_BINDINGS_SCALE_KERNEL(scaleByVector, Vec3, *)
NEON_BINDINGS_SCALE_KERNEL(divideByVector, scalar, /)
NEON_BINDINGS_SCALE_KERNEL(divideByVector, Vec3, /)
#undef NEON_BINDINGS_SCALE_KERNEL
}

// Only `field[:] = value` is supported: a partial slice would leave the boundary values
// undefined relative to the internal ones.
inline void requireFullSlice(nanobind::handle key)
{
    if (!nanobind::isinstance<nanobind::slice>(key) || !key.attr("start").is_none()
        || !key.attr("stop").is_none() || !key.attr("step").is_none())
    {
        throw nanobind::index_error("fields only support full-slice assignment: field[:] = value");
    }
}

// In-place arithmetic and `[:]` assignment, shared by the volume and surface field classes.
// Every operation updates internal AND boundary values (like `assign`), and returns the same
// Python object (rv_policy::none), so `f += g` never rebinds `f` to a new field. Call it after
// the field class is registered.
template<typename Field, typename ScalarField, typename ValueType>
void bindInPlaceOperators()
{
    namespace nb = nanobind;
    using namespace nb::literals;

    auto cls = nb::borrow<nb::class_<Field>>(nb::type<Field>());

    cls.def(
           "__iadd__",
           [](Field& self, const Field& other) -> Field&
           {
               requireCompatible(self, other, "field += field");
               self.internalVector() += other.internalVector();
               self.boundaryData().value() += other.boundaryData().value();
               keepGhostsIfExchanged(self, other);
               return self;
           },
           nb::is_operator(),
           nb::rv_policy::none
    )
        .def(
            "__iadd__",
            [](Field& self, ValueType value) -> Field&
            {
                NeoN::add(self.internalVector(), value);
                NeoN::add(self.boundaryData().value(), value);
                return self;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__isub__",
            [](Field& self, const Field& other) -> Field&
            {
                requireCompatible(self, other, "field -= field");
                self.internalVector() -= other.internalVector();
                self.boundaryData().value() -= other.boundaryData().value();
                keepGhostsIfExchanged(self, other);
                return self;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__isub__",
            [](Field& self, ValueType value) -> Field&
            {
                NeoN::sub(self.internalVector(), value);
                NeoN::sub(self.boundaryData().value(), value);
                return self;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__imul__",
            [](Field& self, const ScalarField& other) -> Field&
            {
                requireCompatible(self, other, "field *= field");
                scaleByVector(self.internalVector(), other.internalVector(), "fieldIMul");
                scaleByVector(
                    self.boundaryData().value(), other.boundaryData().value(), "fieldIMul::b"
                );
                keepGhostsIfExchanged(self, other);
                return self;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__imul__",
            [](Field& self, scalar s) -> Field&
            {
                self.internalVector() *= s;
                self.boundaryData().value() *= s;
                return self;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__itruediv__",
            [](Field& self, const ScalarField& other) -> Field&
            {
                requireCompatible(self, other, "field /= field");
                divideByVector(self.internalVector(), other.internalVector(), "fieldIDiv");
                divideByVector(
                    self.boundaryData().value(), other.boundaryData().value(), "fieldIDiv::b"
                );
                keepGhostsIfExchanged(self, other);
                return self;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__itruediv__",
            [](Field& self, scalar s) -> Field&
            {
                const scalar inv = scalar(1.0) / s;
                self.internalVector() *= inv;
                self.boundaryData().value() *= inv;
                return self;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__setitem__",
            [](Field& self, nb::handle key, const Field& other)
            {
                requireFullSlice(key);
                requireCompatible(self, other, "field[:] = field");
                self.internalVector() = other.internalVector();
                self.boundaryData().value() = other.boundaryData().value();
                copyGhostsExchanged(self, other);
            },
            "key"_a,
            "other"_a,
            "Deep-copy internal + boundary values from another field (same as assign)"
        )
        .def(
            "__setitem__",
            [](Field& self, nb::handle key, ValueType value)
            {
                requireFullSlice(key);
                self.internalVector() = value;
                self.boundaryData().value() = value;
            },
            "key"_a,
            "value"_a,
            "Fill internal + boundary values with a constant"
        );
    if constexpr (std::is_same_v<ValueType, Vec3>)
    {
        // `U[:] = 0.0`: a float fills every component; Vec3 has no implicit conversion from it.
        cls.def(
            "__setitem__",
            [](Field& self, nb::handle key, scalar value)
            {
                requireFullSlice(key);
                self.internalVector() = Vec3(value);
                self.boundaryData().value() = Vec3(value);
            },
            "key"_a,
            "value"_a,
            "Fill every component of the internal + boundary values with a constant"
        );
    }
}

} // namespace NeoN::bindings
