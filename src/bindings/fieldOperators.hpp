// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "fullSlice.hpp"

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

// Field(exec, name, mesh, value), shared by the volume and surface field classes.
template<typename Field, typename Boundary, typename ValueType>
void bindUniformConstructor()
{
    namespace nb = nanobind;
    using namespace nb::literals;

    nb::borrow<nb::class_<Field>>(nb::type<Field>())
        .def(
            "__init__",
            [](Field& field,
               const Executor& exec,
               std::string name,
               const UnstructuredMesh& mesh,
               ValueType value)
            {
                auto bcs = finiteVolume::cellCentred::createCalculatedBCs<Boundary>(mesh);
                new (&field) Field(exec, std::move(name), mesh, bcs);
                field.internalVector() = value;
                field.boundaryData().value() = value;
            },
            // the field keeps a reference to the mesh
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "value"_a,
            "Create a field with calculated boundary conditions; value sets the internal and the "
            "boundary values"
        );
}

// repr, e.g. ScalarVolumeField("p", 4 cells, SerialExecutor); `elements` names what size() counts.
template<typename Field>
void bindRepr(const std::string& elements)
{
    namespace nb = nanobind;

    auto cls = nb::borrow<nb::class_<Field>>(nb::type<Field>());
    const auto className = nb::cast<std::string>(cls.attr("__name__"));
    cls.def(
        "__repr__",
        [className, elements](const Field& self)
        {
            return className + "(\"" + self.name + "\", " + std::to_string(self.size()) + " "
                 + elements + ", " + executorName(self.exec()) + ")";
        }
    );
}

// copy(field). The C++ copy constructor also copies the database key: old_time(copy) would then
// return the old-time field of the original, and rotate_old_times(copy) would overwrite it. So
// build a new field, which belongs to no database, and fill it.
template<typename Field>
Field copyField(const Field& other)
{
    Field copy(other.exec(), other.name, other.mesh(), other.boundaryConditions());
    copy.internalVector() = other.internalVector();
    // all boundary data, also the reference values and gradients of mixed conditions
    copy.boundaryData() = other.boundaryData();
    return copy;
}

template<typename Field>
void bindCopy(nanobind::module_& m)
{
    namespace nb = nanobind;
    using namespace nb::literals;

    m.def(
        "copy",
        &copyField<Field>,
        // the copy keeps a reference to the mesh
        nb::keep_alive<0, 1>(),
        "field"_a,
        "An independent copy of a field: values, boundary conditions and name. The copy belongs to "
        "no database, so it has no old-time field and cannot change that of the original"
    );
}

// s * a as a new field with calculated boundary conditions, shared by the volume and surface
// field classes. Not the copy constructor: it also copies the database key, see copyField.
template<typename Boundary, typename Field>
Field scaledField(const Field& a, scalar s)
{
    auto bcs = finiteVolume::cellCentred::createCalculatedBCs<Boundary>(a.mesh());
    Field r(a.exec(), "tmp", a.mesh(), bcs);
    r.internalVector() = a.internalVector();
    r.boundaryData().value() = a.boundaryData().value();
    r.internalVector() *= s;
    r.boundaryData().value() *= s;
    return r;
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
