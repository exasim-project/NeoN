// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "bindings.hpp"
#include "fieldOperators.hpp"
#include "patchField.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{

namespace
{
namespace fvcc = NeoN::finiteVolume::cellCentred;

// The values of one boundary patch, owned on the field's executor. Arithmetic returns new
// patch fields; writing back goes through ``field.boundary_field[patch] = ...``.
template<typename ValueType>
struct PatchField
{
    Vector<ValueType> values;
};

// A handle on a field's boundary, indexed by patch name or index.
template<typename ValueType>
struct BoundaryField
{
    fvcc::VolumeField<ValueType>* field;
};

std::pair<localIdx, localIdx> patchRange(const UnstructuredMesh& mesh, localIdx patchID)
{
    const auto& offset = mesh.boundaryMesh().offset();
    if (patchID < 0 || static_cast<std::size_t>(patchID) + 1 >= offset.size())
    {
        throw std::invalid_argument("patch id out of range");
    }
    return {
        offset[static_cast<std::size_t>(patchID)], offset[static_cast<std::size_t>(patchID) + 1]
    };
}

// Plain functions, not templates or binding lambdas: see fieldOperators.hpp.
#define NEON_BINDINGS_PATCH_KERNELS(ValueType)                                                     \
    void copyRange(                                                                                \
        const Vector<ValueType>& in, std::pair<localIdx, localIdx> range, Vector<ValueType>& out   \
    )                                                                                              \
    {                                                                                              \
        auto [inV, outV] = views(in, out);                                                         \
        const localIdx start = range.first;                                                        \
        parallelFor(                                                                               \
            out.exec(),                                                                            \
            {0, out.size()},                                                                       \
            NEON_LAMBDA(const localIdx i) { outV[i] = inV[start + i]; },                           \
            "patchField::copyRange"                                                                \
        );                                                                                         \
    }                                                                                              \
                                                                                                   \
    void forceRange(                                                                               \
        BoundaryData<ValueType>& bd,                                                               \
        std::pair<localIdx, localIdx> range,                                                       \
        const Vector<ValueType>& values                                                            \
    )                                                                                              \
    {                                                                                              \
        auto [refGrad, value, valueFraction, refValue] =                                           \
            views(bd.refGrad(), bd.value(), bd.valueFraction(), bd.refValue());                    \
        auto patchValues = values.view();                                                          \
        const localIdx start = range.first;                                                        \
        parallelFor(                                                                               \
            values.exec(),                                                                         \
            range,                                                                                 \
            NEON_LAMBDA(const localIdx i) {                                                        \
                refValue[i] = patchValues[i - start];                                              \
                value[i] = patchValues[i - start];                                                 \
                valueFraction[i] = 1.0;                                                            \
                refGrad[i] = ValueType {};                                                         \
            },                                                                                     \
            "forcePatchValues"                                                                     \
        );                                                                                         \
    }
NEON_BINDINGS_PATCH_KERNELS(scalar)
NEON_BINDINGS_PATCH_KERNELS(Vec3)
#undef NEON_BINDINGS_PATCH_KERNELS

void rdivScalarVector(Vector<scalar>& r, scalar s)
{
    auto rv = r.view();
    parallelFor(
        r.exec(),
        {0, r.size()},
        NEON_LAMBDA(const localIdx i) { rv[i] = s / rv[i]; },
        "patchField::rdivScalar"
    );
}

template<typename ValueType>
void forceCheckedPatchValues(
    fvcc::VolumeField<ValueType>& field, localIdx patchID, const Vector<ValueType>& values
)
{
    const auto range = patchRange(field.mesh(), patchID);
    if (values.size() != static_cast<sizeType>(range.second - range.first))
    {
        throw std::invalid_argument(
            std::to_string(values.size()) + " values but patch " + std::to_string(patchID) + " has "
            + std::to_string(range.second - range.first) + " faces"
        );
    }
    forceRange(field.boundaryData(), range, values);
}

template<typename A, typename B>
void requireSameSize(const PatchField<A>& a, const PatchField<B>& b, const char* op)
{
    if (a.values.exec() != b.values.exec())
    {
        throw std::invalid_argument(std::string(op) + ": operands must live on the same executor");
    }
    if (a.values.size() != b.values.size())
    {
        throw std::invalid_argument(
            std::string(op) + ": operands have " + std::to_string(a.values.size()) + " and "
            + std::to_string(b.values.size()) + " faces"
        );
    }
}

localIdx patchIndex(const BoundaryMesh& boundary, nb::handle key)
{
    if (nb::isinstance<nb::str>(key))
    {
        const auto name = nb::cast<std::string>(key);
        const auto& names = boundary.patchNames();
        const auto it = std::find(names.begin(), names.end(), name);
        if (it == names.end())
        {
            throw nb::key_error(("unknown patch '" + name + "'").c_str());
        }
        return static_cast<localIdx>(it - names.begin());
    }
    const auto index = nb::cast<localIdx>(key);
    if (index < 0 || static_cast<sizeType>(index) >= boundary.nBoundaries())
    {
        throw nb::index_error(("patch index " + std::to_string(index) + " out of range").c_str());
    }
    return index;
}

template<typename ValueType>
PatchField<ValueType> getPatch(const fvcc::VolumeField<ValueType>& field, nb::handle key)
{
    const auto range = patchRange(field.mesh(), patchIndex(field.mesh().boundaryMesh(), key));
    Vector<ValueType> values(field.exec(), static_cast<sizeType>(range.second - range.first));
    copyRange(field.boundaryData().value(), range, values);
    return {std::move(values)};
}

// Host component layout: Vec3 is three contiguous scalars, so a patch maps to (n,) or (n, 3).
template<typename ValueType>
constexpr std::size_t components = std::is_same_v<ValueType, Vec3> ? 3 : 1;

template<typename ValueType>
nb::ndarray<nb::numpy, scalar> toNumpy(const PatchField<ValueType>& patch)
{
    const auto host = patch.values.copyToHost();
    const std::size_t n = host.size();
    auto* data = new scalar[n * components<ValueType>];
    const auto* source = reinterpret_cast<const scalar*>(host.data());
    std::copy(source, source + n * components<ValueType>, data);
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<scalar*>(p); });
    if constexpr (components<ValueType> == 1)
    {
        return nb::ndarray<nb::numpy, scalar>(data, {n}, owner);
    }
    else
    {
        return nb::ndarray<nb::numpy, scalar>(data, {n, components<ValueType>}, owner);
    }
}

template<typename ValueType>
PatchField<ValueType> copied(const PatchField<ValueType>& a)
{
    return {Vector<ValueType>(a.values.exec(), a.values)};
}

template<typename ValueType>
void bindPatchField(nb::module_& m, const char* name)
{
    using Patch = PatchField<ValueType>;
    using ScalarPatch = PatchField<scalar>;

    auto cls = nb::class_<Patch>(m, name, "The values of one boundary patch, on the device");
    cls.def("__len__", [](const Patch& a) { return a.values.size(); })
        .def(
            "__array__",
            [](const Patch& a, nb::handle, nb::handle) { return toNumpy(a); },
            "dtype"_a = nb::none(),
            "copy"_a = nb::none(),
            "Copy the patch values to a host NumPy array"
        )
        .def(
            "__add__",
            [](const Patch& a, const Patch& b)
            {
                requireSameSize(a, b, "patch + patch");
                Patch r = copied(a);
                r.values += b.values;
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__add__",
            [](const Patch& a, ValueType v)
            {
                Patch r = copied(a);
                NeoN::add(r.values, v);
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__radd__",
            [](const Patch& a, ValueType v)
            {
                Patch r = copied(a);
                NeoN::add(r.values, v);
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__sub__",
            [](const Patch& a, const Patch& b)
            {
                requireSameSize(a, b, "patch - patch");
                Patch r = copied(a);
                r.values -= b.values;
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__sub__",
            [](const Patch& a, ValueType v)
            {
                Patch r = copied(a);
                NeoN::sub(r.values, v);
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__rsub__",
            [](const Patch& a, ValueType v)
            {
                Patch r = copied(a);
                r.values *= scalar(-1.0);
                NeoN::add(r.values, v);
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__neg__",
            [](const Patch& a)
            {
                Patch r = copied(a);
                r.values *= scalar(-1.0);
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__mul__",
            [](const Patch& a, const ScalarPatch& b)
            {
                requireSameSize(a, b, "patch * patch");
                Patch r = copied(a);
                scaleByVector(r.values, b.values, "patchField::mul");
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__mul__",
            [](const Patch& a, scalar s)
            {
                Patch r = copied(a);
                r.values *= s;
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__rmul__",
            [](const Patch& a, scalar s)
            {
                Patch r = copied(a);
                r.values *= s;
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__truediv__",
            [](const Patch& a, const ScalarPatch& b)
            {
                requireSameSize(a, b, "patch / patch");
                Patch r = copied(a);
                divideByVector(r.values, b.values, "patchField::div");
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__truediv__",
            [](const Patch& a, scalar s)
            {
                Patch r = copied(a);
                r.values *= scalar(1.0) / s;
                return r;
            },
            nb::is_operator()
        )
        .def(
            "__iadd__",
            [](Patch& a, const Patch& b) -> Patch&
            {
                requireSameSize(a, b, "patch += patch");
                a.values += b.values;
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__iadd__",
            [](Patch& a, ValueType v) -> Patch&
            {
                NeoN::add(a.values, v);
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__isub__",
            [](Patch& a, const Patch& b) -> Patch&
            {
                requireSameSize(a, b, "patch -= patch");
                a.values -= b.values;
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__isub__",
            [](Patch& a, ValueType v) -> Patch&
            {
                NeoN::sub(a.values, v);
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__imul__",
            [](Patch& a, const ScalarPatch& b) -> Patch&
            {
                requireSameSize(a, b, "patch *= patch");
                scaleByVector(a.values, b.values, "patchField::imul");
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__imul__",
            [](Patch& a, scalar s) -> Patch&
            {
                a.values *= s;
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__itruediv__",
            [](Patch& a, const ScalarPatch& b) -> Patch&
            {
                requireSameSize(a, b, "patch /= patch");
                divideByVector(a.values, b.values, "patchField::idiv");
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__itruediv__",
            [](Patch& a, scalar s) -> Patch&
            {
                a.values *= scalar(1.0) / s;
                return a;
            },
            nb::is_operator(),
            nb::rv_policy::none
        );
    if constexpr (std::is_same_v<ValueType, scalar>)
    {
        cls.def(
            "__rtruediv__",
            [](const Patch& a, scalar s)
            {
                Patch r = copied(a);
                rdivScalarVector(r.values, s);
                return r;
            },
            nb::is_operator()
        );
    }
}

template<typename ValueType>
using HostValues = std::conditional_t<
    std::is_same_v<ValueType, Vec3>,
    nb::ndarray<const scalar, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>,
    nb::ndarray<const scalar, nb::ndim<1>, nb::c_contig, nb::device::cpu>>;

template<typename ValueType>
void bindBoundaryField(nb::module_& m, const char* name)
{
    using Field = fvcc::VolumeField<ValueType>;
    using Boundary = BoundaryField<ValueType>;

    nb::class_<Boundary>(
        m, name, "The boundary patches of a volume field, indexed by patch name or index"
    )
        .def(
            "__len__",
            [](const Boundary& b) { return b.field->mesh().boundaryMesh().nBoundaries(); }
        )
        .def(
            "__getitem__",
            [](const Boundary& b, nb::handle key) { return getPatch(*b.field, key); },
            "patch"_a,
            "Copy the patch's boundary values into a new patch field"
        )
        .def(
            "__setitem__",
            [](Boundary& b, nb::handle key, const PatchField<ValueType>& values) {
                forcePatchValues(
                    *b.field, patchIndex(b.field->mesh().boundaryMesh(), key), values.values
                );
            },
            "patch"_a,
            "values"_a,
            "Impose the patch's values (refValue, valueFraction = 1)"
        )
        .def(
            "__setitem__",
            [](Boundary& b, nb::handle key, ValueType value)
            {
                const auto patchID = patchIndex(b.field->mesh().boundaryMesh(), key);
                const auto range = patchRange(b.field->mesh(), patchID);
                Vector<ValueType> values(
                    b.field->exec(), static_cast<sizeType>(range.second - range.first), value
                );
                forcePatchValues(*b.field, patchID, values);
            },
            "patch"_a,
            "value"_a,
            "Impose one value on every face of the patch"
        )
        .def(
            "__setitem__",
            [](Boundary& b, nb::handle key, HostValues<ValueType> host)
            {
                const auto n = static_cast<sizeType>(host.shape(0));
                Vector<ValueType> values(
                    b.field->exec(),
                    reinterpret_cast<const ValueType*>(host.data()),
                    n,
                    SerialExecutor()
                );
                forcePatchValues(*b.field, patchIndex(b.field->mesh().boundaryMesh(), key), values);
            },
            "patch"_a,
            "values"_a,
            "Impose host (NumPy) values on the patch"
        );

    auto fieldClass = nb::borrow<nb::class_<Field>>(nb::type<Field>());
    fieldClass.def_prop_ro(
        "boundary_field",
        [](Field& field) { return Boundary {&field}; },
        nb::keep_alive<0, 1>(),
        "The boundary patches, e.g. field.boundary_field[\"inlet\"] = 1.0"
    );
}
} // namespace

void forcePatchValues(
    fvcc::VolumeField<scalar>& field, localIdx patchID, const Vector<scalar>& values
)
{
    forceCheckedPatchValues(field, patchID, values);
}

void forcePatchValues(fvcc::VolumeField<Vec3>& field, localIdx patchID, const Vector<Vec3>& values)
{
    forceCheckedPatchValues(field, patchID, values);
}

void registerPatchField(nb::module_& m)
{
    bindPatchField<scalar>(m, "ScalarPatchField");
    bindPatchField<Vec3>(m, "VectorPatchField");
    bindBoundaryField<scalar>(m, "ScalarVolumeBoundaryField");
    bindBoundaryField<Vec3>(m, "VectorVolumeBoundaryField");
}

} // namespace NeoN::bindings
