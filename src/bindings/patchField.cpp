// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <optional>
#include <type_traits>
#include <stdexcept>
#include <string>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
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

// One boundary patch of a field: a live view of the field's boundary values (from
// ``field.boundary_field[patch]``), or owned values (the result of patch arithmetic). Writing to
// a view forces the field's patch values (refValue, valueFraction = 1), so the
// field sees ``pf[:] = ...`` and ``pf += ...`` at once.
template<typename ValueType>
struct PatchField
{
    std::optional<Vector<ValueType>> owned;
    BoundaryData<ValueType>* boundary {nullptr};
    std::pair<localIdx, localIdx> range {0, 0};
    localIdx patchID {-1};
};

// A handle on a field's boundary, indexed by patch name or index.
template<typename Field>
struct BoundaryField
{
    Field* field;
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
sizeType patchSize(const PatchField<ValueType>& p)
{
    return p.owned ? p.owned->size() : static_cast<sizeType>(p.range.second - p.range.first);
}

template<typename ValueType>
const Executor& patchExec(const PatchField<ValueType>& p)
{
    return p.owned ? p.owned->exec() : p.boundary->value().exec();
}

// A fresh device copy of the patch's current values.
template<typename ValueType>
Vector<ValueType> valuesOf(const PatchField<ValueType>& p)
{
    if (p.owned)
    {
        return Vector<ValueType>(p.owned->exec(), *p.owned);
    }
    Vector<ValueType> values(patchExec(p), patchSize(p));
    copyRange(p.boundary->value(), p.range, values);
    return values;
}

template<typename ValueType>
PatchField<ValueType> owning(Vector<ValueType> values)
{
    return {std::move(values)};
}

template<typename ValueType>
void requireSize(const PatchField<ValueType>& p, const Vector<ValueType>& values)
{
    if (values.size() == patchSize(p))
    {
        return;
    }
    const std::string target =
        p.patchID < 0 ? std::string("the patch field") : "patch " + std::to_string(p.patchID);
    throw std::invalid_argument(
        std::to_string(values.size()) + " values but " + target + " has "
        + std::to_string(patchSize(p)) + " faces"
    );
}

// Write values into the patch: into the field (forced) for a view, else replace the owned values.
template<typename ValueType>
void store(PatchField<ValueType>& p, Vector<ValueType> values)
{
    if (values.exec() != patchExec(p))
    {
        throw std::invalid_argument("patch assignment: values must live on the patch's executor");
    }
    requireSize(p, values);
    if (p.owned)
    {
        p.owned = std::move(values);
        return;
    }
    forceRange(*p.boundary, p.range, values);
}

template<typename A, typename B>
void requireSameSize(const Vector<A>& a, const Vector<B>& b, const char* op)
{
    if (a.exec() != b.exec())
    {
        throw std::invalid_argument(std::string(op) + ": operands must live on the same executor");
    }
    if (a.size() != b.size())
    {
        throw std::invalid_argument(
            std::string(op) + ": operands have " + std::to_string(a.size()) + " and "
            + std::to_string(b.size()) + " faces"
        );
    }
}

template<typename ValueType>
void forceCheckedPatchValues(
    fvcc::VolumeField<ValueType>& field, localIdx patchID, const Vector<ValueType>& values
)
{
    PatchField<ValueType> view {
        std::nullopt, &field.boundaryData(), patchRange(field.mesh(), patchID), patchID
    };
    requireSize(view, values);
    forceRange(field.boundaryData(), view.range, values);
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

// The value type of a volume or surface field.
template<typename Field>
using FieldValue =
    typename std::remove_cvref_t<decltype(std::declval<Field&>().boundaryData().value()
    )>::VectorValueType;

template<typename Field>
PatchField<FieldValue<Field>> viewOf(Field& field, nb::handle key)
{
    using ValueType = FieldValue<Field>;
    const auto patchID = patchIndex(field.mesh().boundaryMesh(), key);
    return PatchField<ValueType> {
        std::nullopt, &field.boundaryData(), patchRange(field.mesh(), patchID), patchID
    };
}

// Host component layout: Vec3 is three contiguous scalars, so a patch maps to (n,) or (n, 3).
template<typename ValueType>
constexpr std::size_t components = std::is_same_v<ValueType, Vec3> ? 3 : 1;

template<typename ValueType>
nb::ndarray<nb::numpy, scalar> toNumpy(const PatchField<ValueType>& patch)
{
    const auto host = valuesOf(patch).copyToHost();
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
using HostValues = std::conditional_t<
    std::is_same_v<ValueType, Vec3>,
    nb::ndarray<const scalar, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>,
    nb::ndarray<const scalar, nb::ndim<1>, nb::c_contig, nb::device::cpu>>;

template<typename ValueType>
Vector<ValueType> fromHost(const Executor& exec, const HostValues<ValueType>& host)
{
    return Vector<ValueType>(
        exec,
        reinterpret_cast<const ValueType*>(host.data()),
        static_cast<sizeType>(host.shape(0)),
        SerialExecutor()
    );
}

// Bind ``name`` (a new patch field) and, if given, ``inPlaceName`` (this patch, written back
// through store) for one operand type; ``op`` applies the operation to a values vector.
template<typename Patch, typename Arg, typename Op>
void bindArithmetic(nb::class_<Patch>& cls, const char* name, const char* inPlaceName, Op op)
{
    cls.def(
        name,
        [op](const Patch& a, Arg b)
        {
            auto values = valuesOf(a);
            op(values, b);
            return owning(std::move(values));
        },
        nb::is_operator()
    );
    if (inPlaceName == nullptr)
    {
        return;
    }
    cls.def(
        inPlaceName,
        [op](Patch& a, Arg b) -> Patch&
        {
            auto values = valuesOf(a);
            op(values, b);
            store(a, std::move(values));
            return a;
        },
        nb::is_operator(),
        nb::rv_policy::none
    );
}

template<typename ValueType>
void bindPatchField(nb::module_& m, const char* name)
{
    using Patch = PatchField<ValueType>;
    using ScalarPatch = PatchField<scalar>;
    using Values = Vector<ValueType>;

    auto cls = nb::class_<Patch>(
        m,
        name,
        "One boundary patch, on the device: a live view of a field's patch, or the owned "
        "result of patch arithmetic"
    );
    cls.def("__len__", [](const Patch& a) { return patchSize(a); })
        .def(
            "__array__",
            [](const Patch& a, nb::handle, nb::handle) { return toNumpy(a); },
            "dtype"_a = nb::none(),
            "copy"_a = nb::none(),
            "Copy the patch values to a host NumPy array"
        )
        .def(
            "__neg__",
            [](const Patch& a)
            {
                auto values = valuesOf(a);
                values *= scalar(-1.0);
                return owning(std::move(values));
            },
            nb::is_operator()
        )
        .def(
            "__setitem__",
            [](Patch& a, nb::handle key, const Patch& other)
            {
                requireFullSlice(key);
                store(a, valuesOf(other));
            },
            "key"_a,
            "values"_a,
            "pf[:] = other: write another patch field's values (forced into the field for a view)"
        )
        .def(
            "__setitem__",
            [](Patch& a, nb::handle key, ValueType value)
            {
                requireFullSlice(key);
                store(a, Values(patchExec(a), patchSize(a), value));
            },
            "key"_a,
            "value"_a,
            "pf[:] = value: one value on every face"
        )
        .def(
            "__setitem__",
            [](Patch& a, nb::handle key, HostValues<ValueType> host)
            {
                requireFullSlice(key);
                store(a, fromHost<ValueType>(patchExec(a), host));
            },
            "key"_a,
            "values"_a,
            "pf[:] = array: host (NumPy) values"
        );

    bindArithmetic<Patch, const Patch&>(
        cls,
        "__add__",
        "__iadd__",
        [](Values& v, const Patch& b)
        {
            const auto other = valuesOf(b);
            requireSameSize(v, other, "patch + patch");
            v += other;
        }
    );
    bindArithmetic<Patch, ValueType>(
        cls, "__add__", "__iadd__", [](Values& v, ValueType s) { NeoN::add(v, s); }
    );
    bindArithmetic<Patch, ValueType>(
        cls, "__radd__", nullptr, [](Values& v, ValueType s) { NeoN::add(v, s); }
    );
    bindArithmetic<Patch, const Patch&>(
        cls,
        "__sub__",
        "__isub__",
        [](Values& v, const Patch& b)
        {
            const auto other = valuesOf(b);
            requireSameSize(v, other, "patch - patch");
            v -= other;
        }
    );
    bindArithmetic<Patch, ValueType>(
        cls, "__sub__", "__isub__", [](Values& v, ValueType s) { NeoN::sub(v, s); }
    );
    bindArithmetic<Patch, ValueType>(
        cls,
        "__rsub__",
        nullptr,
        [](Values& v, ValueType s)
        {
            v *= scalar(-1.0);
            NeoN::add(v, s);
        }
    );
    bindArithmetic<Patch, const ScalarPatch&>(
        cls,
        "__mul__",
        "__imul__",
        [](Values& v, const ScalarPatch& b)
        {
            const auto coeff = valuesOf(b);
            requireSameSize(v, coeff, "patch * patch");
            scaleByVector(v, coeff, "patchField::mul");
        }
    );
    bindArithmetic<Patch, scalar>(cls, "__mul__", "__imul__", [](Values& v, scalar s) { v *= s; });
    bindArithmetic<Patch, scalar>(cls, "__rmul__", nullptr, [](Values& v, scalar s) { v *= s; });
    bindArithmetic<Patch, const ScalarPatch&>(
        cls,
        "__truediv__",
        "__itruediv__",
        [](Values& v, const ScalarPatch& b)
        {
            const auto coeff = valuesOf(b);
            requireSameSize(v, coeff, "patch / patch");
            divideByVector(v, coeff, "patchField::div");
        }
    );
    bindArithmetic<Patch, scalar>(
        cls, "__truediv__", "__itruediv__", [](Values& v, scalar s) { v *= scalar(1.0) / s; }
    );
    if constexpr (std::is_same_v<ValueType, scalar>)
    {
        bindArithmetic<Patch, scalar>(
            cls, "__rtruediv__", nullptr, [](Values& v, scalar s) { rdivScalarVector(v, s); }
        );
        // scalar patch * Vec3 (value or patch) is a Vec3 patch
        const auto scaleVec3 = [](const Patch& a, const Vector<Vec3>& vectors)
        {
            const auto coeff = valuesOf(a);
            requireSameSize(vectors, coeff, "patch * patch");
            Vector<Vec3> result(vectors.exec(), vectors);
            scaleByVector(result, coeff, "patchField::mulVec3");
            return owning(std::move(result));
        };
        const auto scaleValue = [scaleVec3](const Patch& a, Vec3 value)
        { return scaleVec3(a, Vector<Vec3>(patchExec(a), patchSize(a), value)); };
        cls.def("__mul__", scaleValue, nb::is_operator())
            .def("__rmul__", scaleValue, nb::is_operator())
            .def(
                "__mul__",
                [scaleVec3](const Patch& a, const PatchField<Vec3>& b)
                { return scaleVec3(a, valuesOf(b)); },
                nb::is_operator()
            );
    }
}

template<typename Field>
void bindBoundaryField(nb::module_& m, const char* name)
{
    using Boundary = BoundaryField<Field>;
    using ValueType = FieldValue<Field>;

    nb::class_<Boundary>(m, name, "The boundary patches of a field, indexed by patch name or index")
        .def(
            "__len__",
            [](const Boundary& b) { return b.field->mesh().boundaryMesh().nBoundaries(); }
        )
        .def(
            "__getitem__",
            [](const Boundary& b, nb::handle key) { return viewOf(*b.field, key); },
            "patch"_a,
            nb::keep_alive<0, 1>(),
            "A live view of the patch's boundary values"
        )
        .def(
            "__setitem__",
            [](Boundary& b, nb::handle key, const PatchField<ValueType>& values)
            {
                auto view = viewOf(*b.field, key);
                store(view, valuesOf(values));
            },
            "patch"_a,
            "values"_a,
            "Impose the patch's values (refValue, valueFraction = 1)"
        )
        .def(
            "__setitem__",
            [](Boundary& b, nb::handle key, ValueType value)
            {
                auto view = viewOf(*b.field, key);
                store(view, Vector<ValueType>(patchExec(view), patchSize(view), value));
            },
            "patch"_a,
            "value"_a,
            "Impose one value on every face of the patch"
        )
        .def(
            "__setitem__",
            [](Boundary& b, nb::handle key, HostValues<ValueType> host)
            {
                auto view = viewOf(*b.field, key);
                store(view, fromHost<ValueType>(patchExec(view), host));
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
    bindBoundaryField<fvcc::VolumeField<scalar>>(m, "ScalarVolumeBoundaryField");
    bindBoundaryField<fvcc::VolumeField<Vec3>>(m, "VectorVolumeBoundaryField");
    bindBoundaryField<fvcc::SurfaceField<scalar>>(m, "ScalarSurfaceBoundaryField");
    bindBoundaryField<fvcc::SurfaceField<Vec3>>(m, "VectorSurfaceBoundaryField");
}

} // namespace NeoN::bindings
