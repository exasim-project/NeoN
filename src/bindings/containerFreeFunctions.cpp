// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/fields/ownedVector.hpp"
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{

// fill and equal of the owned values; a Vector converts to the handle with all its entries. The
// stub does not show that conversion, so the signature names both containers.
template<typename T>
void registerOwnedVectorFunctions(
    nb::module_& m, const std::string& containers, const std::string& value
)
{
    const std::string args = "(container: " + containers + ", value: " + value + ") -> ";
    const std::string fillSignature = "def fill" + args + "None";
    const std::string equalSignature = "def equal" + args + "bool";
    m.def(
        "fill",
        [](NeoN::OwnedVector<T>& cont, const T& value) { NeoN::fill(*cont.vector, value); },
        "container"_a,
        "value"_a,
        nb::sig(fillSignature.c_str()),
        "Fill a vector or the internal vector of a field with a uniform value; a uniform value is "
        "also the value of the ghost cells behind the owned cells, so they are filled too"
    );
    m.def(
        "equal",
        [](const NeoN::OwnedVector<T>& cont, const T& value)
        {
            auto owned = cont.copy();
            return NeoN::equal(owned, value);
        },
        "container"_a,
        "value"_a,
        nb::sig(equalSignature.c_str()),
        "Check if all values of a vector or all owned values of a field are equal to a value"
    );
}

void registerContainerFreeFunctions(nb::module_& m)
{
    registerOwnedVectorFunctions<NeoN::scalar>(m, "ScalarOwnedVector | ScalarVector", "float");
    registerOwnedVectorFunctions<NeoN::Vec3>(m, "VectorOwnedVector | VectorVector", "Vec3");

    m.def(
        "fill_range",
        [](NeoN::Vector<NeoN::scalar>& cont,
           NeoN::scalar value,
           NeoN::localIdx start,
           NeoN::localIdx end) {
            NeoN::fill(cont, value, {start, end});
        },
        "container"_a,
        "value"_a,
        "start"_a,
        "end"_a,
        "Fill a range of a ScalarVector with a uniform scalar value"
    );

    m.def(
        "fill_range",
        [](NeoN::Vector<NeoN::Vec3>& cont,
           const NeoN::Vec3& value,
           NeoN::localIdx start,
           NeoN::localIdx end) {
            NeoN::fill(cont, value, {start, end});
        },
        "container"_a,
        "value"_a,
        "start"_a,
        "end"_a,
        "Fill a range of a VectorVector with a uniform Vec3 value"
    );

    // fill for LabelVector
    m.def(
        "fill",
        [](NeoN::Vector<NeoN::label>& cont, NeoN::label value) { NeoN::fill(cont, value); },
        "container"_a,
        "value"_a,
        "Fill a LabelVector with a uniform label (integer) value"
    );

    m.def(
        "fill_range",
        [](NeoN::Vector<NeoN::label>& cont,
           NeoN::label value,
           NeoN::localIdx start,
           NeoN::localIdx end) {
            NeoN::fill(cont, value, {start, end});
        },
        "container"_a,
        "value"_a,
        "start"_a,
        "end"_a,
        "Fill a range of a LabelVector with a uniform label value"
    );

    // equal functions for ScalarVector
    m.def(
        "equal",
        [](const NeoN::Vector<NeoN::scalar>& cont1, const NeoN::Vector<NeoN::scalar>& cont2)
        { return NeoN::equal(cont1, cont2); },
        "container1"_a,
        "container2"_a,
        "Check if two ScalarVectors are element-wise equal"
    );

    // equal functions for VectorVector
    m.def(
        "equal",
        [](const NeoN::Vector<NeoN::Vec3>& cont1, const NeoN::Vector<NeoN::Vec3>& cont2)
        { return NeoN::equal(cont1, cont2); },
        "container1"_a,
        "container2"_a,
        "Check if two VectorVectors are element-wise equal"
    );

    // equal functions for LabelVector
    m.def(
        "equal",
        [](NeoN::Vector<NeoN::label>& cont, NeoN::label value) { return NeoN::equal(cont, value); },
        "container"_a,
        "value"_a,
        "Check if all elements in a LabelVector are equal to a value"
    );

    m.def(
        "equal",
        [](const NeoN::Vector<NeoN::label>& cont1, const NeoN::Vector<NeoN::label>& cont2)
        { return NeoN::equal(cont1, cont2); },
        "container1"_a,
        "container2"_a,
        "Check if two LabelVectors are element-wise equal"
    );
}

} // namespace NeoN::bindings
