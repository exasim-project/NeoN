// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <type_traits>

#include <nanobind/nanobind.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/ndarray.h>

#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorTypeDefs.hpp"
#include "NeoN/fields/ownedVector.hpp"
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{

// Helper function to check if executor is CPU-compatible (Serial or CPU)
bool onHost(const NeoN::Executor& exec)
{
    return std::holds_alternative<NeoN::SerialExecutor>(exec)
        || std::holds_alternative<NeoN::CPUExecutor>(exec);
}

// Trait to map NeoN types to their primitive components and shape
template<typename T>
struct VectorTraits
{
    using ComponentType = T;
    static constexpr sizeType components = 1;
};

template<>
struct VectorTraits<NeoN::Vec3>
{
    using ComponentType = NeoN::scalar;
    static constexpr sizeType components = 3;
};

template<>
struct VectorTraits<NeoN::scalar>
{
    using ComponentType = NeoN::scalar;
    static constexpr sizeType components = 1;
};

template<>
struct VectorTraits<NeoN::label>
{
    using ComponentType = NeoN::label;
    static constexpr sizeType components = 1;
};

// Tensor stores its 9 components as a contiguous scalar[9] (row major), so a
// Vector<Tensor> maps to an (n, 9) numpy view exactly as Vec3 maps to (n, 3).
template<>
struct VectorTraits<NeoN::Tensor>
{
    using ComponentType = NeoN::scalar;
    static constexpr sizeType components = 9;
};


template<typename T>
nb::class_<NeoN::Vector<T>>
declare_vector(nb::module_& m, const std::string& name, const std::string& doc = "")
{
    auto vector_class =
        nb::class_<NeoN::Vector<T>>(m, name.c_str(), doc.c_str())
            .def(
                nb::init<const NeoN::Executor&, NeoN::localIdx>(),
                "exec"_a,
                "size"_a,
                "Create an uninitialized vector of given size on an executor"
            )
            .def(
                nb::init<const NeoN::Executor&, NeoN::localIdx, T>(),
                "exec"_a,
                "size"_a,
                "value"_a,
                "Create a vector with uniform value"
            )
            .def(
                nb::init<const NeoN::Executor&, std::vector<T>>(),
                "exec"_a,
                "values"_a,
                "Create a vector from a Python list"
            )
            .def("size", &NeoN::Vector<T>::size, "Get the size of the vector")
            .def("empty", &NeoN::Vector<T>::empty, "Check if the vector is empty")
            .def("__len__", &NeoN::Vector<T>::size, "Get the size (for Python len())")
            .def("exec", &NeoN::Vector<T>::exec, "Get the executor associated with this vector")
            .def(
                "copy_to_host",
                static_cast<NeoN::Vector<T> (NeoN::Vector<T>::*)() const>(
                    &NeoN::Vector<T>::copyToHost
                ),
                "Copy the vector data to host (CPU) and return as new vector"
            )
            .def("resize", &NeoN::Vector<T>::resize, "size"_a, "Resize the vector to a new size")
            .def(
                "__repr__",
                [name](NeoN::Vector<T>& self)
                { return "<" + name + " size=" + std::to_string(self.size()) + ">"; }
            )
            .def(
                "__str__",
                [name](NeoN::Vector<T>& self)
                { return name + "(size=" + std::to_string(self.size()) + ")"; }
            )
            .def(
                "__array__",
                [](NeoN::Vector<T>& self)
                {
                    if (!onHost(self.exec()))
                    {
                        throw std::runtime_error("numpy_array() only works for CPU vectors. "
                                                 "For GPU vectors, use copy_to_host() first.");
                    }

                    using Traits = VectorTraits<T>;
                    using ComponentType = typename Traits::ComponentType;

                    std::vector<sizeType> shape;
                    shape.push_back(self.size());
                    if constexpr (Traits::components > 1)
                    {
                        shape.push_back(Traits::components);
                    }

                    return nb::ndarray<ComponentType, nb::numpy, nb::c_contig>(
                        self.data(),
                        shape.size(), // number of dimensions
                        shape.data()  // shape array
                    );
                },
                nb::rv_policy::reference_internal,
                "Get numpy array interface (CPU vectors only)"
            );


    return vector_class;
}

template<typename T>
void declareOwnedVector(nb::module_& m, const std::string& name, const std::string& doc)
{
    using Owned = NeoN::OwnedVector<T>;
    nb::class_<Owned>(m, name.c_str(), doc.c_str())
        .def(
            "size", [](const Owned& self) { return self.nOwned; }, "The number of owned cells"
        )
        .def(
            "__len__", [](const Owned& self) { return self.nOwned; }, "The number of owned cells"
        )
        .def(
            "exec", [](const Owned& self) { return self.vector->exec(); }, "The executor"
        )
        .def("copy", &Owned::copy, "A new vector with the owned values, on the field's executor")
        .def(
            "copy_to_host",
            [](const Owned& self) { return self.copy().copyToHost(); },
            "A new host vector with the owned values"
        )
        .def(
            "__repr__",
            [name](const Owned& self)
            { return "<" + name + " size=" + std::to_string(self.nOwned) + ">"; }
        )
        .def(
            "__array__",
            [](Owned& self)
            {
                if (!onHost(self.vector->exec()))
                {
                    throw std::runtime_error("numpy_array() only works for CPU vectors. "
                                             "For GPU vectors, use copy_to_host() first.");
                }
                // a writable view: an edit of the owned cells leaves the ghost cells behind
                self.markGhostsStale();
                using Traits = VectorTraits<T>;
                using ComponentType = typename Traits::ComponentType;
                std::vector<sizeType> shape {static_cast<sizeType>(self.nOwned)};
                if constexpr (Traits::components > 1)
                {
                    shape.push_back(Traits::components);
                }
                return nb::ndarray<ComponentType, nb::numpy, nb::c_contig>(
                    reinterpret_cast<ComponentType*>(self.vector->data()),
                    shape.size(),
                    shape.data()
                );
            },
            nb::rv_policy::reference_internal,
            "The owned values as a writable numpy array (CPU vectors only); clears the field's "
            "ghosts_exchanged() until correct_boundary_conditions(). For reading use "
            "copy_to_host()"
        );
}

void registerVectors(nb::module_& m)
{
    // Vector T
    // execution spaces (CPU, GPU). It's similar to std::vector but with support
    // for heterogeneous computing via executors.

    // Vector<scalar> - for scalar fields
    declare_vector<NeoN::scalar>(
        m, "ScalarVector", "A vector of scalar values with executor support"
    );

    // Vector<Vec3> - for vector fields
    declare_vector<NeoN::Vec3>(m, "VectorVector", "A vector of Vec3 values with executor support");

    // Vector<label> - for integer indices
    declare_vector<NeoN::label>(
        m, "LabelVector", "A vector of label (integer) values with executor support"
    );

    if constexpr (!std::is_same_v<NeoN::localIdx, NeoN::label>)
    {
        declare_vector<NeoN::localIdx>(
            m, "LocalIdxVector", "A vector of localIdx values with executor support"
        );
    }

    // Vector<Tensor> - for tensor fields, e.g. the velocity gradient grad(U)
    declare_vector<NeoN::Tensor>(
        m, "TensorVector", "A vector of Tensor values with executor support"
    );

    // The owned cells of a volume field's internal vector, without its ghost cells
    declareOwnedVector<NeoN::scalar>(
        m, "ScalarOwnedVector", "The owned cells of a scalar volume field's internal vector"
    );
    declareOwnedVector<NeoN::Vec3>(
        m, "VectorOwnedVector", "The owned cells of a vector volume field's internal vector"
    );
    declareOwnedVector<NeoN::Tensor>(
        m, "TensorOwnedVector", "The owned cells of a tensor volume field's internal vector"
    );
}

} // namespace NeoN::bindings
