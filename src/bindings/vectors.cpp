// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <nanobind/nanobind.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/ndarray.h>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorTypeDefs.hpp"
#include "bindings.hpp"
#include "fullSlice.hpp"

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

// A host array with the shape np.asarray(vector) has: (n,) or (n, components)
template<typename T>
using HostArray = std::conditional_t<
    VectorTraits<T>::components == 1,
    nb::ndarray<
        const typename VectorTraits<T>::ComponentType,
        nb::ndim<1>,
        nb::c_contig,
        nb::device::cpu>,
    nb::ndarray<
        const typename VectorTraits<T>::ComponentType,
        nb::shape<-1, VectorTraits<T>::components>,
        nb::c_contig,
        nb::device::cpu>>;

// Copy into the memory self already has: NumPy views of a host vector stay valid.
template<typename T>
void copyInto(NeoN::Vector<T>& self, const T* data, sizeType size, const NeoN::Executor& from)
{
    if (size != self.size())
    {
        throw std::invalid_argument(
            "vector[:] = values: " + std::to_string(size) + " values but the vector has "
            + std::to_string(self.size())
        );
    }
    std::visit(NeoN::detail::deepCopyVisitor<T>(size, data, self.data()), from, self.exec());
}

// The C++ kernels index the right operand directly and check it in debug builds only.
template<typename A, typename B>
void requireMatching(const NeoN::Vector<A>& a, const NeoN::Vector<B>& b, const std::string& op)
{
    if (a.exec() != b.exec())
    {
        throw std::invalid_argument(op + ": both must live on the same executor");
    }
    if (a.size() != b.size())
    {
        throw std::invalid_argument(
            op + ": the sizes differ, " + std::to_string(a.size()) + " and "
            + std::to_string(b.size())
        );
    }
}

// The operators C++ Vector has. The in-place ones return the same Python object (rv_policy::none).
template<typename T>
void bindArithmetic(nb::class_<NeoN::Vector<T>>& cls)
{
    using Vec = NeoN::Vector<T>;
    // C++ would cut the factor of an integer vector, 2.5 to 2: take an integer only.
    using Factor = std::conditional_t<std::is_integral_v<T>, T, NeoN::scalar>;

    cls.def(
           "__add__",
           [](const Vec& a, const Vec& b)
           {
               requireMatching(a, b, "vector + vector");
               return a + b;
           },
           nb::is_operator()
    )
        .def(
            "__sub__",
            [](const Vec& a, const Vec& b)
            {
                requireMatching(a, b, "vector - vector");
                return a - b;
            },
            nb::is_operator()
        )
        .def(
            "__mul__",
            [](Vec& a, Factor s) { return a * static_cast<NeoN::scalar>(s); },
            nb::is_operator()
        )
        .def(
            "__rmul__",
            [](Vec& a, Factor s) { return a * static_cast<NeoN::scalar>(s); },
            nb::is_operator()
        )
        .def(
            "__iadd__",
            [](Vec& a, const Vec& b) -> Vec&
            {
                requireMatching(a, b, "vector += vector");
                return a += b;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__isub__",
            [](Vec& a, const Vec& b) -> Vec&
            {
                requireMatching(a, b, "vector -= vector");
                return a -= b;
            },
            nb::is_operator(),
            nb::rv_policy::none
        )
        .def(
            "__imul__",
            [](Vec& a, Factor s) -> Vec& { return a *= static_cast<NeoN::scalar>(s); },
            nb::is_operator(),
            nb::rv_policy::none
        );
    // not for Vec3: its product could mean dot, cross or component by component
    if constexpr (VectorTraits<T>::components == 1)
    {
        cls.def(
               "__mul__",
               [](Vec& a, const Vec& b)
               {
                   requireMatching(a, b, "vector * vector");
                   return a * b;
               },
               nb::is_operator()
        )
            .def(
                "__imul__",
                [](Vec& a, const Vec& b) -> Vec&
                {
                    requireMatching(a, b, "vector *= vector");
                    return a *= b;
                },
                nb::is_operator(),
                nb::rv_policy::none
            );
    }
}

// Kernels of the reductions. Named functors rather than NEON_LAMBDAs, since they are templates
// instantiated from binding lambdas, see fieldOperators.hpp.
template<typename T, typename Sum>
struct SumKernel
{
    NeoN::View<const T> values;

    NEON_INLINE_FUNCTION
    void operator()(const NeoN::localIdx i, Sum& sum) const { sum += values[i]; }
};

template<typename T>
struct WeightedSumKernel
{
    NeoN::View<const T> values;
    NeoN::View<const NeoN::scalar> weights;

    NEON_INLINE_FUNCTION
    void operator()(const NeoN::localIdx i, T& sum) const { sum += values[i] * weights[i]; }
};

// The largest (largest = true) or smallest element that is not nan. A functor with init and
// join rather than Kokkos::Max or Kokkos::Min: their start value is the largest finite number,
// so max() of a vector of only -inf gave -1.8e308. `found` stays false if every element is nan.
template<typename T, bool largest>
struct ExtremumKernel
{
    struct Result
    {
        T value;
        bool found;
    };
    using value_type = Result;

    NeoN::View<const T> values;

    NEON_INLINE_FUNCTION
    static bool better(const T a, const T b) { return largest ? a > b : a < b; }

    NEON_INLINE_FUNCTION
    void init(Result& result) const { result = Result {T {}, false}; }

    NEON_INLINE_FUNCTION
    void join(Result& dst, const Result& src) const
    {
        if (src.found && (!dst.found || better(src.value, dst.value))) dst = src;
    }

    NEON_INLINE_FUNCTION
    void operator()(const NeoN::localIdx i, Result& result) const
    {
        const T value = values[i];
        if (value != value) return; // nan
        if (!result.found || better(value, result.value)) result = Result {value, true};
    }
};

template<typename T>
void requireNotEmpty(const NeoN::Vector<T>& v, const std::string& op)
{
    if (v.empty())
    {
        throw std::invalid_argument(op + " of an empty vector");
    }
}

template<typename T, bool largest>
T extremum(const NeoN::Vector<T>& self, const std::string& op)
{
    requireNotEmpty(self, op);
    using Kernel = ExtremumKernel<T, largest>;
    typename Kernel::Result result {T {}, false};
    NeoN::parallelReduce(self.exec(), self.range(), Kernel {self.view()}, result);
    if constexpr (std::is_floating_point_v<T>)
    {
        if (!result.found) return std::numeric_limits<T>::quiet_NaN();
    }
    return result.value;
}

// Reductions on the executor of the vector; max and min only for numbers.
template<typename T>
void bindReductions(nb::class_<NeoN::Vector<T>>& cls)
{
    using Vec = NeoN::Vector<T>;
    // many labels can add up to more than a label holds
    using Sum = std::conditional_t<std::is_integral_v<T>, std::int64_t, T>;

    cls.def(
        "sum",
        [](const Vec& self)
        {
            Sum sum {};
            NeoN::parallelReduce(self.exec(), self.range(), SumKernel<T, Sum> {self.view()}, sum);
            return sum;
        },
        "The sum of all elements, 0 for an empty vector. In a parallel run this is the value of "
        "one MPI rank only"
    );
    if constexpr (!std::is_integral_v<T>)
    {
        cls.def(
            "sum",
            [](const Vec& self, const NeoN::Vector<NeoN::scalar>& weights)
            {
                requireMatching(self, weights, "vector.sum(weights)");
                T sum {};
                NeoN::parallelReduce(
                    self.exec(),
                    self.range(),
                    WeightedSumKernel<T> {self.view(), weights.view()},
                    sum
                );
                return sum;
            },
            "weights"_a,
            "The sum of element * weight, e.g. with mesh.cell_volumes as weights; 0 for an empty "
            "vector. In a parallel run this is the value of one MPI rank only"
        );
    }
    if constexpr (VectorTraits<T>::components == 1)
    {
        cls.def(
               "max",
               [](const Vec& self) { return extremum<T, true>(self, "max"); },
               "The largest element, ignoring nan; nan if every element is nan, ValueError for an "
               "empty vector. In a parallel run this is the value of one MPI rank only"
        )
            .def(
                "min",
                [](const Vec& self) { return extremum<T, false>(self, "min"); },
                "The smallest element, ignoring nan; nan if every element is nan, ValueError for "
                "an empty vector. In a parallel run this is the value of one MPI rank only"
            );
    }
}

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
                "__setitem__",
                [](NeoN::Vector<T>& self, nb::handle key, const NeoN::Vector<T>& other)
                {
                    requireFullSlice(key);
                    copyInto(self, other.data(), other.size(), other.exec());
                },
                "key"_a,
                "other"_a,
                "v[:] = other: copy the values of another vector, also from another executor, "
                "e.g. a host vector to the GPU"
            )
            .def(
                "__setitem__",
                [](NeoN::Vector<T>& self, nb::handle key, T value)
                {
                    requireFullSlice(key);
                    self = value;
                },
                "key"_a,
                "value"_a,
                "v[:] = value: one value for every element"
            )
            .def(
                "__setitem__",
                [](NeoN::Vector<T>& self, nb::handle key, HostArray<T> host)
                {
                    requireFullSlice(key);
                    copyInto(
                        self,
                        reinterpret_cast<const T*>(host.data()),
                        static_cast<sizeType>(host.shape(0)),
                        NeoN::SerialExecutor()
                    );
                },
                "key"_a,
                "values"_a,
                "v[:] = array: copy a host (NumPy) array, also to a vector on the GPU"
            )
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
    bindArithmetic(vector_class);
    bindReductions(vector_class);

    return vector_class;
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
}

} // namespace NeoN::bindings
