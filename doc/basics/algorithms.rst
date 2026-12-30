.. _algorithms:

Parallel Algorithms
===================

Parallel algorithms are a basic building block for implementing advanced kernels.
To simplify the implementation of the advanced kernels we provide a set of standard algorithms.
These can be found in the following files:

- ``include/NeoN/core/parallelAlgorithms.hpp``
- ``test/core/parallelAlgorithms.cpp``

Currently, the following algorithms are provided:

- ``parallelFor``
- ``parallelReduce``

The following code block shows the implementation of a parallelFor for fields

.. code-block:: cpp

    template<typename Executor, typename ValueType, parallelForVectorKernel<ValueType> Kernel>
    void parallelFor([[maybe_unused]] const Executor& exec, Vector<ValueType>& field, Kernel kernel)
    {
        auto view = field.view();
        if constexpr (std::is_same<std::remove_reference_t<Executor>, SerialExecutor>::value)
        {
            for (NeoN::sizeType i = 0; i < field.size(); i++)
            {
                view[i] = kernel(i);
            }
        }
        else
        {
            using runOn = typename Executor::exec;
            Kokkos::parallel_for(
                "parallelFor",
                Kokkos::RangePolicy<runOn>(0, field.size()),
                NEON_LAMBDA(const localIdx i) { view[i] = kernel(i); }
            );
        }
    }


based on the Executor type a kernel function is either run directly within a for loop or dispatched to ``Kokkos::parallel_for`` for all non ``SerialExecutors``.
The executor type determines the ``Kokkos::RangePolicy<runOn>`` and thus dispatches to GPUs if a ``GPUExecutor`` was used.
Additionally, we name the kernel as ``"parallelFor"`` to improve visibility in profiling tools like nsys.
Finally, a ``NEON_LAMBDA`` is dispatched assigning the result of the given kernel function to the view of the field.
Here the view holds data pointers to the device data and defines the begin and end pointer of the data.
Several overloads of the ``parallelFor`` functions exists to simplify running parallelFor on fields and views with and without an explicitly defined data range.

Inside a kernel, use the functions from ``NeoN/core/deviceFunctions.hpp`` instead of their ``Kokkos::`` counterparts, e.g. ``NeoN::min``, ``NeoN::abs``, ``NeoN::sqrt`` or the reducers ``NeoN::Sum`` and ``NeoN::Max``; for concurrent updates of the same element use ``atomicOps``, see below.
For now they are aliases of the Kokkos functions; keeping kernels free of ``Kokkos::`` lets NeoN replace them later without touching the call sites.


If several iterations of a kernel update the same element, for example faces that add to their cells, mark each such update with the ``atomicOps`` object from ``include/NeoN/core/atomicOps.hpp``:

.. code-block:: cpp

    const auto atomic = atomicOps(exec);
    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx i) {
            atomic(res[owners[i]]) += flux[i];
            atomic(res[neighbors[i]]) -= flux[i];
        }
    );

``atomic(x)`` offers ``+=``, ``-=``, ``max`` and ``min`` (per component for ``Vec3`` and ``Tensor``). The updates are atomic on the GPU and on several CPU threads, and plain on the ``SerialExecutor``.

To learn more on how to use the algorithms it is recommended to check the corresponding `unit test <https://github.com/exasim-project/NeoN/blob/main/test/core/parallelAlgorithms.cpp>`_.

Further details :doxy:`parallelFor <parallelAlgorithms_8hpp_source.html>`.

Currently, the following free functions are implemented:

.. toctree::
   :maxdepth: 1

   ./freeFunctions/fill.rst
   ./freeFunctions/map.rst
   ./freeFunctions/setVector.rst
