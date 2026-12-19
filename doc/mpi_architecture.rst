.. mpi_architecture:

MPI Architecture
================

Background
----------

Virtually all large scientific and engineering codes are too large to be practically usable with a single 'computing unit'. Most problems are broken down into smaller parts and distributed across several 'computing units'. In many cases these 'computing elements' do not share the same memory addressing space, or distributed memory architecture. This introduces the need to communicate data and synchronize the solution procedure across these 'computing elements'. ``NeoN`` uses `MPI <https://en.wikipedia.org/wiki/Message_Passing_Interface>`_ to achieve this, with each 'computing unit' referred to as an ``MPI rank`` (``rank``). Note: for shared memory architecture (including GPU computing), see `Executor <https://exasim-project.com/NeoN/latest/basics/executor.html>`_. Two fundamental problems need to be solved:

1. How should the global computation be partitioned and distributed across ``ranks``?.
2. What data needs to be communicated between which ``ranks``?.

For scalable solutions, it's crucial to 'mask' communication costs. Data communication should occur in parallel with the main computation to avoid holding it up and to reduce overheads. Broadly this is achieved by non-blocking communication between ``ranks`` in conjunction with the minimization of the frequency and size of the communication. Since the communication architecture informs the partitioning, we will discuss this first.

Communication
-------------

MPI Wrapping
^^^^^^^^^^^^

The majority of ``MPI`` operators are brought into ``NeoN`` in the ``operators.hpp`` file. The purpose of this file is to wrap ``MPI`` functions such that they work more seamlessly with ``NeoN`` data types, and also to supply typical defaults. For example the ``MPI_Allreduce`` function is wrapped:

.. code-block:: c++

    template<typename valueType>
    void reduceAllScalar(valueType* value, const ReduceOp op, MPI_Comm comm)
    {
        MPI_Allreduce(
            MPI_IN_PLACE, reinterpret_cast<void*>(value), 1, getType<valueType>(), getOp(op), comm
        );
    }

such that scalar reduction size is handled automatically. In addition to the wrapped operators, there is the ``MPI`` environment which is located in the ``environment.hpp`` file. Contained within are two classes ``MPIInit`` and ``MPIEnvironment``.  The former is a simple RAII class that initializes and finalizes (in the destructor) the ``MPI`` environment, thus a typically program using ``NeoN`` would start by calling the MPIInit constructor.

.. code-block:: c++

    #include "NeoN/core/mpi/environment.hpp"

    int main(int argc, char** argv)
    {
        NeoN::mpi::MPIInit mpi(argc, argv);

        // main solver

        // MPI_finalize is called in the destructor
    }

.. note::
    Since we support ``OpenMP`` (through ``Kokkos``), we need to ensure threading support is available when we start. This is checked in ``MPIInit``'s constructor.

Once started, the ``MPIEnvironment`` class is used to manage the MPI communicator, ``MPI_rank``, and ``MPI_size``. Since the class will populate the communicator with ``MPI_COMM_WORLD`` and initialize the rank and size, the class can be constructed from anywhere in the code.

.. note::
    In the future, it is intended to use this class to manage multiple MPI communicators which are derived from the splitting of an existing communicator. By then, the above will no longer apply and the instance of ``MPIEnvironment`` will need to be parsed.

Global Communication
^^^^^^^^^^^^^^^^^^^^

With the above in place, global communication (i.e. communication between all ``ranks`` on a ``MPI_Communicator``) can be achieved by using the environment and operators.

.. code-block:: c++

    #include "NeoN/core/mpi/environment.hpp"
    #include "NeoN/core/mpi/operators.hpp"

    int main(int argc, char** argv)
    {
        NeoN::mpi::MPIInit mpi(argc, argv);
        NeoN::mpi::MPIEnvironment mpiEnv;

        double value = 1.0;
        NeoN::mpi::reduceAllScalar(&value, NeoN::mpi::ReduceOp::SUM, mpiEnv.comm());

        if(mpiEnv.rank() == 0)
            std::cout<<"Value "<<value<<std::endl; // result is number of ranks.
    }

Point-to-Point Communication
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Neighbouring ranks exchange field values through non-blocking sends and receives. The cells of the neighbour ranks that share a processor face with this rank are its ``ghost cells``. A ``VolumeField`` stores them behind its owned cells, and kernels read them like any other cell.

.. code-block:: c++

    phi.correctBoundaryConditions(); // updates the patch values and fills the ghost cells
    phi.exchangeGhostCells();        // fills the ghost cells only

Both calls start the messages, and finish them before they return. ``exchangeGhostCells(mesh, cells)`` does the same for a ``Vector`` and ``neighbourFaceValues(mesh, procFaces)`` exchanges one value per processor face.

Partitioning
------------

The purpose of partitioning is to divide the global computation into smaller parts that can be solved in parallel, and essentially to distribute the computation across the ``ranks``.

Currently there is no formal partitioning system in ``NeoN``, however it is assumed that all communication is done on the ``MPI World`` communicator. This is to be updated in the future, together with dynamic load balancing.


Future Work
-----------

1. Allow ``MPI Communicators`` to be split, allowing for more complex partitioning of the computation.
2. GPU support.
3. Mesh partitioning
4. dead-lock detection.
5. Implement dynamic load balancing.
6. Replace, where possible, std containers with ``NeoN`` and/or ``Kokkos`` containers.
7. Performance metrics
