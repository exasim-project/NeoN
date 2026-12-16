.. _basics_unstructuredMesh:

UnstructuredMesh
================

The `unstructuredMesh` holds the relevant data for the representing a computational grid on the selected executor.
However, currently no construction from disc is supported, thus it is mainly used a data container for mesh data.

.. warning::
   - Currently no method to read meshes from disc is implemented. Thus
     mesh data needs to be provided by the user or a converter such as NeoFOAM needs to be used.

Further details :doxy:`unstructuredMesh <classNeoN_1_1UnstructuredMesh.html>`

BoundaryMesh
^^^^^^^^^^^^

The boundaryMesh in the current implementation stores the relevant data for the `boundaryMesh` on the selected executor.
So it is currently a data container for boundary mesh data.
The `boundaryMesh` information are stored in a continuous array and the index for the boundary patch is stored in a offset.

.. warning::
   - unable to read the boundary mesh from disc
   - boundary mesh data needs to be provided by the user

Further details :doxy:`boundaryMesh <classNeoN_1_1BoundaryMesh.html>`

Distributed meshes and processor faces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A partitioned mesh stores the faces cut by the partitioning as processor faces. They are internal
faces whose neighbour is a ghost cell, a copy of the neighbour rank's cell. The face arrays of the
mesh (owners, neighbours, normals, centres, areas) hold the faces in the order
``[internal | processor]``, the physical boundary faces stay in the ``BoundaryMesh``:

- ``nInternalFaces()`` counts the faces between two owned cells, ``nProcFaces()`` the processor
  faces behind them; processor face ``g`` is face ``nInternalFaces() + g``.
- The owner of a processor face is the local cell and its normal points out of it, its neighbour is
  the ghost cell ``nCells() + g``.
- ``procPatches()`` groups the processor faces into one patch per neighbour rank
  (``offset``, ``neighbourRank``).
- A volume field holds ``nCells() + nGhostCells()`` values, ``correctBoundaryConditions`` exchanges
  the ghost cells. A surface field holds ``nInternalFaces() + nProcFaces()`` values, a face flux on
  a processor face points out of the local cell.

Operators therefore treat processor faces like internal faces and only skip writes to the ghost
neighbour. The off-diagonal coefficients of processor faces are stored in ``offDiagonalMatrix`` with
global column indices, and ``faceFluxCorrection`` stores internal faces followed by processor faces.

The geometry scheme computes the weights, ``nonOrthDeltaCoeffs`` and the non-orthogonal correction
vectors of the processor faces from the exchanged ghost cell centres, which requires the parts to
share one global coordinate system. A mesh may instead provide them as ``ProcessorFaceGeometry``:
NeoFOAM passes OpenFOAM's ``processorFvPatch`` values, for bit-exact parity with OpenFOAM. Debug
builds (``NF_DEBUG``) check :math:`0 < w < 1` and ``nonOrthDeltaCoeffs`` :math:`> 0` for them.
``test/distributed/operatorConsistency2D.cpp`` compares all operators between a serial and a 3-rank
run on a skewed mesh with OpenFOAM-style processor face geometry.
