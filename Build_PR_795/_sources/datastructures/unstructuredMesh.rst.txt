.. _basics_unstructuredMesh:

UnstructuredMesh
================

The `unstructuredMesh` holds the relevant data for the representing a computational grid on the selected executor.
However, currently no construction from disc is supported, thus it is mainly used a data container for mesh data.

.. warning::
   - Currently no method to read meshes from disc is implemented. Thus
     mesh data needs to be provided by the user or a converter such as NeoFOAM needs to be used.

Further details `unstructuredMesh  <https://exasim-project.com/NeoN/latest/doxygen/html/classNeoN_1_1UnstructuredMesh.html>`_

BoundaryMesh
^^^^^^^^^^^^

The boundaryMesh in the current implementation stores the relevant data for the `boundaryMesh` on the selected executor.
So it is currently a data container for boundary mesh data.
The `boundaryMesh` information are stored in a continuous array and the index for the boundary patch is stored in a offset.

.. warning::
   - unable to read the boundary mesh from disc
   - boundary mesh data needs to be provided by the user

Further details `boundaryMesh <https://exasim-project.com/NeoN/latest/doxygen/html/classNeoN_1_1BoundaryMesh.html>`_

Distributed meshes and processor faces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A partitioned mesh stores the faces cut by the partitioning as processor faces at the end of the
boundary arrays, after the regular patches, one patch per neighbour rank (``neighbourRank``).
Physically they are internal faces: operators have to give the same result as on the serial mesh,
with the neighbour cell's values received from the other rank.

On every rank the owner of a processor face is the local cell and its normal points out of it.
The other per-face quantities follow one of two conventions, and every operator has to handle both:

.. list-table::
   :header-rows: 1

   * - quantity
     - NeoFOAM (OpenFOAM ``processorFvPatch``)
     - NeoN synthetic partitions (``distributedUnstructuredMesh``)
   * - ``weights``
     - interpolation weight of the local cell, in (0, 1)
     - +1 or -1
   * - ``delta``
     - :math:`C_{neighbour} - C_{owner}`
     - :math:`C_{face} - C_{owner}`
   * - ``deltaCoeffs``
     - :math:`1 / (n \cdot \Delta)`
     - :math:`1 / |\Delta|`
   * - stored face flux
     - points out of the local cell
     - global orientation

In both conventions a weight > 0 means that the stored face flux points out of the local cell, a
weight < 0 that it points into it. Rules for operators:

- Take the flux direction from the sign of the weight, never multiply a processor-face flux by the
  weight: on NeoFOAM meshes that scales it by the interpolation weight.
- Use ``delta`` as the displacement to the neighbour only on NeoFOAM meshes, on synthetic meshes it
  only reaches the face.
- Exchange everything that needs the neighbour cell, e.g. gradients for ``linearUpwind`` or the
  non-orthogonal correction, with ``correctBoundaryConditions`` on the processor boundary conditions.
- The off-diagonal coefficients of processor faces are stored in ``offDiagonalMatrix`` with global
  column indices, and ``faceFluxCorrection`` stores internal faces followed by processor faces.

``BoundaryMesh::validate`` is called by the constructor. It always checks the array sizes and the
patch offsets. Debug builds (``NF_DEBUG``) additionally check every processor face for
:math:`0 < |w| \le 1`, :math:`n \cdot \Delta > 0` and
:math:`1/|\Delta| \le` ``deltaCoeffs`` :math:`\le 1/(n \cdot \Delta)`, which hold for both
conventions. ``test/distributed/operatorConsistency2D.cpp`` compares all operators between a
serial and a 3-rank run on a skewed mesh with NeoFOAM-style processor faces.
