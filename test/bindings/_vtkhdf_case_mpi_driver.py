# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Run per rank under ``mpirun -np 3``: region ``solid`` on rank 0, ``fluid`` on ranks 1 and 2.

``argv``: the output directory. Each region writes its file over its own communicator,
``solid`` at 0.1 and 0.2, ``fluid`` at 0.1, 0.2 and 0.3, and its root records it and
rewrites the case index after every step.
"""

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

from neon.vtkhdf import UnstructuredMesh, VtkHdfWriter
from neon.vtkhdf.case import Block, record_region, write_case_index

CUBE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
HEXAHEDRON = UnstructuredMesh(np.array(CUBE), np.arange(8), np.array([0, 8]), np.array([12]))
TIMES = {"solid": (0.1, 0.2), "fluid": (0.1, 0.2, 0.3)}

directory = Path(sys.argv[1])
rank = MPI.COMM_WORLD.Get_rank()
region = "solid" if rank == 0 else "fluid"
comm = MPI.COMM_WORLD.Split(0 if region == "solid" else 1, rank)
block = Block((region, "internalMesh"), Path(f"{region}.vtkhdf"))
out = VtkHdfWriter(directory / block.file, HEXAHEDRON, comm)
for step, time in enumerate(TIMES[region]):
    out.write(time, cell_data={"T": np.array([100.0 * rank + step])})
    if comm.Get_rank() == 0:
        record_region(directory, region, [block])
        write_case_index(directory, list(TIMES))
