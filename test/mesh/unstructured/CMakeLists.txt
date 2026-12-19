# SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
#
# SPDX-License-Identifier: Unlicense

if(NeoN_WITH_MPI)
  neon_unit_test(communicator MPI_SIZE 3)
  # one rank: the test builds every part of the decomposition itself
  neon_unit_test(processorFaces MPI_SIZE 1)
endif()

neon_unit_test(unstructuredMesh)
neon_unit_test(trackingMesh)
