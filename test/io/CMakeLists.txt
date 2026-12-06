# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: Unlicense

if(NeoN_WITH_HDF5)
  neon_unit_test(vtkHdfWriter)
  # reads the written files back
  target_link_libraries(neon_test_vtkHdfWriter PRIVATE ${NeoN_HDF5_TARGET})
  if(NeoN_WITH_MPI)
    neon_unit_test(vtkHdfWriterRegions MPI_SIZE 3)
    target_link_libraries(neon_test_vtkHdfWriterRegions PRIVATE ${NeoN_HDF5_TARGET})
  endif()
endif()
