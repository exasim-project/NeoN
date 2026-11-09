# SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
#
# SPDX-License-Identifier: Unlicense

add_library(NeoN ${NeoN_LIB_TYPE})
add_library(NeoN::NeoN ALIAS NeoN) # dummy target

# Bind libNeoN's calls to its own template instantiations instead of a consumer's copy; see
# detail::visitExecutor in core/parallelAlgorithms.hpp (exasim-project/NeoFOAM#410). Data, e.g. the
# runtime selection tables, stays shared process-wide.
if(NeoN_LIB_TYPE STREQUAL "SHARED" AND NOT APPLE)
  target_link_options(NeoN PRIVATE "LINKER:-Bsymbolic-functions")
endif()

include(GNUInstallDirs)

set(NeoN_SRCS
    "core/primitives/vec3.cpp"
    "core/primitives/tensor.cpp"
    "core/primitives/symmTensor.cpp"
    "core/time.cpp"
    "core/vector/vector.cpp"
    "core/vector/vectorFreeFunctions.cpp"
    "core/database/database.cpp"
    "core/database/collection.cpp"
    "core/database/document.cpp"
    "core/database/fieldCollection.cpp"
    "core/database/oldTimeCollection.cpp"
    "core/backendInfo.cpp"
    "core/memory/umpire.cpp"
    "core/memory/kokkos.cpp"
    "core/dictionary.cpp"
    "core/demangle.cpp"
    "core/tokenList.cpp"
    "core/logging.cpp"
    "dsl/coeff.cpp"
    "dsl/expression.cpp"
    "dsl/explicit.cpp"
    "dsl/spatialOperator.cpp"
    "dsl/solver.cpp"
    "dsl/temporalOperator.cpp"
    "executor/CPUExecutor.cpp"
    "executor/GPUExecutor.cpp"
    "executor/serialExecutor.cpp"
    "linearAlgebra/utilities.cpp"
    "linearAlgebra/matrix.cpp"
    "linearAlgebra/ginkgo/ginkgo.cpp"
    "linearAlgebra/ginkgo/ginkgoL1Stop.cpp"
    "linearAlgebra/ginkgo/mergedPgm.cpp"
    "linearAlgebra/diagonalSolver.cpp"
    "linearAlgebra/faceToMatrixAddress.cpp"
    "linearAlgebra/linearSystem.cpp"
    "linearAlgebra/cooSparsityPattern.cpp"
    "linearAlgebra/csrSparsityPattern.cpp"
    "linearAlgebra/meshIterationStrategies.cpp"
    "mesh/unstructured/boundaryMesh.cpp"
    "mesh/unstructured/unstructuredMesh.cpp"
    "mesh/unstructured/uniformMeshDataGenerator.cpp"
    "finiteVolume/cellCentred/stencil/geometryScheme.cpp"
    "finiteVolume/cellCentred/stencil/basicGeometryScheme.cpp"
    "finiteVolume/cellCentred/stencil/cellToFaceStencil.cpp"
    "finiteVolume/cellCentred/boundary/boundary.cpp"
    "finiteVolume/cellCentred/boundary/boundaryContext.cpp"
    "finiteVolume/cellCentred/boundary/surface/fixedValue.cpp"
    "finiteVolume/cellCentred/boundary/surface/processor.cpp"
    "finiteVolume/cellCentred/boundary/surface/symmetry.cpp"
    "finiteVolume/cellCentred/boundary/volume/extrapolated.cpp"
    "finiteVolume/cellCentred/boundary/volume/fixedFluxPressure.cpp"
    "finiteVolume/cellCentred/boundary/volume/fixedGradient.cpp"
    "finiteVolume/cellCentred/boundary/volume/fixedValue.cpp"
    "finiteVolume/cellCentred/boundary/volume/inletOutlet.cpp"
    "finiteVolume/cellCentred/boundary/volume/outletInlet.cpp"
    "finiteVolume/cellCentred/boundary/volume/processor.cpp"
    "finiteVolume/cellCentred/boundary/volume/slipSymmetry.cpp"
    "finiteVolume/cellCentred/boundary/volume/totalPressure.cpp"
    "finiteVolume/cellCentred/operators/ddtFluxCorr.cpp"
    "finiteVolume/cellCentred/operators/ddtOperator.cpp"
    "finiteVolume/cellCentred/fields/surfaceField.cpp"
    "finiteVolume/cellCentred/fields/volumeField.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenGrad.cpp"
    "finiteVolume/cellCentred/operators/cellLimitedGrad.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenDiv.cpp"
    "finiteVolume/cellCentred/operators/boundedDiv.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenLaplacian.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenDivLaplacian.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenDdtDivLaplacian.cpp"
    "finiteVolume/cellCentred/operators/sourceTerm.cpp"
    "finiteVolume/cellCentred/operators/surfaceIntegrate.cpp"
    "finiteVolume/cellCentred/operators/reconstruct.cpp"
    "finiteVolume/cellCentred/interpolation/linear.cpp"
    "finiteVolume/cellCentred/interpolation/upwind.cpp"
    "finiteVolume/cellCentred/interpolation/linearUpwind.cpp"
    "finiteVolume/cellCentred/interpolation/limitedLinear.cpp"
    "finiteVolume/cellCentred/faceNormalGradient/corrected.cpp"
    "finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.cpp"
    "finiteVolume/cellCentred/faceNormalGradient/uncorrected.cpp"
    "finiteVolume/cellCentred/auxiliary/coNum.cpp"
    "timeIntegration/timeIntegration.cpp"
    "timeIntegration/rungeKutta.cpp")

if(NeoN_WITH_MPI)
  list(
    APPEND
    NeoN_SRCS
    "core/mpi/environment.cpp"
    "core/mpi/halfDuplexCommBuffer.cpp"
    "mesh/unstructured/communicator.cpp"
    "mesh/unstructured/distributedUnstructuredMesh.cpp"
    "linearAlgebra/ginkgo/ginkgoDistributed.cpp")
endif()

# Only mark sources as the CUDA language in cmake-language mode. In traditional Kokkos mode
# (nvcc_wrapper) these compile as C++ and Kokkos supplies the CUDA flags (--expt-extended-lambda,
# --expt-relaxed-constexpr); forcing LANGUAGE CUDA there bypasses the CUDA language setup and those
# flags.
if(NeoN_ENABLE_CUDA AND Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE)
  set_source_files_properties(${NeoN_SRCS} PROPERTIES LANGUAGE CUDA)
endif()

target_sources(NeoN PRIVATE ${NeoN_SRCS})

# Plain C++ also in CUDA builds: it includes no Kokkos, only HDF5.
if(NeoN_WITH_HDF5)
  target_sources(NeoN PRIVATE "io/vtkHdfWriter.cpp")
  # BUILD_INTERFACE: a bundled static HDF5 is part of libNeoN, not a dependency to export.
  target_link_libraries(NeoN PRIVATE $<BUILD_INTERFACE:${NeoN_HDF5_TARGET}>)
  if(NeoN_HDF5_BUNDLED
     AND UNIX
     AND NOT APPLE)
    # Keep the bundled HDF5 out of libNeoN's dynamic symbol table: h5py brings its own HDF5 into the
    # same process. Mach-O's two-level namespace already binds each image to its own copy.
    target_link_options(NeoN PRIVATE
                        "LINKER:--exclude-libs,$<TARGET_FILE_NAME:${NeoN_HDF5_TARGET}>")
  endif()
endif()

if(NeoN_BUILD_PYTHON_BINDINGS)
  add_subdirectory(bindings)
endif()

include(${CMAKE_SOURCE_DIR}/cmake/Sanitizer.cmake)
enable_sanitizers(NeoN NeoN_ENABLE_SANITIZE_ADDRESS NeoN_ENABLE_SANITIZE_LEAK
                  NeoN_ENABLE_SANITIZE_UB NeoN_ENABLE_SANITIZE_THREAD NeoN_ENABLE_SANITIZE_MEMORY)

target_link_libraries(NeoN PRIVATE NeoN_warnings NeoN_options)
target_link_libraries(NeoN PUBLIC NeoN_public_api)

if(WIN32)
  set_target_properties(
    NeoN
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/$<0:>
               LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/$<0:>
               ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}/$<0:>)
endif()
