# SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
#
# SPDX-License-Identifier: Unlicense

# set(FETCHCONTENT_BASE_DIR ${CMAKE_BINARY_DIR}/cmake_packages)

include(cmake/Versions.cmake)

if(NeoN_WITH_MPI)
  if(WIN32)
    message(FATAL_ERROR "NeoN_WITH_MPI not supported on Windows")
  endif()
  find_package(MPI 3.1 REQUIRED)
  # Distribution MPI builds record the distribution's build flags in their compiler wrappers, e.g.
  # Ubuntu's MPICH reports -flto=auto -ffat-lto-objects. FindMPI passes them on through MPI::MPI_C
  # and MPI::MPI_CXX, which silently enables GCC LTO for everything using MPI. That breaks nvcc
  # compiled code: LTO merges the per-object host stubs and their fatbinData symbols collide.
  #
  # Scrub FindMPI's cache rather than the targets: every later find_package(MPI), e.g. the
  # find_dependency(MPI) in GinkgoConfig.cmake, rebuilds the targets from these variables.
  foreach(_neon_var MPI_C_COMPILE_OPTIONS MPI_CXX_COMPILE_OPTIONS MPI_C_LINK_FLAGS
                    MPI_CXX_LINK_FLAGS)
    if(NOT DEFINED CACHE{${_neon_var}})
      continue()
    endif()
    set(_neon_value "$CACHE{${_neon_var}}")
    string(REGEX REPLACE "(^|[ ;])-f(no-)?(fat-)?lto[^ ;]*" "\\1" _neon_value "${_neon_value}")
    string(REGEX REPLACE "  +" " " _neon_value "${_neon_value}")
    string(REGEX REPLACE ";;+" ";" _neon_value "${_neon_value}")
    string(REGEX REPLACE "^[ ;]+|[ ;]+$" "" _neon_value "${_neon_value}")
    get_property(
      _neon_doc
      CACHE ${_neon_var}
      PROPERTY HELPSTRING)
    set(${_neon_var}
        "${_neon_value}"
        CACHE STRING "${_neon_doc}" FORCE)
  endforeach()
  # Rebuild MPI::MPI_C and MPI::MPI_CXX from the scrubbed cache.
  find_package(MPI 3.1 REQUIRED)
  include(cmake/DetectMpiThreadSupport.cmake)
endif()

if(${NeoN_WITH_PETSC})
  find_package(MPI) # make it REQUIRED, if you want
  message("${MPI_CXX_COMPILER}")
  message("${MPI_C_COMPILER}")
  message("${MPI_FOUND}")
  if(MPI_FOUND)
    set(PETSC_CXX_COMPILER ${MPI_CXX_COMPILER})
    set(PETSC_C_COMPILER ${MPI_C_COMPILER})
  else()
    set(PETSC_CXX_COMPILER ${CMAKE_CXX_COMPILER})
    set(PETSC_C_COMPILER ${CMAKE_CXX_COMPILER})
  endif()
  find_package(PkgConfig REQUIRED)
  pkg_search_module(PETSc REQUIRED IMPORTED_TARGET PETSc)
  set(Kokkos_ROOT ${PETSc_PREFIX})
  set(CMAKE_CUDA_STANDARD 17)
  include(cmake/AutoEnableDevice.cmake)

  set(Kokkos_ROOT_DIR ${PETSc_PREFIX})
  message("${PETSc_PREFIX}")
endif()

find_package(Kokkos ${NeoN_KOKKOS_CHECKOUT_VERSION} QUIET)

if(NOT Kokkos_FOUND)
  include(FetchContent)
  include(cmake/AutoEnableDevice.cmake)

  FetchContent_Declare(
    Kokkos
    SYSTEM QUIET
    GIT_SHALLOW ON
    GIT_REPOSITORY "https://github.com/kokkos/kokkos.git"
    GIT_TAG ${NeoN_KOKKOS_CHECKOUT_VERSION})

  FetchContent_MakeAvailable(Kokkos)
else()
  message(STATUS "Found Kokkos ${NeoN_KOKKOS_CHECKOUT_VERSION}")
endif()

# Build the CUDA code of the other dependencies (Ginkgo, Umpire) for the architectures Kokkos
# targets. Kokkos passes its architecture flags itself and leaves CMAKE_CUDA_ARCHITECTURES unset, so
# the first enable_language(CUDA) of a dependency would set it to the nvcc default (e.g. 52). A
# fetched Kokkos sets KOKKOS_CUDA_ARCHITECTURES in its own directory scope, an installed one exports
# Kokkos_CUDA_ARCHITECTURES. A user-provided CMAKE_CUDA_ARCHITECTURES is kept.
if(Kokkos_ENABLE_CUDA AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(NeoN_KOKKOS_CUDA_ARCHITECTURES "${Kokkos_CUDA_ARCHITECTURES}")
  if(NOT NeoN_KOKKOS_CUDA_ARCHITECTURES AND kokkos_SOURCE_DIR)
    get_directory_property(NeoN_KOKKOS_CUDA_ARCHITECTURES DIRECTORY ${kokkos_SOURCE_DIR} DEFINITION
                                                                    KOKKOS_CUDA_ARCHITECTURES)
  endif()
  if(NeoN_KOKKOS_CUDA_ARCHITECTURES)
    message(STATUS "Using the Kokkos CUDA architectures for all dependencies: "
                   "${NeoN_KOKKOS_CUDA_ARCHITECTURES}")
    set(CMAKE_CUDA_ARCHITECTURES
        ${NeoN_KOKKOS_CUDA_ARCHITECTURES}
        CACHE STRING "CUDA architectures, taken from Kokkos")
  endif()
endif()

include(cmake/CPM.cmake)

cpmaddpackage(
  NAME
  cpptrace
  URL
  https://github.com/jeremy-rifkin/cpptrace/archive/refs/tags/v${NeoN_CPPTRACE_VERSION}.zip
  VERSION
  ${NeoN_CPPTRACE_VERSION}
  SYSTEM)

cmake_policy(SET CMP0077 NEW)
cpmaddpackage(
  NAME
  fmt
  GITHUB_REPOSITORY
  fmtlib/fmt
  GIT_TAG
  ${NeoN_FMT_VERSION}
  OPTIONS
  "FMT_INSTALL OFF"
  SYSTEM
  YES)

if(${NeoN_WITH_SPDLOG})
  set(SPDLOG_OPTIONS "SPDLOG_FMT_EXTERNAL_HO ON")
  cpmaddpackage(
    NAME
    spdlog
    GITHUB_REPOSITORY
    gabime/spdlog
    VERSION
    ${NeoN_SPDLOG_VERSION}
    OPTIONS
    ${SPDLOG_OPTIONS}
    SYSTEM)
endif()

if(${NeoN_WITH_UMPIRE})
  # BLT require CMAKE_CUDA_HOST_COMPILER to be set explicitly
  if(${Kokkos_ENABLE_CUDA} AND "${CMAKE_CUDA_HOST_COMPILER}" STREQUAL "")
    message(WARNING "Setting CMAKE_CUDA_HOST_COMPILER to ${CMAKE_CXX_COMPILER}"
                    " use -DCMAKE_CUDA_HOST_COMPILER to override")
    set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
  endif()

  # https://umpire.readthedocs.io/en/develop/sphinx/advanced_configuration.html
  cpmaddpackage(
    NAME
    umpire
    GITHUB_REPOSITORY
    greole/umpire
    GIT_TAG
    ${NeoN_UMPIRE_TAG}
    OPTIONS
    "ENABLE_CUDA ${Kokkos_ENABLE_CUDA}"
    "ENABLE_HIP ${Kokkos_ENABLE_HIP}"
    "UMPIRE_ENABLE_SYCL ${Kokkos_ENABLE_SYCL}"
    "ENABLE_BENCHMARKS OFF"
    "ENABLE_EXAMPLES OFF"
    "ENABLE_TESTS OFF"
    SYSTEM
    YES)

  # Umpire/BLT set INSTALL_RPATH to the absolute install prefix, which scikit-build-core's $ORIGIN
  # rewriter doesn't catch. Force $ORIGIN so the installed libs can find their siblings (e.g.
  # libumpire → libcamp).
  foreach(_umpire_tgt umpire camp)
    if(TARGET ${_umpire_tgt})
      set_target_properties(${_umpire_tgt} PROPERTIES INSTALL_RPATH "\$ORIGIN")
    endif()
  endforeach()

  # With SYCL, Umpire's public headers include <sycl/sycl.hpp>, but Umpire adds -fsycl only to the
  # CMAKE_CXX_FLAGS of its own directory. Pass it on to everything linking umpire, e.g. Ginkgo's
  # Umpire glue, which does not link Kokkos and so would not get -fsycl otherwise.
  if(Kokkos_ENABLE_SYCL
     AND TARGET umpire
     AND CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
    target_compile_options(umpire INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-fsycl>)
    target_link_options(umpire INTERFACE -fsycl)
  endif()
endif()

if(${NeoN_WITH_ADIOS2})

  set(ADIOS2_KOKKOS_PATCH git apply ${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/adios2_kokkos.patch)

  set(ADIOS2_OPTIONS
      "BUILD_TYPE ${CMAKE_BUILD_TYPE}"
      "ADIOS2_USE_Kokkos ON"
      "Kokkos_DIR ${Kokkos_BINARY_DIR}"
      "ADIOS2_USE_Fortran OFF"
      "ADIOS2_USE_Python OFF"
      "ADIOS2_USE_MHS OFF"
      "ADIOS2_USE_SST OFF"
      "ADIOS2_BUILD_EXAMPLES OFF"
      "BUILD_TESTING OFF"
      "ADIOS2_USE_Profiling OFF")

  if(WIN32)
    list(APPEND ADIOS2_OPTIONS "BUILD_STATIC_LIBS ON")
    list(APPEND ADIOS2_OPTIONS "BUILD_SHARED_LIBS OFF")
  else()
    list(APPEND ADIOS2_OPTIONS "BUILD_STATIC_LIBS OFF")
    list(APPEND ADIOS2_OPTIONS "BUILD_SHARED_LIBS ON")
  endif()

  if(NOT ADIOS2_PATCHED)
    set(ADIOS2_PATCHED
        TRUE
        CACHE INTERNAL "Whether ADIOS2 has been fetched and patched in CPM cache.")
    cpmaddpackage(
      NAME
      adios2
      GITHUB_REPOSITORY
      ornladios/ADIOS2
      PATCH_COMMAND
      ${ADIOS2_KOKKOS_PATCH}
      VERSION
      ${NeoN_ADIOS2_VERSION}
      OPTIONS
      ${ADIOS2_OPTIONS}
      ${ADIOS2_CUDA_OPTIONS}
      SYSTEM)
  else()
    cpmaddpackage(
      NAME
      adios2
      GITHUB_REPOSITORY
      ornladios/ADIOS2
      VERSION
      ${NeoN_ADIOS2_VERSION}
      OPTIONS
      ${ADIOS2_OPTIONS}
      ${ADIOS2_CUDA_OPTIONS}
      SYSTEM)
  endif()
endif()

if(NeoN_WITH_HDF5)
  # The VTKHDF writer: HDF5 >= 1.14.4 for its half-precision type, parallel with MPI. Without such
  # an HDF5 a static one is built and linked into libNeoN, with zlib for deflate compression.
  find_package(HDF5 1.14.4 QUIET COMPONENTS C)
  if(HDF5_FOUND AND (HDF5_IS_PARALLEL OR NOT NeoN_WITH_MPI))
    message(STATUS "Using HDF5 ${HDF5_VERSION}")
    set(NeoN_HDF5_TARGET HDF5::HDF5)
    set(NeoN_HDF5_BUNDLED OFF)
  else()
    message(STATUS "No HDF5 >= 1.14.4 (parallel with MPI) found — building a static HDF5")
    find_package(ZLIB REQUIRED)
    # EXCLUDE_FROM_ALL also drops HDF5's install rules: it is linked into libNeoN.
    cpmaddpackage(
      NAME
      HDF5
      GITHUB_REPOSITORY
      HDFGroup/hdf5
      GIT_TAG
      ${NeoN_HDF5_TAG}
      GIT_SHALLOW
      TRUE
      EXCLUDE_FROM_ALL
      YES
      SYSTEM
      YES
      OPTIONS
      "HDF5_ENABLE_PARALLEL ${NeoN_WITH_MPI}"
      "BUILD_SHARED_LIBS OFF"
      "BUILD_STATIC_LIBS ON"
      "CMAKE_POSITION_INDEPENDENT_CODE ON"
      "BUILD_TESTING OFF"
      "HDF5_BUILD_TOOLS OFF"
      "HDF5_BUILD_EXAMPLES OFF"
      "HDF5_BUILD_HL_LIB OFF"
      "HDF5_BUILD_CPP_LIB OFF"
      "HDF5_BUILD_FORTRAN OFF"
      "HDF5_ENABLE_Z_LIB_SUPPORT ON"
      "HDF5_ENABLE_SZIP_SUPPORT OFF")
    set(NeoN_HDF5_TARGET hdf5-static)
    set(NeoN_HDF5_BUNDLED ON)
  endif()
endif()

if(${NeoN_WITH_SUNDIALS})

  set(SUNDIALS_OPTIONS
      "BUILD_TESTING OFF"
      "EXAMPLES_INSTALL OFF"
      "BUILD_ARKODE ON"
      "BUILD_CVODE OFF"
      "BUILD_CVODES OFF"
      "BUILD_IDA OFF"
      "BUILD_IDAS OFF"
      "BUILD_KINSOL OFF"
      "BUILD_CPODES OFF")

  if(WIN32)
    list(APPEND SUNDIALS_OPTIONS "BUILD_STATIC_LIBS ON")
    list(APPEND SUNDIALS_OPTIONS "BUILD_SHARED_LIBS OFF")
  else()
    list(APPEND SUNDIALS_OPTIONS "BUILD_STATIC_LIBS OFF")
    list(APPEND SUNDIALS_OPTIONS "BUILD_SHARED_LIBS ON")
  endif()

  if(Kokkos_ENABLE_CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(SUNDIALS_CUDA_OPTIONS "ENABLE_CUDA ON" "SUNDIALS_BUILD_KOKKOS ON")
  else()
    set(SUNDIALS_CUDA_OPTIONS "ENABLE_CUDA OFF" "SUNDIALS_BUILD_KOKKOS ON")
  endif()

  cpmaddpackage(
    NAME
    SUNDIALS
    GITHUB_REPOSITORY
    LLNL/sundials
    VERSION
    ${NeoN_SUNDIALS_VERSION}
    SYSTEM
    YES
    OPTIONS
    ${SUNDIALS_OPTIONS}
    ${SUNDIALS_CUDA_OPTIONS})
endif()

if(${NeoN_WITH_GINKGO})
  # --- nlohmann_json ---
  find_package(nlohmann_json ${NeoN_JSON_VERSION} QUIET CONFIG)
  if(NOT nlohmann_json_FOUND)
    message(STATUS "System nlohmann_json not found — fetching from GitHub via CPM.cmake...")
    cpmaddpackage(
      NAME
      nlohmann_json
      VERSION
      ${NeoN_JSON_VERSION}
      GITHUB_REPOSITORY
      nlohmann/json
      SYSTEM
      YES
      OPTIONS
      "JSON_Install ON")
  else()
    message(STATUS "Using system-installed nlohmann_json (version: ${nlohmann_json_VERSION})")
  endif()

  # --- Ginkgo ---
  find_package(Ginkgo ${NeoN_GINKGO_VERSION} QUIET)
  if(Ginkgo_FOUND)
    message(STATUS "Using system-installed Ginkgo (version: ${Ginkgo_VERSION})")
    # An installed Ginkgo shares NeoN's Umpire pool only if it was built with Umpire.
    if(NeoN_WITH_UMPIRE AND GINKGO_HAVE_UMPIRE)
      set(NeoN_GINKGO_WITH_UMPIRE ON)
    else()
      set(NeoN_GINKGO_WITH_UMPIRE OFF)
      if(NeoN_WITH_UMPIRE)
        message(STATUS "System Ginkgo is built without Umpire: "
                       "Ginkgo does not allocate from NeoN's Umpire pool")
      endif()
    endif()
  else()
    message(STATUS "System Ginkgo not found — fetching from GitHub via CPM.cmake...")
    # Ginkgo shares NeoN's Umpire pool only in shared builds: it rejects Umpire in static builds,
    # where each library would also carry its own Umpire ResourceManager.
    if(NeoN_WITH_UMPIRE AND BUILD_SHARED_LIBS)
      set(NeoN_GINKGO_WITH_UMPIRE ON)
    else()
      set(NeoN_GINKGO_WITH_UMPIRE OFF)
    endif()
    cpmaddpackage(
      NAME
      Ginkgo
      VERSION
      ${NeoN_GINKGO_VERSION}
      GITHUB_REPOSITORY
      ginkgo-project/ginkgo
      GIT_TAG
      ${NeoN_GINKGO_TAG}
      SYSTEM
      YES
      OPTIONS
      "GINKGO_BUILD_TESTS OFF"
      "GINKGO_BUILD_BENCHMARKS OFF"
      "GINKGO_BUILD_EXAMPLES OFF"
      "GINKGO_BUILD_OMP ${NeoN_WITH_OMP}"
      "GINKGO_ENABLE_HALF OFF"
      "GINKGO_BUILD_MPI ${NeoN_WITH_MPI}"
      "GINKGO_BUILD_PAPI_SDE OFF"
      "GINKGO_BUILD_CUDA ${Kokkos_ENABLE_CUDA}"
      "GINKGO_BUILD_HIP ${Kokkos_ENABLE_HIP}"
      "GINKGO_BUILD_UMPIRE ${NeoN_GINKGO_WITH_UMPIRE}")

    # Ginkgo's build_helpers.cmake forces its targets to ${PROJECT_BINARY_DIR}/lib, ignoring
    # CMAKE_LIBRARY_OUTPUT_DIRECTORY. Route them into our shared lib output dir so all CPM-built
    # deps live together and downstream RPATHs need only one entry.
    foreach(
      _ginkgo_tgt
      ginkgo
      ginkgo_omp
      ginkgo_cuda
      ginkgo_reference
      ginkgo_hip
      ginkgo_dpcpp
      ginkgo_device)
      if(TARGET ${_ginkgo_tgt})
        set_target_properties(
          ${_ginkgo_tgt}
          PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
                     RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
                     ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}")
      endif()
    endforeach()
  endif()
endif()

if(${NeoN_BUILD_PYTHON_BINDINGS})
  if(CMAKE_VERSION VERSION_LESS 3.18)
    set(DEV_MODULE Development)
  else()
    set(DEV_MODULE Development.Module)
  endif()
  set(Python_FIND_VIRTUALENV "FIRST")

  if(DEFINED ENV{VIRTUAL_ENV})
    set(Python_ROOT_DIR "$ENV{VIRTUAL_ENV}")
  endif()
  find_package(
    Python
    COMPONENTS Interpreter ${DEV_MODULE}
    REQUIRED)
  if(NeoN_EXTERNAL_NANOBIND)
    # Use the nanobind shipped in the active Python environment (a build requirement, see
    # pyproject). pybFoam is built against that same copy, so _neon and pybFoam share one nanobind
    # ABI by construction and NeoN_NANOBIND_VERSION does not have to be kept in sync.
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      OUTPUT_VARIABLE nanobind_ROOT)
    find_package(nanobind CONFIG REQUIRED)
  else()
    cpmaddpackage(
      NAME
      nanobind
      GITHUB_REPOSITORY
      wjakob/nanobind
      VERSION
      ${NeoN_NANOBIND_VERSION}
      SYSTEM
      YES)
  endif()
endif()

if(NeoN_BUILD_TESTS OR NeoN_BUILD_BENCHMARKS)
  cpmaddpackage(
    NAME
    Catch2
    URL
    https://github.com/catchorg/Catch2/archive/refs/tags/v${NeoN_CATCH2_VERSION}.zip
    VERSION
    ${NeoN_CATCH2_VERSION}
    SYSTEM
    YES
    # Static, like the test helper libraries: the installed test executables cannot find a shared
    # Catch2, which is not installed (NeoN_WITH_UMPIRE forces BUILD_SHARED_LIBS=ON).
    OPTIONS
    "BUILD_SHARED_LIBS OFF")
endif()
