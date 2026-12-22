// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>

#include "NeoN/core/backendInfo.hpp"
#include "bindings.hpp"

namespace nb = nanobind;

NB_MODULE(_neon, m)
{
    m.doc() = "NeoN Python bindings";

    // Register all bindings from separate files
    NeoN::bindings::registerExecutors(m);
    NeoN::bindings::registerScalar(m);
    NeoN::bindings::registerVec3(m);
    NeoN::bindings::registerTensor(m);
    NeoN::bindings::registerVectors(m);
    NeoN::bindings::registerContainerFreeFunctions(m);
    NeoN::bindings::registerBoundaryMesh(m);
    NeoN::bindings::registerUnstructuredMesh(m);
    NeoN::bindings::registerSurfaceField(m);
    NeoN::bindings::registerVolumeField(m);
    NeoN::bindings::registerPatchField(m);
    NeoN::bindings::registerSurfaceInterpolation(m);
    NeoN::bindings::registerInputs(m);
    NeoN::bindings::registerCoNum(m);
    NeoN::bindings::registerReconstruct(m);
    NeoN::bindings::registerInitialization(m);
    NeoN::bindings::registerLinearAlgebra(m);
    NeoN::bindings::registerDSL(m);
#if NF_WITH_HDF5
    NeoN::bindings::registerVtkHdfWriter(m);
#endif

    // Database bindings
    NeoN::bindings::registerDocument(m);
    NeoN::bindings::registerCollection(m);
    NeoN::bindings::registerDatabase(m);

    // Expose build-time executor availability
    m.attr("__has_serial__") = NeoN::hasSerialBackend();
    m.attr("__has_cpu__") = NeoN::hasCpuBackend();
    m.attr("__has_gpu__") = NeoN::hasGpuBackend();

    // needed by neon.solve
    m.attr("__has_ginkgo__") = static_cast<bool>(NF_WITH_GINKGO);
    // neon.vtkhdf needs it
    m.attr("__has_hdf5__") = static_cast<bool>(NF_WITH_HDF5);
}
