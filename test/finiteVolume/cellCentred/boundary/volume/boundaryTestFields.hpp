// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

// Uniform fields for the boundary condition tests that read a BoundaryContext.

#pragma once

#include "NeoN/NeoN.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

// Face-flux phi whose internal and boundary faces all carry `flux`; its sign selects
// inflow/outflow.
inline fvcc::SurfaceField<NeoN::scalar>
makeFlux(const NeoN::Executor& exec, const NeoN::UnstructuredMesh& mesh, NeoN::scalar flux)
{
    auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);
    fvcc::SurfaceField<NeoN::scalar> phi(exec, "phi", mesh, bcs);
    NeoN::fill(phi.internalVector(), flux);
    NeoN::fill(phi.boundaryData().value(), flux);
    return phi;
}

// Volume field whose internal and boundary values all carry `v`.
template<typename ValueType>
fvcc::VolumeField<ValueType> makeVolume(
    const NeoN::Executor& exec,
    const NeoN::UnstructuredMesh& mesh,
    const std::string& name,
    ValueType v
)
{
    auto bcs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<ValueType>>(mesh);
    fvcc::VolumeField<ValueType> f(exec, name, mesh, bcs);
    NeoN::fill(f.internalVector(), v);
    NeoN::fill(f.boundaryData().value(), v);
    return f;
}
