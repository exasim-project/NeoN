// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoN::bindings
{

// Impose per-face Dirichlet values on one patch by writing the mixed-BC coefficients the
// operators read (refValue with valueFraction 1). The patch's own boundary condition is left
// in place, so a later correctBoundaryConditions() re-applies it: externally driven patches
// (e.g. a coupling interface) should be declared ``calculated``, whose correction is a no-op.
void forcePatchValues(
    finiteVolume::cellCentred::VolumeField<scalar>& field,
    localIdx patchID,
    const Vector<scalar>& values
);

void forcePatchValues(
    finiteVolume::cellCentred::VolumeField<Vec3>& field,
    localIdx patchID,
    const Vector<Vec3>& values
);

} // namespace NeoN::bindings
