// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/loopStrategy.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief Calculates courant number from the face fluxes.
 * @param faceFlux Scalar surface field with the flux values of all faces.
 * @param dt Size of the time step.
 * @param loopStrategy Face- or cell-based accumulation of the internal faces.
 * @return Maximum and Mean courant number.
 */
std::pair<scalar, scalar> computeCoNum(
    const SurfaceField<scalar>& faceFlux,
    const scalar dt,
    const LoopStrategy loopStrategy = DEFAULT_LOOP_STRATEGY
);

} // namespace NeoN
