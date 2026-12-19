// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template class LimitedCorrected<scalar>;
template class LimitedCorrected<Vec3>;

}
