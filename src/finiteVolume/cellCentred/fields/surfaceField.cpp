// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

// Kernel of the SurfaceField<scalar> * SurfaceField<Vec3> operators.
// It lives in a source file rather than the header because NEON_LAMBDA must not be used in
// headers, see the note at its definition in parallelAlgorithms.hpp.

namespace NeoN::finiteVolume::cellCentred
{

void surfaceFieldScaleVec3ByScalar(Vector<Vec3>& out, const Vector<scalar>& coeff)
{
    auto [outV, coeffV] = views(out, coeff);
    parallelFor(
        out.exec(),
        {0, out.size()},
        NEON_LAMBDA(const localIdx i) { outV[i] = outV[i] * coeffV[i]; },
        "surfaceField::scaleVec3ByScalar"
    );
}

} // namespace NeoN::finiteVolume::cellCentred
