// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>
#include <string>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/database/oldTimeCollection.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDdtDivLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDivLaplacian.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{
namespace finiteVolume
{
namespace cellCentred
{
template<typename ValueType>
class FaceNormalGradient;
template<typename ValueType>
class VolumeField;
} // namespace cellCentred
} // namespace finiteVolume
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void GaussGreenDdtDivLaplacian<ValueType>::implicitOperation(
    la::LinearSystem<ValueType>& ls, scalar /*t*/, scalar dt
) const
{
    const auto exec = ls.exec();
    const UnstructuredMesh& mesh = flux_.mesh();
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto vol = mesh.cellVolumes().view();
    const auto oldVector = oldTime(this->getVector()).internalVector().view();
    auto [rhs, values] = views(ls.rhs(), ls.matrix().values());

    // BDF1: ddt contributes V/dt to the diagonal and V/dt * u_old to the rhs
    const scalar a0a1 = 1.0 / dt;
    parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx celli) {
            // DDT contribution: \int_V du/dt dV ~ V/dt * (u^{n+1} - u^n)
            const auto ddtCoeff = a0a1 * vol[celli];
            values[ma.diagIdx(celli)] += ddtCoeff * one<ValueType>();
            rhs[celli] += ddtCoeff * oldVector[celli];
        },
        "GaussGreenDdtDivLaplacian::ddt"
    );

    computeDivLaplacianIntImpl(
        ls, flux_, gamma_, *faceNormalGradient_, coeffA_, coeffB_, loopStrategy_
    );
    computeLaplacianNonOrthCorrImpl(
        ls, gamma_, this->getVector(), coeffB_, *faceNormalGradient_, loopStrategy_
    );
}

template class GaussGreenDdtDivLaplacian<scalar>;
template class GaussGreenDdtDivLaplacian<Vec3>;

} // namespace NeoN::finiteVolume::cellCentred
