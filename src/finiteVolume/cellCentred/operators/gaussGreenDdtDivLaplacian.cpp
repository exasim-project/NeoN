// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>
#include <string>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/database/oldTimeCollection.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDdtDivLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDivLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/segmentedVector.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/meshIterationStrategies.hpp"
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

/* @brief BDF1 ddt and the internal faces of the upwind div and the laplacian in one cell loop */
template<typename ValueType>
static void computeDdtDivLapImplCell(
    la::LinearSystem<ValueType>& ls,
    scalar dt,
    const VolumeField<ValueType>& u,
    const SurfaceField<scalar>& phi,
    const SurfaceField<scalar>& gamma,
    const FaceNormalGradient<ValueType>& faceNormalGradient,
    const dsl::Coeff coeffA,
    const dsl::Coeff coeffB,
    std::shared_ptr<la::CellBasedIterator> iterator
)
{
    const auto exec = ls.exec();
    const UnstructuredMesh& mesh = phi.mesh();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    auto cellBasedData = iterator->getCellBasedData();
    NF_ASSERT(
        cellBasedData != nullptr,
        "CellBasedData not initialized - call setComputeCellBasedData before invoking the "
        "cell-based kernel"
    );
    auto [cellFacesValues, cellFacesSegments] = cellBasedData->cellFaces.views();
    auto faceSignV = cellBasedData->faceSign.view();
    auto matrixColumnIdxV = cellBasedData->matrixColumnIdx.view();

    const auto [phiV, gammaV, deltaV, magFaceAreaV, vol] = views(
        phi.internalVector(),
        gamma.internalVector(),
        faceNormalGradient.deltaCoeffs().internalVector(),
        mesh.faceAreas(),
        mesh.cellVolumes()
    );

    const auto oldVector = oldTime(u).internalVector().view();
    auto [rhs, values] = views(ls.rhs(), ls.matrix().values());

    // BDF1: ddt contributes V/dt to the diagonal and V/dt * u_old to the rhs
    const scalar a0a1 = 1.0 / dt;

    parallelFor(
        exec,
        {0, iterator->size()},
        NEON_LAMBDA(const localIdx celli) {
            // DDT contribution: \int_V du/dt dV ~ V/dt * (u^{n+1} - u^n)
            const auto ddtCoeff = a0a1 * vol[celli];
            auto diagValue = ddtCoeff * one<ValueType>();
            rhs[celli] += ddtCoeff * oldVector[celli];

            // Div + Laplacian contributions, looping over the faces of this cell
            const auto numFaces = cellFacesSegments[celli + 1] - cellFacesSegments[celli];
            const auto startIdx = cellFacesSegments[celli];
            const auto cellCoeffA = coeffA[celli];
            const auto cellCoeffB = coeffB[celli];

            for (localIdx i = 0; i < numFaces; ++i)
            {
                const auto faceIdx = cellFacesValues[startIdx + i];
                const auto sign = faceSignV[startIdx + i];

                // upwind weight: 1 if flux leaves owner (flux > 0), 0 otherwise
                const auto flux = phiV[faceIdx];
                const auto w = (flux >= 0) ? scalar(1) : scalar(0);

                // Laplacian face coefficient: δ_f · γ_f · |S_f|
                const auto fluxLap = deltaV[faceIdx] * gammaV[faceIdx] * magFaceAreaV[faceIdx];

                ValueType offDiag;
                ValueType diagContrib;

                if (sign > 0) // celli is owner: off-diagonal is upper triangular entry
                {
                    offDiag =
                        (flux * (1.0 - w) * cellCoeffA + fluxLap * cellCoeffB) * one<ValueType>();
                    diagContrib = (flux * w * cellCoeffA - fluxLap * cellCoeffB) * one<ValueType>();
                }
                else // celli is neighbor: off-diagonal is lower triangular entry
                {
                    offDiag = (-flux * w * cellCoeffA + fluxLap * cellCoeffB) * one<ValueType>();
                    diagContrib =
                        (-flux * (1.0 - w) * cellCoeffA - fluxLap * cellCoeffB) * one<ValueType>();
                }

                values[matrixColumnIdxV[startIdx + i]] += offDiag;
                diagValue += diagContrib;
            }

            values[ma.diagIdx(celli)] += diagValue;
        },
        "GaussGreenDdtDivLaplacian::cellLoop"
    );
}

/* @brief BDF1 ddt alone, for the face-based iteration */
template<typename ValueType>
static void
computeDdtImpl(la::LinearSystem<ValueType>& ls, scalar dt, const VolumeField<ValueType>& u)
{
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    // the owned cells, the matrix rows
    const auto oldVector = oldTime(u).ownedView();
    const auto vol = u.mesh().cellVolumes().view();
    auto [rhs, values] = views(ls.rhs(), ls.matrix().values());
    const scalar a0a1 = 1.0 / dt;

    parallelFor(
        ls.exec(),
        {0, oldVector.size()},
        NEON_LAMBDA(const localIdx celli) {
            const auto ddtCoeff = a0a1 * vol[celli];
            values[ma.diagIdx(celli)] += ddtCoeff * one<ValueType>();
            rhs[celli] += ddtCoeff * oldVector[celli];
        },
        "GaussGreenDdtDivLaplacian::ddt"
    );
}

template<typename ValueType>
void GaussGreenDdtDivLaplacian<ValueType>::implicitOperation(
    la::LinearSystem<ValueType>& ls, scalar /*t*/, scalar dt
) const
{
    const auto& u = this->getVector();
    if (auto* cellIter = dynamic_cast<la::CellBasedIterator*>(ls.getMeshIterator()->get().get()))
    {
        if (!cellIter->getCellBasedData())
        {
            cellIter->setComputeCellBasedData(
                u.mesh(), ls.matrix().sparsity(), ls.faceToMatrixAddress()
            );
        }
        computeDdtDivLapImplCell(
            ls,
            dt,
            u,
            flux_,
            gamma_,
            *faceNormalGradient_,
            coeffA_,
            coeffB_,
            std::dynamic_pointer_cast<la::CellBasedIterator>(ls.getMeshIterator()->get())
        );
    }
    else
    {
        computeDdtImpl(ls, dt, u);
    }
    // the processor faces (and the internal ones without the cell kernel) and the physical
    // boundary, as in GaussGreenDivLaplacian
    computeDivLaplacianFacesImpl(ls, flux_, gamma_, *faceNormalGradient_, coeffA_, coeffB_);
    computeLaplacianNonOrthCorrImpl(ls, gamma_, u, coeffB_, *faceNormalGradient_);
    computeDivLaplacianBoundImpl(
        ls, u, flux_, gamma_, *divSurfaceInterpolation_, *faceNormalGradient_, coeffA_, coeffB_
    );
}

template class GaussGreenDdtDivLaplacian<scalar>;
template class GaussGreenDdtDivLaplacian<Vec3>;

} // namespace NeoN::finiteVolume::cellCentred
