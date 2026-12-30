// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>
#include <stdexcept>
#include <utility>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/sourceTerm.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/dsl/operator.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/linearAlgebra/csrSparsityPattern.hpp"
#include "NeoN/linearAlgebra/faceToMatrixAddress.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/matrix.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
SourceTerm<ValueType>::~SourceTerm()
{}

template<typename ValueType>
SourceTerm<ValueType>::SourceTerm(
    dsl::Operator::Type termType,
    const VolumeField<scalar>& coefficients,
    const VolumeField<ValueType>& field,
    bool suSp
)
    : dsl::OperatorMixin<VolumeField<ValueType>>(field.exec(), dsl::Coeff {1.0}, field, termType),
      spCoeff_(&coefficients), suSp_(suSp) {};

template<typename ValueType>
SourceTerm<ValueType>::SourceTerm(
    dsl::Operator::Type termType, VolumeField<ValueType>& coefficients
)
    : dsl::OperatorMixin<VolumeField<ValueType>>(
        coefficients.exec(), dsl::Coeff {1.0}, coefficients, termType
    ),
      spCoeff_(nullptr), suSp_(false) {};

template<typename ValueType>
void SourceTerm<ValueType>::explicitOperation(Vector<ValueType>& source) const
{
    // a field of another mesh would be read out of bounds below
    if (this->field_.internalVector().size() != source.size()
        || (spCoeff_ && spCoeff_->internalVector().size() != source.size()))
    {
        throw std::invalid_argument(
            "sourceTerm: the source field must have one value per cell of the assembled system"
        );
    }
    auto operatorScaling = this->getCoefficient();
    if (spCoeff_)
    {
        // Sp: source += scaling * spCoeff * field
        auto [sourceView, fieldView, coeff] =
            views(source, this->field_.internalVector(), spCoeff_->internalVector());
        NeoN::parallelFor(
            source.exec(),
            source.range(),
            NEON_LAMBDA(const localIdx celli) {
                sourceView[celli] += operatorScaling[celli] * coeff[celli] * fieldView[celli];
            },
            "Sp::explicitOperation"
        );
    }
    else
    {
        // Su: source += scaling * coeff  (field_ IS the coefficient for Su)
        auto [sourceView, coeff] = views(source, this->field_.internalVector());
        NeoN::parallelFor(
            source.exec(),
            source.range(),
            NEON_LAMBDA(const localIdx celli) {
                sourceView[celli] += operatorScaling[celli] * coeff[celli];
            },
            "Su::explicitOperation"
        );
    }
}

template<typename ValueType>
void SourceTerm<ValueType>::implicitOperation(la::LinearSystem<ValueType>& ls) const
{
    if (!spCoeff_)
    {
        NF_ERROR_EXIT("Not implemented");
    }
    const auto operatorScaling = this->getCoefficient();
    const auto vol = spCoeff_->mesh().cellVolumes().view();
    const auto [coeff] = views(spCoeff_->internalVector());
    auto values = ls.matrix().values().view();
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    if (suSp_)
    {
        // SuSp: the positive part of the coefficient goes implicitly on the diagonal, the
        // negative part explicitly to the rhs using the current field:
        //   diag += V*max(c,0);  source -= V*min(c,0)*field
        //
        // The split is taken on the RAW coefficient and the expression scaling is applied
        // to the result, so the assembled contribution stays linear in that scaling — the
        // same property every other operator has. Splitting the already-scaled product
        // instead would make a negative scaling swap the implicit and explicit branches
        // rather than negate the split term, so `susp(c, phi) - susp(c, phi)` would not
        // cancel (expression subtraction sets the scaling to -1, see dsl/expression.hpp).
        auto rhs = ls.rhs().view();
        const auto [fieldView] = views(this->field_.internalVector());
        NeoN::parallelFor(
            ls.exec(),
            {0, coeff.size()},
            NEON_LAMBDA(const localIdx celli) {
                const scalar c = coeff[celli];
                const scalar cPos = c > scalar(0) ? c : scalar(0);
                const scalar cNeg = c < scalar(0) ? c : scalar(0);
                const scalar scaling = operatorScaling[celli];
                values[ma.diagIdx(celli)] += scaling * cPos * vol[celli] * one<ValueType>();
                rhs[celli] += -scaling * cNeg * vol[celli] * fieldView[celli];
            },
            "SuSp::implicitOperation"
        );
        return;
    }

    // Sp implicit: diagonal += scaling * spCoeff * volume
    NeoN::parallelFor(
        ls.exec(),
        {0, coeff.size()},
        NEON_LAMBDA(const localIdx celli) {
            values[ma.diagIdx(celli)] +=
                operatorScaling[celli] * coeff[celli] * vol[celli] * one<ValueType>();
        },
        "Sp::implicitOperation"
    );
}


// instantiate the template class
namespace detail
{
template<typename ValueType>
void sourceTermScalarMatrix(
    la::LinearSystem<scalar, ValueType>& ls,
    const VolumeField<scalar>& spCoeff,
    const VolumeField<ValueType>& field,
    const dsl::Coeff operatorScaling,
    bool suSp
)
{
    const auto vol = spCoeff.mesh().cellVolumes().view();
    const auto coeff = spCoeff.internalVector().view();
    auto values = ls.matrix().values().view();
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    auto rhs = ls.rhs().view();
    const auto fieldView = field.internalVector().view();
    NeoN::parallelFor(
        ls.exec(),
        {0, coeff.size()},
        NEON_LAMBDA(const localIdx celli) {
            const scalar c = coeff[celli];
            const scalar scaling = operatorScaling[celli];
            if (suSp)
            {
                const scalar cPos = c > scalar(0) ? c : scalar(0);
                const scalar cNeg = c < scalar(0) ? c : scalar(0);
                values[ma.diagIdx(celli)] += scaling * cPos * vol[celli];
                rhs[celli] += -scaling * cNeg * vol[celli] * fieldView[celli];
            }
            else
            {
                values[ma.diagIdx(celli)] += scaling * c * vol[celli];
            }
        },
        "Sp::implicitOperationScalarMtx"
    );
}

template void sourceTermScalarMatrix<Vec3>(
    la::LinearSystem<scalar, Vec3>&,
    const VolumeField<scalar>&,
    const VolumeField<Vec3>&,
    const dsl::Coeff,
    bool
);
} // namespace detail

template class SourceTerm<scalar>;
template class SourceTerm<Vec3>;
};
