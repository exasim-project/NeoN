// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/dsl/operator.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoN::finiteVolume::cellCentred
{


namespace detail
{
/* @brief Sp / SuSp contributions of a source term to a scalar matrix with a ValueType
 * right-hand side, see SourceTerm::implicitOperation. Defined in sourceTerm.cpp for Vec3. */
template<typename ValueType>
void sourceTermScalarMatrix(
    la::LinearSystem<scalar, ValueType>& ls,
    const VolumeField<scalar>& spCoeff,
    const VolumeField<ValueType>& field,
    const dsl::Coeff operatorScaling,
    bool suSp
);
} // namespace detail

template<typename ValueType>
class SourceTerm : public dsl::OperatorMixin<VolumeField<ValueType>>
{

public:

    using VectorValueType = ValueType;

    // Sp: source += scaling * coefficients * field  (implicit or explicit).
    // With suSp = true this is instead the sign-aware SuSp split: the
    // positive part of the coefficient is treated implicitly (added to the
    // diagonal) and the negative part explicitly (added to the rhs using the
    // current field), so a coefficient of either sign keeps the matrix diagonally
    // dominant. Used by the kOmegaSST cross-diffusion / dilatation terms.
    SourceTerm(
        dsl::Operator::Type termType,
        const VolumeField<scalar>& coefficients,
        const VolumeField<ValueType>& field,
        bool suSp = false
    );

    // Su: source += scaling * coefficients  (explicit only)
    SourceTerm(dsl::Operator::Type termType, VolumeField<ValueType>& coefficients);

    ~SourceTerm();

    void explicitOperation(Vector<ValueType>& source) const;

    void implicitOperation(la::LinearSystem<ValueType>& ls) const;

    /* Scalar-matrix / ValueType-rhs (segregated vector-solve) form, the one the DSL assembles a
     * momentum equation in: the coefficient is the same for every component, so the Sp and SuSp
     * contributions go on the shared scalar diagonal. */
    template<typename U = ValueType>
        requires(!std::is_same_v<U, scalar>)
    void implicitOperation(la::LinearSystem<scalar, U>& ls) const
    {
        if (!spCoeff_)
        {
            NF_ERROR_EXIT("Not implemented");
        }
        detail::sourceTermScalarMatrix<U>(
            ls, *spCoeff_, this->field_, this->getCoefficient(), suSp_
        );
    }

    void read(const Input&) {}

    std::string getName() const { return "sourceTerm"; }


    Dictionary getConfig() const { return {}; }

private:

    // Non-null for Sp mode. Null for Su mode (field_ from mixin IS the coefficient).
    const VolumeField<scalar>* spCoeff_;

    // When true (and spCoeff_ non-null) the implicit assembly uses the SuSp sign split.
    bool suSp_;
};


} // namespace NeoN::finiteVolume::cellCentred
