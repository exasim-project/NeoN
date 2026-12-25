// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/database/fieldCollection.hpp"
#include "NeoN/core/database/oldTimeCollection.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/fields/field.hpp"
#include "NeoN/timeIntegration/timeIntegration.hpp"

namespace NeoN::timeIntegration
{

template<typename SolutionVectorType>
class ForwardEuler :
    public TimeIntegratorBase<SolutionVectorType>::template Register<
        ForwardEuler<SolutionVectorType>>
{

public:

    using ValueType = typename SolutionVectorType::VectorValueType;
    using Base =
        TimeIntegratorBase<SolutionVectorType>::template Register<ForwardEuler<SolutionVectorType>>;

    ForwardEuler(const Dictionary& schemeDict, const Dictionary& solutionDict)
        : Base(schemeDict, solutionDict)
    {}

    static std::string name() { return "forwardEuler"; }

    static std::string doc() { return "first order explicit time integration method"; }

    static std::string schema() { return "none"; }

    void solve(
        dsl::Expression<ValueType>& eqn, SolutionVectorType& solutionVector, scalar t, scalar dt
    ) override
    {
        // the owned cells, correctBoundaryConditions() below fills the ghost cells
        const auto nOwned = solutionVector.nOwned();
        auto source =
            Vector<ValueType>(eqn.exec(), static_cast<sizeType>(nOwned), zero<ValueType>());

        // spatial explicit operators
        eqn.explicitOperation(source);

        // temporal explicit operators (ddt explicit evaluation)
        eqn.explicitOperation(source, t, dt);

        SolutionVectorType& oldSolutionVector =
            NeoN::finiteVolume::cellCentred::oldTime(solutionVector);

        const auto updated = take(oldSolutionVector.internalVector(), {0, nOwned}) - source * dt;
        setContainer(solutionVector.internalVector(), updated.view(), {0, nOwned});
        solutionVector.correctBoundaryConditions();

        fence(eqn.exec());
    };

    std::unique_ptr<TimeIntegratorBase<SolutionVectorType>> clone() const override
    {
        return std::make_unique<ForwardEuler>(*this);
    }
};


} // namespace NeoN
