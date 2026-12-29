// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/dsl/operator.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/loopStrategy.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief res = operatorScaling / V * sum_f flux_f, with +flux for the owner and -flux for the
 * neighbour of an internal face and +flux for the owner of a boundary face
 */
template<typename ValueType>
void surfaceIntegrate(
    const Executor& exec,
    const UnstructuredMesh& mesh,
    const LoopStrategy loopStrategy,
    View<const ValueType> flux,
    View<const ValueType> bFlux,
    View<ValueType> res,
    const dsl::Coeff operatorScaling
);

/* @brief the same from mesh views, always faceBased (it has no mesh for the cell-to-face
 * stencil); kept for callers such as NeoFOAM, prefer the overload taking the mesh
 */
template<typename ValueType>
void surfaceIntegrate(
    const Executor& exec,
    localIdx nInternalFaces,
    View<const label> internalFaceNeighbors,
    View<const label> internalFaceOwners,
    View<const label> boundaryFaceOwners,
    View<const ValueType> flux,
    View<const ValueType> bFlux,
    View<const scalar> v,
    View<ValueType> res,
    const dsl::Coeff operatorScaling
);

template<typename ValueType>
class SurfaceIntegrate
{

public:

    using VectorValueType = ValueType;

    SurfaceIntegrate(const SurfaceField<ValueType>& flux)
        : flux_(flux), type_(dsl::Operator::Type::Explicit), coeffs_(1.0),
          loopStrategy_(DEFAULT_LOOP_STRATEGY) {};

    SurfaceIntegrate(const SurfaceIntegrate& surfaceIntegrate)
        : flux_(surfaceIntegrate.flux_), type_(surfaceIntegrate.type_),
          coeffs_(surfaceIntegrate.coeffs_), loopStrategy_(surfaceIntegrate.loopStrategy_) {};


    /* @brief takes the top-level strategy entry of an fvSchemes dictionary */
    void read(const Input& input)
    {
        if (std::holds_alternative<Dictionary>(input))
        {
            loopStrategy_ = readLoopStrategy(std::get<Dictionary>(input));
        }
    }

    void explicitOperation(Vector<ValueType>& source) const
    {
        NeoN::Vector<ValueType> tmpsource(source.exec(), source.size(), zero<ValueType>());
        const auto operatorScaling = this->getCoefficient();

        const UnstructuredMesh& mesh = flux_.mesh();
        const auto exec = flux_.exec();

        surfaceIntegrate<ValueType>(
            exec,
            mesh,
            loopStrategy_,
            this->flux_.internalVector().view(),
            this->flux_.boundaryData().value().view(),
            tmpsource.view(),
            operatorScaling
        );
        source += tmpsource;
    }

    const Executor& exec() const { return flux_.exec(); }

    dsl::Coeff& getCoefficient() { return coeffs_; }

    const dsl::Coeff& getCoefficient() const { return coeffs_; }

    dsl::Operator::Type getType() const { return type_; }

    std::string getName() const { return "SurfaceIntegrate"; }

    Dictionary getConfig() const { return {}; }

private:

    const SurfaceField<ValueType>& flux_;
    dsl::Operator::Type type_;
    dsl::Coeff coeffs_;
    LoopStrategy loopStrategy_;
};


} // namespace NeoN
