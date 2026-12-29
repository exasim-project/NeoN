// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <utility>
#include <variant>

#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/divOperator.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoN
{
class UnstructuredMesh;
namespace finiteVolume
{
namespace cellCentred
{
template<typename ValueType>
class SurfaceField;
} // namespace cellCentred
} // namespace finiteVolume
template<typename ValueType>
class Vector;
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

/* @brief Bounded convection div scheme wrapper.
 *
 * Mirrors OpenFOAM's Foam::fv::boundedConvectionScheme: wraps an inner div
 * scheme and adds an Sp-style correction proportional to the local
 * continuity error, -fvc::surfaceIntegrate(faceFlux) * psi (explicit) or
 * -fvm::Sp(fvc::surfaceIntegrate(faceFlux), psi) (implicit).
 *
 * Reads as `bounded <innerScheme...>`, e.g. `bounded Gauss upwind`.
 */
template<typename FieldValueType, typename AssemblyType = FieldValueType>
class BoundedDiv :
    public DivOperatorFactory<FieldValueType, AssemblyType>::template Register<
        BoundedDiv<FieldValueType, AssemblyType>>
{
    using Base = typename DivOperatorFactory<FieldValueType, AssemblyType>::template Register<
        BoundedDiv<FieldValueType, AssemblyType>>;

public:

    static std::string name() { return "bounded"; }

    static std::string doc()
    {
        return "Bounded convection scheme wrapper. Reads `bounded <inner>` "
               "and adds -fvm::Sp(surfaceIntegrate(faceFlux), psi) to the inner "
               "scheme's discretisation so continuity-error noise can't push "
               "ψ negative cell-to-cell.";
    }

    static std::string schema() { return "none"; }

    BoundedDiv(const Executor& exec, const UnstructuredMesh& mesh, const Input& inputs);

    void
    div(VolumeField<FieldValueType>& divPhi,
        const SurfaceField<scalar>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::Coeff operatorScaling) const override;

    void
    div(Vector<FieldValueType>& divPhi,
        const SurfaceField<scalar>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::Coeff operatorScaling) const override;

    void
    div(la::LinearSystem<AssemblyType, FieldValueType>& ls,
        const SurfaceField<scalar>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::Coeff operatorScaling) const override;

    VolumeField<FieldValueType>
    div(const SurfaceField<scalar>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::Coeff operatorScaling) const override;

    /* @brief sets the loop strategy of this wrapper and of the inner scheme */
    void setLoopStrategy(LoopStrategy strategy) override;

    std::unique_ptr<DivOperatorFactory<FieldValueType, AssemblyType>> clone() const override;

private:

    /* @brief Wraps an already-built inner div scheme, used by clone(). */
    BoundedDiv(
        const Executor& exec,
        const UnstructuredMesh& mesh,
        std::unique_ptr<DivOperatorFactory<FieldValueType, AssemblyType>> inner
    );

    std::unique_ptr<DivOperatorFactory<FieldValueType, AssemblyType>> inner_;
};

/* @brief Applies the bounded-convection Sp diagonal correction,
 * A[i,i] -= (sum of faceFlux over cell i) * scaling[i], over internal,
 * physical-boundary and processor-boundary faces to an already-assembled
 * linear system.
 */
template<typename FieldValueType, typename AssemblyType = FieldValueType>
void applyBoundedDivDiagonal(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<scalar>& faceFlux,
    const UnstructuredMesh& mesh,
    const dsl::Coeff scaling,
    const LoopStrategy loopStrategy
);

extern template class BoundedDiv<scalar>;
extern template class BoundedDiv<Vec3>;
extern template class BoundedDiv<Vec3, scalar>;

} // namespace NeoN::finiteVolume::cellCentred
