// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

#include "NeoN/fields/field.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/boundaryContext.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

namespace NeoN::finiteVolume::cellCentred::volumeBoundary
{

namespace detail
{

// Shared kernel behind totalPressure, for the incompressible form
//
//   p = p0 - 0.5 * (1 - pos0(phi)) * magSqr(U)
//
// i.e. on outflow (phi >= 0) the static pressure is the specified total pressure, and on
// inflow (phi < 0) the dynamic head 0.5*|U|^2 is subtracted so that the *total* pressure of
// the entering stream is p0. The patch is Dirichlet either way: valueFraction = 1 with
// refGrad = 0, only the value differs per face.
//
// Without a flux (hasFlux == false, the plain correctBoundaryCondition path with no
// BoundaryContext) every face is treated as outflow, degenerating to a fixedValue at p0.
// Without a velocity the dynamic head is zero, which is the same degeneration.
//
// With the compressibility psi = rho/p (hasPsi == true) the inflow faces use the compressible
// forms instead. For gamma > 1 that is the isentropic stagnation relation of a perfect gas,
// p0/p = (1 + (gamma - 1)/2 M^2)^(gamma/(gamma - 1)) with M^2 = |U|^2/(gamma R T)
// = psi |U|^2/gamma, see e.g. NACA Report 1135, "Equations, tables, and charts for
// compressible flow" (Ames Research Staff, 1953). For gamma = 1 it is p0 = p + 0.5 rho |U|^2
// with rho = psi p, i.e. p = p0/(1 + 0.5 psi |U|^2).
//
// With supersonicZeroGradient == true (subsonicSupersonicPressureOutlet) and psi and U known,
// a face with M^2 = psi |U|^2/gamma >= 1 is zero gradient (valueFraction = 0, value = owner
// cell value) on inflow and outflow, since no information travels upstream through it.
template<typename ValueType>
void setTotalPressureValue(
    Field<ValueType>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    ValueType p0,
    View<const NeoN::scalar> boundaryFlux,
    bool hasFlux,
    View<const Vec3> boundaryVelocity,
    bool hasVelocity,
    View<const NeoN::scalar> boundaryPsi = {},
    bool hasPsi = false,
    NeoN::scalar gamma = 1,
    bool supersonicZeroGradient = false
);

} // namespace detail

// totalPressure fixes the *total* pressure on a patch: the static pressure it imposes is the
// specified p0 on outflow, and p0 minus the dynamic head on inflow, so a stream entering the
// domain carries total pressure p0 (a fixedValue whose value is p0 - 0.5*|U|^2 on inflow
// faces, with the kinematic pressure p).
//
// The flux and velocity are looked up by name from the BoundaryContext passed to the
// context-aware correctBoundaryCondition overload (keys "phi" and "U", both overridable via
// the dictionary). The plain overload has neither and degenerates to a fixedValue at p0, so a
// solver that wants the dynamic head must call correctBoundaryConditions(ctx) with phi and U
// inserted.
//
// Compressible form: with the dictionary entry psi (the name of the compressibility field,
// default "none") and gamma (default 1), the inflow faces use the compressible stagnation
// relation (see detail::setTotalPressureValue); psi must be in the context, otherwise the BC
// falls back to the incompressible form.
//
// Not modelled: the rho variant and a time-varying p0.
template<typename ValueType>
class TotalPressure :
    public VolumeBoundaryFactory<ValueType>::template Register<TotalPressure<ValueType>>
{
    using Base = VolumeBoundaryFactory<ValueType>::template Register<TotalPressure<ValueType>>;

public:

    using Base::correctBoundaryCondition;

    // assignable = true: the value is recomputed on every correctBoundaryCondition, so a
    // downstream overwrite is reversible. fixesValue = true: the patch is Dirichlet on every
    // face, which is what the pressure equation needs to pin its datum here.
    TotalPressure(const UnstructuredMesh& mesh, const Dictionary& dict, localIdx patchID)
        : Base(mesh, dict, patchID, {.assignable = true, .fixesValue = true}), mesh_(mesh),
          p0_(dict.get<ValueType>("p0")), // required: an omitted datum is a case-setup error
          phiName_(dict.contains("phi") ? dict.get<std::string>("phi") : std::string("phi")),
          uName_(dict.contains("U") ? dict.get<std::string>("U") : std::string("U")),
          psiName_(dict.contains("psi") ? dict.get<std::string>("psi") : std::string("none")),
          gamma_(dict.contains("gamma") ? dict.get<NeoN::scalar>("gamma") : NeoN::scalar(1))
    {}

    // No context => no flux or velocity: a plain fixedValue at p0.
    virtual void correctBoundaryCondition(Field<ValueType>& domainVector) final
    {
        detail::setTotalPressureValue(
            domainVector,
            mesh_,
            this->range(),
            p0_,
            View<const NeoN::scalar> {},
            false,
            View<const Vec3> {},
            false
        );
    }

    // Context-aware: subtract the dynamic head on inflow faces.
    virtual void
    correctBoundaryCondition(Field<ValueType>& domainVector, const BoundaryContext& ctx) final
    {
        const bool hasFlux = ctx.hasSurfaceScalar(phiName_);
        const bool hasVelocity = ctx.hasVector(uName_);

        const bool hasPsi = psiName_ != "none" && ctx.hasScalar(psiName_);

        detail::setTotalPressureValue(
            domainVector,
            mesh_,
            this->range(),
            p0_,
            hasFlux ? ctx.surfaceScalarField(phiName_).boundaryData().value().view()
                    : View<const NeoN::scalar> {},
            hasFlux,
            hasVelocity ? ctx.vectorFieldPtr(uName_).boundaryData().value().view()
                        : View<const Vec3> {},
            hasVelocity,
            hasPsi ? ctx.scalarFieldPtr(psiName_).boundaryData().value().view()
                   : View<const NeoN::scalar> {},
            hasPsi,
            gamma_
        );
    }

    static std::string name() { return "totalPressure"; }

    std::string getName() const override { return name(); }

    static std::string doc()
    {
        return "Total-pressure patch: static pressure p0 on outflow, p0 minus the dynamic "
               "head 0.5*magSqr(U) on inflow, so the entering stream carries total pressure "
               "p0. Needs phi and U in the BoundaryContext; without them it is a fixedValue "
               "at p0. With psi (and gamma) given, inflow faces use the isentropic stagnation "
               "relation p0/(1 + 0.5 psi (gamma-1)/gamma |U|^2)^(gamma/(gamma-1)), or "
               "p0/(1 + 0.5 psi |U|^2) for gamma = 1.";
    }

    static std::string schema() { return "none"; }

    std::unique_ptr<VolumeBoundaryFactory<ValueType>> clone() const final
    {
        return std::make_unique<TotalPressure>(*this);
    }

private:

    const UnstructuredMesh& mesh_;
    ValueType p0_;
    std::string phiName_;
    std::string uName_;
    std::string psiName_;
    NeoN::scalar gamma_;
};

} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary
