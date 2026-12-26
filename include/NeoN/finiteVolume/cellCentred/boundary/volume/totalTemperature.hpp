// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/deviceFunctions.hpp"
#include "NeoN/fields/field.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/boundaryContext.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred::volumeBoundary
{

namespace detail
{

// Stagnation-to-static temperature ratio of a perfect gas,
//
//   T0/T = 1 + (gamma - 1)/2 M^2,  M^2 = |U|^2/(gamma R T) = psi |U|^2/gamma,
//
// with the compressibility psi = rho/p = 1/(R T), see e.g. NACA Report 1135, "Equations, tables,
// and charts for compressible flow" (Ames Research Staff, 1953). totalPressure raises it to the
// power gamma/(gamma - 1) for the isentropic pressure ratio p0/p.
NEON_INLINE_FUNCTION NeoN::scalar
stagnationTemperatureRatio(NeoN::scalar psi, NeoN::scalar magSqrU, NeoN::scalar gamma)
{
    return NeoN::scalar(1) + NeoN::scalar(0.5) * psi * (gamma - NeoN::scalar(1)) / gamma * magSqrU;
}

// Static temperature T0/stagnationTemperatureRatio on inflow faces (phi < 0) and T0 on outflow.
// Without flux, velocity or psi (hasFields == false) every face gets T0.
void setTotalTemperatureValue(
    Field<NeoN::scalar>& domainVector,
    std::pair<localIdx, localIdx> range,
    NeoN::scalar temp0,
    NeoN::scalar gamma,
    bool hasFields,
    View<const NeoN::scalar> boundaryFlux,
    View<const Vec3> boundaryVelocity,
    View<const NeoN::scalar> boundaryPsi
);

} // namespace detail

// totalTemperature fixes the total temperature T0 of a stream entering the domain: the static
// temperature is T0 on outflow and T0/(1 + 0.5 psi (gamma - 1)/gamma |U|^2) on inflow, the
// isentropic stagnation relation (see detail::stagnationTemperatureRatio). phi, U and psi are
// looked up by name in the BoundaryContext (dictionary keys phi, U, psi; defaults "phi", "U",
// "psi"); gamma is required. Without them the patch is a fixedValue at T0. Not modelled: a
// non-uniform T0.
template<typename ValueType>
class TotalTemperature :
    public VolumeBoundaryFactory<ValueType>::template Register<TotalTemperature<ValueType>>
{
    using Base = VolumeBoundaryFactory<ValueType>::template Register<TotalTemperature<ValueType>>;

public:

    using Base::correctBoundaryCondition;

    TotalTemperature(const UnstructuredMesh& mesh, const Dictionary& dict, localIdx patchID)
        : Base(mesh, dict, patchID, {.assignable = true, .fixesValue = true}),
          temp0_(dict.get<NeoN::scalar>("T0")), gamma_(dict.get<NeoN::scalar>("gamma")),
          phiName_(dict.contains("phi") ? dict.get<std::string>("phi") : std::string("phi")),
          uName_(dict.contains("U") ? dict.get<std::string>("U") : std::string("U")),
          psiName_(dict.contains("psi") ? dict.get<std::string>("psi") : std::string("psi"))
    {
        NF_ASSERT(gamma_ > NeoN::scalar(0), "totalTemperature: gamma must be positive");
    }

    virtual void correctBoundaryCondition(Field<ValueType>& domainVector) final
    {
        detail::setTotalTemperatureValue(
            domainVector, this->range(), temp0_, gamma_, false, {}, {}, {}
        );
    }

    virtual void
    correctBoundaryCondition(Field<ValueType>& domainVector, const BoundaryContext& ctx) final
    {
        if (!(ctx.hasSurfaceScalar(phiName_) && ctx.hasVector(uName_) && ctx.hasScalar(psiName_)))
        {
            correctBoundaryCondition(domainVector);
            return;
        }
        detail::setTotalTemperatureValue(
            domainVector,
            this->range(),
            temp0_,
            gamma_,
            true,
            ctx.surfaceScalarField(phiName_).boundaryData().value().view(),
            ctx.vectorFieldPtr(uName_).boundaryData().value().view(),
            ctx.scalarFieldPtr(psiName_).boundaryData().value().view()
        );
    }

    static std::string name() { return "totalTemperature"; }

    std::string getName() const override { return name(); }

    static std::string doc()
    {
        return "Total-temperature patch: T0 on outflow, T0/(1 + 0.5 psi (gamma-1)/gamma |U|^2) "
               "on inflow. Needs phi, U and psi in the BoundaryContext; without them it is a "
               "fixedValue at T0.";
    }

    static std::string schema() { return "none"; }

    std::unique_ptr<VolumeBoundaryFactory<ValueType>> clone() const final
    {
        return std::make_unique<TotalTemperature>(*this);
    }

private:

    NeoN::scalar temp0_;
    NeoN::scalar gamma_;
    std::string phiName_;
    std::string uName_;
    std::string psiName_;
};

} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary
