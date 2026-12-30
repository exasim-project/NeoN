// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/error.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volume/totalPressure.hpp"

namespace NeoN::finiteVolume::cellCentred::volumeBoundary
{

// subsonicSupersonicPressureOutlet: a pressure condition for patches crossed by flow of any Mach
// number. With c^2 = gamma/psi (psi = rho/p, so c^2 = gamma R T for a perfect gas), per face:
//
//   subsonic   (|U| < c):  the total pressure p0, i.e. p0 on outflow and the isentropic
//                          stagnation relation p0/(1 + 0.5 psi (gamma - 1)/gamma |U|^2)^(gamma/
//                          (gamma - 1)) on inflow, as totalPressure with psi and gamma
//   supersonic (|U| >= c): zero gradient, since no information travels upstream through the face
//
// The zero gradient is the right condition on a supersonic outflow face only; a supersonic inflow
// face would need every quantity prescribed. phi, U and psi are looked up by name in the
// BoundaryContext (dictionary keys phi, U and psi; defaults "phi", "U" and "psi"); gamma is a
// required dictionary entry, as in totalTemperature. Without a context the patch is a fixedValue
// at p0; a context without phi, U or psi is an error. Not modelled: a non-uniform p0 or gamma.
//
// References:
// - The condition itself (a mixed outlet condition: free outflow where the Mach number is >= 1,
//   the total pressure of the ambient medium otherwise; section 6.11 and table 7, supersonic
//   nozzle jet): M.V. Kraposhin, "Study of capabilities of hybrid scheme for advection terms
//   approximation in mathematical models of compressible flows", Proceedings of ISP RAS 28(3)
//   (2016) 267-326, doi:10.15514/ISPRAS-2016-28(3)-16
// - Choice of the condition by the number of incoming characteristics (static pressure prescribed
//   at a subsonic outflow, every quantity extrapolated at a supersonic one): J. Blazek,
//   "Computational Fluid Dynamics: Principles and Applications", 3rd ed., Butterworth-Heinemann,
//   2015, chapter 8 "Boundary Conditions", doi:10.1016/B978-0-08-099995-1.00008-7
// - Isentropic stagnation relation: NACA Report 1135, "Equations, tables, and charts for
//   compressible flow" (Ames Research Staff, 1953)
// - The all-Mach pressure-based solver this condition is meant for, and c = sqrt(gamma R T)
//   (eq. 8) with psi = 1/(R T) (eq. 14), i.e. c^2 = gamma/psi: M. Kraposhin, A. Bovtrikova,
//   S. Strijhak, "Adaptation of Kurganov-Tadmor numerical scheme for applying in combination with
//   the PISO method in numerical simulation of flows in a wide range of Mach numbers", Procedia
//   Computer Science 66 (2015) 43-52, doi:10.1016/j.procs.2015.11.007
template<typename ValueType>
class SubsonicSupersonicPressureOutlet :
    public VolumeBoundaryFactory<ValueType>::template Register<
        SubsonicSupersonicPressureOutlet<ValueType>>
{
    using Base = VolumeBoundaryFactory<ValueType>::template Register<
        SubsonicSupersonicPressureOutlet<ValueType>>;

public:

    using Base::correctBoundaryCondition;

    // fixesValue = false: supersonic faces are zero gradient.
    SubsonicSupersonicPressureOutlet(
        const UnstructuredMesh& mesh, const Dictionary& dict, localIdx patchID
    )
        : Base(mesh, dict, patchID, {.assignable = true, .fixesValue = false}), mesh_(mesh),
          p0_(dict.get<ValueType>("p0")),
          phiName_(dict.contains("phi") ? dict.get<std::string>("phi") : std::string("phi")),
          uName_(dict.contains("U") ? dict.get<std::string>("U") : std::string("U")),
          psiName_(dict.contains("psi") ? dict.get<std::string>("psi") : std::string("psi")),
          gamma_(dict.get<NeoN::scalar>("gamma"))
    {
        NF_ASSERT(
            gamma_ > NeoN::scalar(0), "subsonicSupersonicPressureOutlet: gamma must be positive"
        );
    }

    // No context => no flux, velocity or psi: a plain fixedValue at p0.
    virtual void correctBoundaryCondition(Field<ValueType>& domainVector) final
    {
        detail::setTotalPressureValue(
            domainVector, mesh_, this->range(), p0_, {}, false, {}, false
        );
    }

    virtual void
    correctBoundaryCondition(Field<ValueType>& domainVector, const BoundaryContext& ctx) final
    {
        if (!(ctx.hasSurfaceScalar(phiName_) && ctx.hasVector(uName_) && ctx.hasScalar(psiName_)))
        {
            NF_THROW(
                "subsonicSupersonicPressureOutlet needs the fields '"
                << phiName_ << "', '" << uName_ << "' and '" << psiName_
                << "' in the BoundaryContext"
            );
        }
        detail::setTotalPressureValue(
            domainVector,
            mesh_,
            this->range(),
            p0_,
            ctx.surfaceScalarField(phiName_).boundaryData().value().view(),
            true,
            ctx.vectorFieldPtr(uName_).boundaryData().value().view(),
            true,
            ctx.scalarFieldPtr(psiName_).boundaryData().value().view(),
            true,
            gamma_,
            true
        );
    }

    static std::string name() { return "subsonicSupersonicPressureOutlet"; }

    std::string getName() const override { return name(); }

    static std::string doc()
    {
        return "Total pressure p0 on subsonic faces (isentropic stagnation relation on inflow), "
               "zero gradient on supersonic faces (|U| >= c, c^2 = gamma/psi). Needs phi, U and "
               "psi in the BoundaryContext and gamma in the dictionary; without a context it is "
               "a fixedValue at p0.";
    }

    static std::string schema() { return "none"; }

    std::unique_ptr<VolumeBoundaryFactory<ValueType>> clone() const final
    {
        return std::make_unique<SubsonicSupersonicPressureOutlet>(*this);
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
