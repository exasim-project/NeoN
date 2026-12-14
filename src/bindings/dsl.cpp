// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/operators.h>

#include <stdexcept>

#include "NeoN/dsl/equation.hpp"
#include "NeoN/dsl/expression.hpp"
#include "NeoN/dsl/spatialOperator.hpp"
#include "NeoN/dsl/temporalOperator.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/dsl/explicit.hpp"
#include "NeoN/dsl/solver.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "bindings.hpp"

#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDiv.hpp" // these are required for registration
#include "NeoN/finiteVolume/cellCentred/operators/boundedDiv.hpp" // these are required for registration
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp" // these are required for registration
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp" // these are required for registration
#include "NeoN/finiteVolume/cellCentred/interpolation/linearUpwind.hpp" // these are required for registration
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/uncorrected.hpp" // these are required for registration
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/corrected.hpp" // these are required for registration
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.hpp" // these are required for registration

// TODO(operator-registration workaround): drop this once the runtime-selection registry is shared
// across shared objects (e.g. exporting the factory table with default visibility). The operators
// above are declared `extern template`, so simply including the headers does NOT instantiate them
// here and their self-registration only fires in libNeoN. The `_neon` module is compiled
// `-fvisibility=hidden`, giving it a private, empty copy of the factory's lookup table, so scheme
// resolution at assembly time (e.g. "Gauss" for div/laplacian) aborts with "Could not find
// constructor for Gauss". Forcing explicit instantiation here runs the self-registration inside
// `_neon` so its table is populated.
namespace NeoN::finiteVolume::cellCentred
{
template class GaussGreenDiv<scalar>;
template class GaussGreenDiv<Vec3>;
template class GaussGreenDiv<Vec3, scalar>;
template class BoundedDiv<scalar>;
template class BoundedDiv<Vec3>;
template class BoundedDiv<Vec3, scalar>;
template class GaussGreenLaplacian<scalar>;
template class GaussGreenLaplacian<Vec3>;
template class GaussGreenLaplacian<Vec3, scalar>;
} // namespace NeoN::finiteVolume::cellCentred

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::dsl
{
template<typename ValueType>
Expression<ValueType> operator+(Expression<ValueType> lhs, const TemporalOperator<ValueType>& rhs)
{
    lhs.addOperator(rhs);
    return lhs;
}
template<typename ValueType>
Expression<ValueType> operator+(const TemporalOperator<ValueType>& lhs, Expression<ValueType> rhs)
{
    rhs.addOperator(lhs);
    return rhs;
}
template<typename ValueType>
Expression<ValueType> operator+(const SpatialOperator<ValueType>& lhs, Expression<ValueType> rhs)
{
    rhs.addOperator(lhs);
    return rhs;
}
template<typename ValueType>
Expression<ValueType> operator-(Expression<ValueType> lhs, const TemporalOperator<ValueType>& rhs)
{
    lhs.addOperator(scalar(-1.0) * rhs);
    return lhs;
}
template<typename ValueType>
Expression<ValueType>
operator-(const TemporalOperator<ValueType>& lhs, const Expression<ValueType>& rhs)
{
    Expression<ValueType> res(lhs.exec());
    res.addOperator(lhs);
    res.addExpression(scalar(-1.0) * rhs);
    return res;
}
template<typename ValueType>
Expression<ValueType>
operator-(const SpatialOperator<ValueType>& lhs, const Expression<ValueType>& rhs)
{
    Expression<ValueType> res(lhs.exec());
    res.addOperator(lhs);
    res.addExpression(scalar(-1.0) * rhs);
    return res;
}
}

namespace NeoN::bindings
{

namespace
{
namespace fvcc = NeoN::finiteVolume::cellCentred;

// The operators and expressions do not expose their mesh, so only the executor can be checked
// here; SourceTerm::explicitOperation rejects a field of another mesh size at assembly.
template<typename Lhs, typename Rhs>
void requireSameExecutor(const Lhs& lhs, const Rhs& rhs, const char* op)
{
    if (lhs.exec() != rhs.exec())
    {
        throw std::invalid_argument(std::string(op) + ": operands must live on the same executor");
    }
}

template<typename Lhs, typename ValueType>
void bindFieldSource(nb::handle type)
{
    using VolField = fvcc::VolumeField<ValueType>;
    auto cls = nb::borrow<nb::class_<Lhs>>(type);
    cls.def(
           "__add__",
           [](const Lhs& lhs, VolField& field)
           {
               requireSameExecutor(lhs, field, "eqn + field");
               return lhs + dsl::exp::source<ValueType>(field);
           },
           nb::is_operator(),
           nb::keep_alive<0, 1>(),
           nb::keep_alive<0, 2>()
    )
        .def(
            "__sub__",
            [](const Lhs& lhs, VolField& field)
            {
                requireSameExecutor(lhs, field, "eqn - field");
                return lhs - dsl::exp::source<ValueType>(field);
            },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        );
}

// Not nb::is_operator(): Python would turn its NotImplemented into False for a wrong operand, and
// an equation would silently be lost. This raises TypeError. Hashing stays by identity.
template<typename Lhs, typename Rhs>
void bindEqual()
{
    nb::borrow<nb::class_<Lhs>>(nb::type<Lhs>())
        .def(
            "__eq__",
            [](const Lhs& lhs, const Rhs& rhs)
            {
                requireSameExecutor(lhs, rhs, "lhs == rhs");
                return lhs == rhs;
            },
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>(),
            "The equation lhs == rhs"
        );
}

// The scheme of fvc::interpolate(field): interpolationSchemes "interpolate(<name>)", else
// "default". A multi-word scheme reads as a TokenList, a single word as a string.
TokenList interpolationScheme(const Dictionary& schemes, const std::string& fieldName)
{
    if (!schemes.contains("interpolationSchemes"))
    {
        throw std::invalid_argument("interpolate: fvSchemes has no interpolationSchemes");
    }
    const Dictionary& interpolation = schemes.subDict("interpolationSchemes");
    for (const std::string key : {"interpolate(" + fieldName + ")", std::string("default")})
    {
        if (interpolation.isType<TokenList>(key))
        {
            return interpolation.get<TokenList>(key);
        }
        if (interpolation.isType<std::string>(key))
        {
            return TokenList({interpolation.get<std::string>(key)});
        }
    }
    throw std::invalid_argument(
        "interpolate: no interpolationSchemes entry for interpolate(" + fieldName + ") or default"
    );
}

// An unknown name or a scheme that reads the face flux would exit the process in the factory or in
// interpolate(); raise instead.
template<typename ValueType>
void requireKnownFluxFreeScheme(const TokenList& scheme)
{
    const TokenList tokens = scheme;
    tokens.reset(); // peek at the first token
    if (tokens.empty() || !tokens.peekIs<std::string>())
    {
        throw std::invalid_argument("interpolate: the scheme must start with its name, e.g. linear"
        );
    }
    const std::string& name = tokens.get<std::string>(0);
    for (const char* fluxScheme : {"upwind", "linearUpwind", "linearUpwindV", "limitedLinear"})
    {
        if (name == fluxScheme)
        {
            throw std::invalid_argument(
                "interpolate: the " + name
                + " scheme needs a face flux; use a flux-free scheme "
                  "such as linear"
            );
        }
    }
    const auto& registered = fvcc::SurfaceInterpolationFactory<ValueType>::table();
    if (!registered.contains(name))
    {
        std::string valid;
        for (const auto& entry : registered)
        {
            valid += (valid.empty() ? "" : ", ") + entry.first;
        }
        throw std::invalid_argument(
            "interpolate: unknown interpolation scheme '" + name + "'; valid schemes: " + valid
        );
    }
}

template<typename ValueType>
fvcc::SurfaceField<ValueType>
interpolate(const fvcc::VolumeField<ValueType>& field, const TokenList& scheme)
{
    requireKnownFluxFreeScheme<ValueType>(scheme);
    return fvcc::SurfaceInterpolation<ValueType>(field.exec(), field.mesh(), Input {scheme})
        .interpolate(field);
}

template<typename ValueType>
fvcc::SurfaceField<ValueType>
interpolateFromSchemes(const fvcc::VolumeField<ValueType>& field, const Dictionary& schemes)
{
    return interpolate(field, interpolationScheme(schemes, field.name));
}
} // namespace

template<typename ValueType>
void declare_dsl_components(nb::module_& m, const std::string& suffix)
{
    using Expr = dsl::Expression<ValueType>;
    using SpatialOp = dsl::SpatialOperator<ValueType>;
    using TemporalOp = dsl::TemporalOperator<ValueType>;

    // keep_alive on every combination below: an operator holds ``const InType&``
    // to its field and an Expression stores operators *by value*, so a result
    // that outlives its operands' Python handles would reference freed memory.
    // Chaining these makes an assembled Expression keep the whole tree alive.
    nb::class_<SpatialOp>(m, ("SpatialOperator" + suffix).c_str())
        .def("get_name", &SpatialOp::getName)
        .def(
            "__rmul__",
            [](const SpatialOp& self, scalar coeff) { return coeff * self; },
            nb::is_operator(),
            nb::keep_alive<0, 1>()
        )
        .def(
            "__neg__",
            [](const SpatialOp& self) { return scalar(-1.0) * self; },
            nb::is_operator(),
            nb::keep_alive<0, 1>()
        )
        .def(
            "__add__",
            [](SpatialOp& self, const SpatialOp& rhs) { return self + rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__sub__",
            [](SpatialOp& self, const SpatialOp& rhs) { return self - rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__add__",
            [](SpatialOp& self, const TemporalOp& rhs) { return self + rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__sub__",
            [](SpatialOp& self, const TemporalOp& rhs) { return self - rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        );

    nb::class_<TemporalOp>(m, ("TemporalOperator" + suffix).c_str())
        .def("get_name", &TemporalOp::getName)
        .def(
            "__rmul__",
            [](const TemporalOp& self, scalar coeff) { return coeff * self; },
            nb::is_operator(),
            nb::keep_alive<0, 1>()
        )
        .def(
            "__neg__",
            [](const TemporalOp& self) { return scalar(-1.0) * self; },
            nb::is_operator(),
            nb::keep_alive<0, 1>()
        )
        .def(
            "__add__",
            [](TemporalOp& self, const TemporalOp& rhs) { return self + rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__sub__",
            [](TemporalOp& self, const TemporalOp& rhs) { return self - rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__add__",
            [](TemporalOp& self, const SpatialOp& rhs) { return self + rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__sub__",
            [](TemporalOp& self, const SpatialOp& rhs) { return self - rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        );

    nb::class_<Expr>(m, ("Expression" + suffix).c_str())
        .def(nb::init<const Executor&>())
        .def(
            "__rmul__",
            [](const Expr& self, scalar coeff) { return coeff * self; },
            nb::is_operator(),
            nb::keep_alive<0, 1>()
        )
        .def(
            "__neg__",
            [](const Expr& self) { return scalar(-1.0) * self; },
            nb::is_operator(),
            nb::keep_alive<0, 1>()
        )
        .def(
            "__add__",
            [](Expr lhs, const Expr& rhs) { return lhs + rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__sub__",
            [](Expr lhs, const Expr& rhs) { return lhs - rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__add__",
            [](Expr lhs, const SpatialOp& rhs) { return lhs + rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__sub__",
            [](Expr lhs, const SpatialOp& rhs) { return lhs - rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__add__",
            [](Expr lhs, const TemporalOp& rhs) { return lhs + rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def(
            "__sub__",
            [](Expr lhs, const TemporalOp& rhs) { return lhs - rhs; },
            nb::is_operator(),
            nb::keep_alive<0, 1>(),
            nb::keep_alive<0, 2>()
        )
        .def("size", &Expr::size)
        // Resolve each operator's discretisation scheme from a schemes Dictionary
        // (e.g. {"divSchemes": {"div(phi,U)": ["Gauss", "linear"]}}). This is the call
        // that drives the runtime-selection factory lookup (create("Gauss")), so it is
        // also the regression hook for operator self-registration inside _neon.
        .def(
            "read",
            [](Expr& self, const Dictionary& schemes) { self.read(schemes); },
            "schemes"_a,
            "Resolve operator schemes from a Dictionary"
        );

    // A volume field in an equation is an explicit source, as in
    // ``fvm::ddt(k) - G``: ``eqn - field`` is ``eqn - exp.source(field)``.
    bindFieldSource<Expr, ValueType>(nb::type<Expr>());
    bindFieldSource<SpatialOp, ValueType>(nb::type<SpatialOp>());
    bindFieldSource<TemporalOp, ValueType>(nb::type<TemporalOp>());

    using Eqn = dsl::Equation<ValueType>;
    nb::class_<Eqn>(
        m, ("Equation" + suffix).c_str(), "An equation lhs == rhs that keeps both sides apart"
    )
        .def(
            "lhs",
            nb::overload_cast<>(&Eqn::lhs),
            nb::rv_policy::reference_internal,
            "The left-hand side"
        )
        .def(
            "rhs",
            nb::overload_cast<>(&Eqn::rhs),
            nb::rv_policy::reference_internal,
            "The right-hand side"
        )
        .def(
            "expression",
            &Eqn::expression,
            nb::keep_alive<0, 1>(),
            "The equation as one expression, lhs - rhs"
        )
        .def(
            "__bool__",
            [](const Eqn&) -> bool
            {
                throw nb::type_error("lhs == rhs is an equation and has no truth value; use 'is' "
                                     "to compare objects");
            }
        );
    bindEqual<SpatialOp, SpatialOp>();
    bindEqual<SpatialOp, TemporalOp>();
    bindEqual<SpatialOp, Expr>();
    bindEqual<TemporalOp, SpatialOp>();
    bindEqual<TemporalOp, TemporalOp>();
    bindEqual<TemporalOp, Expr>();
    bindEqual<Expr, SpatialOp>();
    bindEqual<Expr, TemporalOp>();
    bindEqual<Expr, Expr>();
}

void registerDSL(nb::module_& m)
{
    auto exp_m = m.def_submodule("exp", "Explicit operators");
    auto imp_m = m.def_submodule("imp", "Implicit operators");

    declare_dsl_components<scalar>(m, "Scalar");
    declare_dsl_components<Vec3>(m, "Vector");

    using ScalarVolField = NeoN::finiteVolume::cellCentred::VolumeField<scalar>;
    using VectorVolField = NeoN::finiteVolume::cellCentred::VolumeField<Vec3>;
    using ScalarSurfField = NeoN::finiteVolume::cellCentred::SurfaceField<scalar>;

    // Implicit factories. ddt is overloaded (single-field and density-weighted), so bind
    // via lambdas that resolve the overload by arity rather than taking &ddt<T> directly.
    imp_m.def(
        "ddt",
        [](ScalarVolField& phi) { return dsl::imp::ddt<scalar>(phi); },
        nb::keep_alive<0, 1>()
    );
    imp_m.def(
        "ddt", [](VectorVolField& phi) { return dsl::imp::ddt<Vec3>(phi); }, nb::keep_alive<0, 1>()
    );
    // Density-weighted ddt(rho, U) overload (two field args).
    imp_m.def(
        "ddt",
        [](ScalarVolField& rho, VectorVolField& phi) { return dsl::imp::ddt<Vec3>(rho, phi); },
        nb::keep_alive<0, 1>(),
        nb::keep_alive<0, 2>()
    );
    // Density-weighted ddt(rho, T) overload (two scalar field args, e.g. an energy
    // equation's ddt(rho, he) or a compressible pEqn's ddt(psi, p)).
    imp_m.def(
        "ddt",
        [](ScalarVolField& rho, ScalarVolField& phi) { return dsl::imp::ddt<scalar>(rho, phi); },
        nb::keep_alive<0, 1>(),
        nb::keep_alive<0, 2>()
    );
    imp_m.def("div", &dsl::imp::div<scalar>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>());
    imp_m.def("div", &dsl::imp::div<Vec3>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>());
    imp_m.def(
        "laplacian", &dsl::imp::laplacian<scalar>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>()
    );
    imp_m.def(
        "laplacian", &dsl::imp::laplacian<Vec3>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>()
    );
    imp_m.def("source", &dsl::imp::source<scalar>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>());
    imp_m.def("source", &dsl::imp::source<Vec3>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>());
    imp_m.def("susp", &dsl::imp::susp<scalar>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>());
    imp_m.def("susp", &dsl::imp::susp<Vec3>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>());
    // The fvm::Sp(coeff, field) name; `source` stays for existing callers.
    imp_m.attr("sp") = imp_m.attr("source");

    // The fvc:: names; the top-level `reconstruct` stays for existing callers.
    exp_m.attr("reconstruct") = m.attr("reconstruct");
    exp_m.def(
        "interpolate",
        &interpolateFromSchemes<scalar>,
        nb::keep_alive<0, 1>(),
        "field"_a,
        "schemes"_a,
        "fvc::interpolate(field) with fvSchemes interpolationSchemes interpolate(<name>), else "
        "default"
    );
    exp_m.def(
        "interpolate",
        &interpolateFromSchemes<Vec3>,
        nb::keep_alive<0, 1>(),
        "field"_a,
        "schemes"_a,
        "fvc::interpolate(field) with fvSchemes interpolationSchemes interpolate(<name>), else "
        "default"
    );
    exp_m.def(
        "interpolate",
        &interpolate<scalar>,
        nb::keep_alive<0, 1>(),
        "field"_a,
        "scheme"_a,
        "Interpolate a scalar volume field to the faces with the given scheme, e.g. linear"
    );
    exp_m.def(
        "interpolate",
        &interpolate<Vec3>,
        nb::keep_alive<0, 1>(),
        "field"_a,
        "scheme"_a,
        "Interpolate a Vec3 volume field to the faces with the given scheme, e.g. linear"
    );

    // Explicit factories
    exp_m.def(
        "ddt",
        [](ScalarVolField& phi) { return dsl::exp::ddt<scalar>(phi); },
        nb::keep_alive<0, 1>()
    );
    exp_m.def(
        "ddt", [](VectorVolField& phi) { return dsl::exp::ddt<Vec3>(phi); }, nb::keep_alive<0, 1>()
    );
    // Density-weighted explicit ddt(rho, K) overload (two scalar field args, e.g. an
    // energy equation's explicit kinetic-energy transport term).
    exp_m.def(
        "ddt",
        [](ScalarVolField& rho, ScalarVolField& phi) { return dsl::exp::ddt<scalar>(rho, phi); },
        nb::keep_alive<0, 1>(),
        nb::keep_alive<0, 2>()
    );
    exp_m.def(
        "div",
        [](const ScalarSurfField& flux, const ScalarVolField& phi)
        { return dsl::exp::div(flux, phi); },
        nb::keep_alive<0, 1>(),
        nb::keep_alive<0, 2>()
    );
    exp_m.def(
        "div",
        [](const ScalarSurfField& flux, const VectorVolField& phi)
        { return dsl::exp::div(flux, phi); },
        nb::keep_alive<0, 1>(),
        nb::keep_alive<0, 2>()
    );
    exp_m.def(
        "div",
        [](const ScalarSurfField& flux) { return dsl::exp::div(flux); },
        nb::keep_alive<0, 1>()
    );
    exp_m.def(
        "laplacian", &dsl::exp::laplacian<scalar>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>()
    );
    exp_m.def(
        "laplacian", &dsl::exp::laplacian<Vec3>, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>()
    );
    exp_m.def("grad", &dsl::exp::grad, nb::keep_alive<0, 1>());
    exp_m.def(
        "source",
        [](ScalarVolField& coeff) { return dsl::exp::source<scalar>(coeff); },
        nb::keep_alive<0, 1>()
    );
    // Vec3 explicit Su source — wraps a reconstructed cell body force as an rhs operator.
    exp_m.def(
        "source",
        [](VectorVolField& coeff) { return dsl::exp::source<Vec3>(coeff); },
        nb::keep_alive<0, 1>()
    );
    exp_m.def(
        "source",
        [](const ScalarVolField& coeff, const ScalarVolField& phi)
        { return dsl::exp::source<scalar>(coeff, phi); },
        nb::keep_alive<0, 1>(),
        nb::keep_alive<0, 2>()
    );

    // solve
    m.def(
        "solve",
        [](dsl::Expression<scalar>& exp,
           ScalarVolField& sol,
           scalar t,
           scalar dt,
           const Dictionary& schemes,
           const Dictionary& solution) { return dsl::solve(exp, sol, t, dt, schemes, solution); },
        "eqn"_a,
        "solution"_a,
        "t"_a,
        "dt"_a,
        "fv_schemes"_a,
        "fv_solution"_a,
        "Solve the equation for the field solution, from time t to t + dt"
    );
    m.def(
        "solve",
        [](const dsl::Equation<scalar>& eqn,
           ScalarVolField& sol,
           scalar t,
           scalar dt,
           const Dictionary& schemes,
           const Dictionary& solution)
        {
            auto exp = eqn.expression();
            return dsl::solve(exp, sol, t, dt, schemes, solution);
        },
        "eqn"_a,
        "solution"_a,
        "t"_a,
        "dt"_a,
        "fv_schemes"_a,
        "fv_solution"_a,
        "Solve the equation for the field solution, from time t to t + dt"
    );

    m.def(
        "solve",
        [](dsl::Expression<Vec3>& exp,
           VectorVolField& sol,
           scalar t,
           scalar dt,
           const Dictionary& schemes,
           const Dictionary& solution) { return dsl::solve(exp, sol, t, dt, schemes, solution); },
        "eqn"_a,
        "solution"_a,
        "t"_a,
        "dt"_a,
        "fv_schemes"_a,
        "fv_solution"_a,
        "Solve the equation for the field solution, from time t to t + dt"
    );
    m.def(
        "solve",
        [](const dsl::Equation<Vec3>& eqn,
           VectorVolField& sol,
           scalar t,
           scalar dt,
           const Dictionary& schemes,
           const Dictionary& solution)
        {
            auto exp = eqn.expression();
            return dsl::solve(exp, sol, t, dt, schemes, solution);
        },
        "eqn"_a,
        "solution"_a,
        "t"_a,
        "dt"_a,
        "fv_schemes"_a,
        "fv_solution"_a,
        "Solve the equation for the field solution, from time t to t + dt"
    );

    // Test hook: assemble only the implicit SPATIAL operators of an expression into an empty
    // linear system for `mesh` and hand back the host-side matrix values and rhs. There is no
    // solver-independent way to observe assembly from Python otherwise, so binding tests for
    // implicit factories (in particular the imp.susp sign split, where the same operator name
    // and Python type covers both the Sp and the Su branch) would only be able to check that the
    // overload resolves, not what it assembles.
    m.def(
        "assemble_spatial",
        [](dsl::Expression<scalar>& expr, const UnstructuredMesh& mesh)
        {
            auto ls = la::createEmptyLinearSystem<scalar>(mesh);
            expr.assembleSpatialOperator(ls);
            auto lsHost = ls.copyToHost();
            const auto values = lsHost.matrix().values().view();
            const auto rhs = lsHost.rhs().view();
            std::vector<scalar> v(values.begin(), values.end());
            std::vector<scalar> r(rhs.begin(), rhs.end());
            return std::make_pair(std::move(v), std::move(r));
        },
        "expr"_a,
        "mesh"_a,
        "Assemble the implicit spatial operators of a scalar expression; returns (values, rhs)"
    );
    m.def(
        "assemble_spatial",
        [](dsl::Expression<Vec3>& expr, const UnstructuredMesh& mesh)
        {
            auto ls = la::createEmptyLinearSystem<Vec3>(mesh);
            expr.assembleSpatialOperator(ls);
            auto lsHost = ls.copyToHost();
            const auto values = lsHost.matrix().values().view();
            const auto rhs = lsHost.rhs().view();
            std::vector<Vec3> v(values.begin(), values.end());
            std::vector<Vec3> r(rhs.begin(), rhs.end());
            return std::make_pair(std::move(v), std::move(r));
        },
        "expr"_a,
        "mesh"_a,
        "Assemble the implicit spatial operators of a vector expression; returns (values, rhs)"
    );

    // Registered runtime-selection scheme names per operator factory, keyed by
    // "<operator><value-type>". Regression hook for the force-instantiated operator
    // registration above: an empty list means self-registration did not fire in _neon.
    namespace fvcc = NeoN::finiteVolume::cellCentred;
    m.def(
        "registered_operator_schemes",
        []()
        {
            nb::dict schemes;
            schemes["div<scalar>"] = fvcc::DivOperatorFactory<scalar>::entries();
            schemes["div<Vector>"] = fvcc::DivOperatorFactory<Vec3>::entries();
            schemes["div<Vector,scalar>"] = fvcc::DivOperatorFactory<Vec3, scalar>::entries();
            schemes["laplacian<scalar>"] = fvcc::LaplacianOperatorFactory<scalar>::entries();
            schemes["laplacian<Vector>"] = fvcc::LaplacianOperatorFactory<Vec3>::entries();
            schemes["laplacian<Vector,scalar>"] =
                fvcc::LaplacianOperatorFactory<Vec3, scalar>::entries();
            // Surface-interpolation schemes register from their headers rather than through the
            // explicit instantiations above, but they are listed here for the same reason: a
            // failed lookup aborts the process (NF_ERROR_EXIT), so a Python test cannot probe for
            // a missing scheme by catching an exception -- it has to read the table instead.
            schemes["surfaceInterpolation<scalar>"] =
                fvcc::SurfaceInterpolationFactory<scalar>::entries();
            schemes["surfaceInterpolation<Vector>"] =
                fvcc::SurfaceInterpolationFactory<Vec3>::entries();
            return schemes;
        }
    );
}

} // namespace NeoN::bindings
