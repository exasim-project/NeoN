// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <type_traits>
#include <utility>

#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/dsl/expression.hpp"
#include "NeoN/dsl/spatialOperator.hpp"
#include "NeoN/dsl/temporalOperator.hpp"

namespace NeoN::dsl
{

/* @class Equation
 * @brief An equation `lhs == rhs`, written as in OpenFOAM, e.g.
 *
 *     auto UEqn = imp::ddt(U) + imp::div(phi, U) - imp::laplacian(nu, U) == -1.0 * exp::grad(p);
 *
 * Both sides are kept as separate expressions. expression() returns `lhs - rhs`, the form that
 * is assembled and solved, and an Equation converts to it implicitly, so it can be passed
 * wherever an Expression is expected. Keeping the sides apart lets a caller also assemble the lhs
 * alone: a PISO/SIMPLE momentum equation needs its diagonal and H operator without the pressure
 * gradient on the rhs, as OpenFOAM's `solve(UEqn == -fvc::grad(p))` keeps `UEqn` unchanged.
 *
 * @tparam ValueType The value type of the solved field, e.g. scalar or Vec3.
 */
template<typename ValueType>
class Equation
{
public:

    using ExpressionValueType = ValueType;
    using ExpressionType = Expression<ValueType>;

    Equation(ExpressionType lhs, ExpressionType rhs) : lhs_(std::move(lhs)), rhs_(std::move(rhs))
    {
        NF_ASSERT(lhs_.exec() == rhs_.exec(), "Executors are not the same");
    }

    /* @brief the left-hand side, e.g. the momentum operator without the pressure gradient */
    const ExpressionType& lhs() const { return lhs_; }

    ExpressionType& lhs() { return lhs_; }

    /* @brief the right-hand side */
    const ExpressionType& rhs() const { return rhs_; }

    ExpressionType& rhs() { return rhs_; }

    /* @brief the equation as a single expression, lhs - rhs */
    [[nodiscard]] ExpressionType expression() const { return lhs_ - rhs_; }

    /* @brief implicit conversion to lhs - rhs, so an Equation can be used as an Expression */
    operator ExpressionType() const { return expression(); }

    /* @brief dispatch read call to the operators of both sides */
    void read(const Dictionary& input)
    {
        lhs_.read(input);
        rhs_.read(input);
    }

    const Executor& exec() const { return lhs_.exec(); }

private:

    ExpressionType lhs_;

    ExpressionType rhs_;
};

namespace detail
{

/* @brief value type of a DSL term (Expression, SpatialOperator or TemporalOperator), void otherwise
 */
template<typename T>
struct DslTermValueType
{
    using type = void;
};

template<typename ValueType>
struct DslTermValueType<Expression<ValueType>>
{
    using type = ValueType;
};

template<typename ValueType>
struct DslTermValueType<SpatialOperator<ValueType>>
{
    using type = ValueType;
};

template<typename ValueType>
struct DslTermValueType<TemporalOperator<ValueType>>
{
    using type = ValueType;
};

template<typename T>
using DslTermValueTypeT = typename DslTermValueType<std::remove_cvref_t<T>>::type;

} // namespace detail

/* @brief A term that can appear on either side of an Equation */
template<typename T>
concept DslTerm = !std::is_void_v<detail::DslTermValueTypeT<T>>;

/* @brief Build the equation `lhs == rhs` from any two DSL terms of the same value type.
 *
 * Returns an Equation, not a bool. One template for all combinations of Expression,
 * SpatialOperator and TemporalOperator keeps a non-reversed candidate for every operand order,
 * so C++20 never picks the reversed (bool-requiring) rewrite of operator==.
 */
template<DslTerm Lhs, DslTerm Rhs>
    requires std::same_as<detail::DslTermValueTypeT<Lhs>, detail::DslTermValueTypeT<Rhs>>
[[nodiscard]] Equation<detail::DslTermValueTypeT<Lhs>> operator==(const Lhs& lhs, const Rhs& rhs)
{
    using ValueType = detail::DslTermValueTypeT<Lhs>;
    return Equation<ValueType>(Expression<ValueType>(lhs), Expression<ValueType>(rhs));
}

} // namespace NeoN::dsl
