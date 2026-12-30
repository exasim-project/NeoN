// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/error.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

namespace NeoN::la
{

class DiagonalSolver : public SolverFactory::template Register<DiagonalSolver>
{
    using Base = SolverFactory::template Register<DiagonalSolver>;

public:

    DiagonalSolver(const Executor& exec, const Dictionary&) : Base(exec) {}

    static std::string name() { return "diagonal"; }
    static std::string doc() { return "Direct diagonal solver (CSR scan)"; }
    static std::string schema() { return "none"; }

    // -------- scalar --------
    SolverStats solve(const la::LinearSystem<scalar>& sys, Vector<scalar>& x) const override;

    // -------- Vec3 --------
    SolverStats solve(const la::LinearSystem<Vec3>& sys, Vector<Vec3>& x) const override;

    std::unique_ptr<SolverFactory> clone() const override
    {
        return std::make_unique<DiagonalSolver>(*this);
    }
};

} // namespace NeoN::la
