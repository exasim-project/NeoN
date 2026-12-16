// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/input.hpp"
#include "NeoN/core/runtimeSelectionFactory.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

namespace NeoN::la
{

struct SolverStatsEntry
{
    sizeType numIter;
    scalar initResNorm;
    scalar finalResNorm;
    scalar solveTime;
};

/* @brief A helper to collect statistics of the solver */
struct SolverStats
{
    std::vector<SolverStatsEntry> entries;

    SolverStats() : entries() {}

    SolverStats(sizeType numIter, scalar initResNorm, scalar finalResNorm, scalar solveTime)
        : entries({SolverStatsEntry {numIter, initResNorm, finalResNorm, solveTime}})
    {}

    SolverStats(SolverStatsEntry entry) : entries({entry}) {}
};

/* @class SolverFactory
**
*/
class SolverFactory :
    public RuntimeSelectionFactory<SolverFactory, Parameters<const Executor&, const Dictionary&>>
{
public:

    static std::unique_ptr<SolverFactory> create(const Executor& exec, const Dictionary& dict)
    {
        auto key = dict.get<std::string>("solver");
        SolverFactory::keyExistsOrError(key);
        return SolverFactory::table().at(key)(exec, dict);
    }

    static std::string name() { return "SolverFactory"; }

    SolverFactory(const Executor& exec) : exec_(exec) {};

    // The solution vector x may be longer than the system, e.g. the internal vector of a volume
    // field with its ghost cells: the solvers read and write its first rhs().size() entries only.
    virtual SolverStats
    solve(const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>&, Vector<scalar>&)
        const = 0;

    virtual SolverStats
    solve(const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>&, Vector<Vec3>&) const = 0;

    virtual SolverStats
    solve(const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&, Vector<Vec3>&)
        const
    {
        NF_THROW("solve(scalar matrix, Vec3 rhs) not implemented for this solver");
    }

#ifdef NF_WITH_MPI_SUPPORT
    virtual SolverStats
    solveDist(const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>&, Vector<scalar>&)
        const
    {
        NF_THROW("solveDist not implemented for this solver");
    }

    virtual SolverStats
    solveDist(const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>&, Vector<Vec3>&) const
    {
        NF_THROW("solveDist not implemented for this solver");
    }

    virtual SolverStats
    solveDist(const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&, Vector<Vec3>&)
        const
    {
        NF_THROW("solveDist(scalar matrix, Vec3 rhs) not implemented for this solver");
    }
#endif

    // Pure virtual function for cloning
    virtual std::unique_ptr<SolverFactory> clone() const = 0;

protected:

    const Executor exec_;
};

class Solver
{

public:

    Solver(const Solver& solver)
        : exec_(solver.exec_), solverInstance_(solver.solverInstance_->clone()) {};

    Solver(Solver&& solver)
        : exec_(solver.exec_), solverInstance_(std::move(solver.solverInstance_)) {};

    Solver(const Executor& exec, std::unique_ptr<SolverFactory> solverInstance)
        : exec_(exec), solverInstance_(std::move(solverInstance)) {};

    Solver(const Executor& exec, const Dictionary& dict)
        : exec_(exec), solverInstance_(SolverFactory::create(exec, dict)) {};

    SolverStats solve(
        const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>& ls, Vector<scalar>& field
    ) const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!ls.commPattern().sendCounts.empty()) return solverInstance_->solveDist(ls, field);
#endif
        return solverInstance_->solve(ls, field);
    }

    SolverStats
    solve(const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>& ls, Vector<Vec3>& field) const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!ls.commPattern().sendCounts.empty()) return solverInstance_->solveDist(ls, field);
#endif
        return solverInstance_->solve(ls, field);
    }

    /// @brief Solve a system with a scalar matrix and Vec3 right-hand side (segregated vector
    ///        solve). Dispatches to the distributed backend when the linear system carries a
    ///        non-empty communication pattern, otherwise solves locally.
    SolverStats solve(
        const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&
            ls,
        Vector<Vec3>& field
    ) const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!ls.commPattern().sendCounts.empty()) return solverInstance_->solveDist(ls, field);
#endif
        return solverInstance_->solve(ls, field);
    }

private:

    const Executor exec_;
    std::unique_ptr<SolverFactory> solverInstance_;
};

}
