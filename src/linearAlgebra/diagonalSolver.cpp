// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <chrono>

#include "NeoN/linearAlgebra/diagonalSolver.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

// The solves of DiagonalSolver. They live in a source file rather than the header because
// NEON_LAMBDA must not be used in headers, see the note at its definition in
// parallelAlgorithms.hpp.

namespace NeoN::la
{

SolverStats DiagonalSolver::solve(const la::LinearSystem<scalar>& sys, Vector<scalar>& x) const
{
    auto start = std::chrono::steady_clock::now();

    const auto rhs = sys.rhs();
    const auto mtx = sys.matrix();
    const auto mtxV = mtx.view();
    auto [colIdx, rowOffs] = sys.matrix().sparsity()->view();
    auto [xV, bV] = views(x, rhs);

    NF_ASSERT(bV.size() + 1 == rowOffs.size(), "Inconsistent rowOffs.size()");
    parallelFor(
        x.exec(),
        {0, bV.size()},
        NEON_LAMBDA(const localIdx i) {
            const auto rowBegin = rowOffs[i];
            const auto rowEnd = rowOffs[i + 1];

            localIdx diagIdx = -1;
            for (localIdx k = rowBegin; k < rowEnd; ++k)
            {
                if (colIdx[k] == i)
                {
                    diagIdx = k;
                    break;
                }
            }

            if (diagIdx < 0)
            {
                Kokkos::abort("DiagonalSolver: diagonal entry not found");
            }

            xV[i] = bV[i] / mtxV.values[diagIdx];
        },
        "DiagonalSolver::solve<scalar>"
    );

    fence(x.exec());

    auto end = std::chrono::steady_clock::now();
    auto ms = static_cast<scalar>(
                  std::chrono::duration_cast<std::chrono::microseconds>(end - start).count()
              )
            / 1000.0;

    return {1, 0.0, 0.0, ms};
}

SolverStats DiagonalSolver::solve(const la::LinearSystem<Vec3>& sys, Vector<Vec3>& x) const
{
    const auto rhs = sys.rhs();
    const auto mtx = sys.matrix();
    const auto mtxV = mtx.view();
    auto [colIdx, rowOffs] = sys.matrix().sparsity()->view();

    auto [xV, bV] = views(x, rhs);

    parallelFor(
        x.exec(),
        {0, bV.size()},
        NEON_LAMBDA(const localIdx i) {
            const auto rowBegin = rowOffs[i];
            const auto rowEnd = rowOffs[i + 1];

            localIdx diagIdx = -1;
            for (localIdx k = rowBegin; k < rowEnd; ++k)
            {
                if (colIdx[k] == i)
                {
                    diagIdx = k;
                    break;
                }
            }

            if (diagIdx < 0)
            {
                Kokkos::abort("DiagonalSolver<Vec3>: diagonal entry not found");
            }

            const Vec3& a = mtxV.values[diagIdx];
            const Vec3& b = bV[i];

            Vec3 xi;
            xi[0] = b[0] / a[0];
            xi[1] = b[1] / a[1];
            xi[2] = b[2] / a[2];

            xV[i] = xi;
        },
        "DiagonalSolver::solve<Vec3>"
    );

    fence(x.exec());
    return {{1, 0.0, 0.0, 0.0}};
}

} // namespace NeoN::la
