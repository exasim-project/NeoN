// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

#if NF_WITH_GINKGO

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using NeoN::Dictionary;
using NeoN::localIdx;
using NeoN::scalar;
using NeoN::Vector;
using NeoN::la::COOMatrix;
using NeoN::la::CooSparsityPattern;
using NeoN::la::CSRMatrix;
using NeoN::la::CsrSparsityPattern;
using NeoN::la::Dimensions;
using NeoN::la::LinearSystem;

using PmisExt = NeoN::la::ginkgo::PmisExt<double, gko::int32>;
using Csr = gko::matrix::Csr<double, gko::int32>;
using MultiVector = gko::matrix::MultiVector<double>;

namespace
{

/** @brief Rows of the 5-point Laplacian on an n x n grid, diagonal 4 + shift. */
struct Laplacian2D
{
    std::vector<localIdx> cols;
    std::vector<localIdx> rows {0};
    std::vector<scalar> vals;
    std::vector<scalar> rowSums;

    Laplacian2D(localIdx n, scalar shift)
    {
        for (localIdx j = 0; j < n; ++j)
        {
            for (localIdx i = 0; i < n; ++i)
            {
                scalar rowSum = 4.0 + shift;
                auto add = [&](localIdx col, scalar v)
                {
                    cols.push_back(col);
                    vals.push_back(v);
                };
                const localIdx row = j * n + i;
                if (j > 0)
                {
                    add(row - n, -1.0);
                    rowSum -= 1.0;
                }
                if (i > 0)
                {
                    add(row - 1, -1.0);
                    rowSum -= 1.0;
                }
                add(row, 4.0 + shift);
                if (i + 1 < n)
                {
                    add(row + 1, -1.0);
                    rowSum -= 1.0;
                }
                if (j + 1 < n)
                {
                    add(row + n, -1.0);
                    rowSum -= 1.0;
                }
                rows.push_back(static_cast<localIdx>(cols.size()));
                rowSums.push_back(rowSum);
            }
        }
    }
};

/** @brief The Laplacian as a Ginkgo Csr matrix. */
std::shared_ptr<Csr>
laplacian2D(std::shared_ptr<const gko::Executor> exec, localIdx n, scalar shift)
{
    const Laplacian2D lap(n, shift);
    const auto size = static_cast<gko::size_type>(n * n);
    gko::matrix_data<double, gko::int32> data {gko::dim<2> {size, size}};
    for (localIdx row = 0; row < n * n; ++row)
    {
        for (auto k = lap.rows[static_cast<std::size_t>(row)];
             k < lap.rows[static_cast<std::size_t>(row) + 1];
             ++k)
        {
            data.nonzeros.emplace_back(
                row, lap.cols[static_cast<std::size_t>(k)], lap.vals[static_cast<std::size_t>(k)]
            );
        }
    }
    auto mtx = gko::share(Csr::create(exec));
    mtx->read(data);
    return mtx;
}

/** @brief NeoN system of the Laplacian with rhs = A * ones (exact solution all ones). */
LinearSystem<scalar> laplacianSystem(const NeoN::Executor& exec, localIdx n, scalar shift)
{
    const Laplacian2D lap(n, shift);
    const localIdx size = n * n;
    auto sparsity = std::make_shared<CsrSparsityPattern<localIdx>>(
        Vector<localIdx>(exec, lap.cols), Vector<localIdx>(exec, lap.rows), Dimensions {size, size}
    );
    auto bSparsity = std::make_shared<CooSparsityPattern<localIdx>>(
        Vector<localIdx>(exec, {}), Vector<localIdx>(exec, {}), Dimensions {0, 0}
    );
    CSRMatrix<scalar, localIdx> mtx(Vector<scalar>(exec, lap.vals), sparsity);
    Vector<scalar> bValues(exec, {});
    COOMatrix<scalar, localIdx> bMtx(bValues, bSparsity);
    Vector<scalar> bRhs(exec, {});
    return LinearSystem<scalar>(mtx, Vector<scalar>(exec, lap.rowSums), bMtx, bMtx, bRhs);
}

std::string multigridJson(const std::string& criteria)
{
    return R"({"type": "solver::Multigrid",
        "mg_level": [{"type": "neon::PmisExt"}],
        "pre_smoother": [{"type": "solver::Ir",
                          "solver": {"type": "preconditioner::Jacobi", "max_block_size": 1},
                          "relaxation_factor": 0.6666666666666666,
                          "criteria": [{"type": "Iteration", "max_iters": 2}]}],
        "coarsest_solver": [{"type": "solver::Cg",
                             "criteria": [{"type": "Iteration", "max_iters": 50}]}],
        "min_coarse_rows": 8,
        "criteria": [)"
         + criteria + "]}";
}

std::string writeConfig(const std::string& name, const std::string& json)
{
    auto path = std::filesystem::temp_directory_path() / ("neon_pmisext_" + name + ".json");
    std::ofstream out(path);
    out << json;
    return path.string();
}

scalar maxError(const Vector<scalar>& x)
{
    auto host = x.copyToHost();
    scalar err = 0.0;
    for (auto v : host.view())
        err = std::max(err, std::abs(v - 1.0));
    return err;
}

/** @brief A vector with entries that differ from row to row. */
std::unique_ptr<MultiVector> wave(std::shared_ptr<const gko::Executor> exec, gko::size_type n)
{
    auto v = MultiVector::create(exec, gko::dim<2> {n, 1});
    for (gko::size_type i = 0; i < n; ++i)
        v->at(i, 0) = std::sin(0.37 * static_cast<double>(i) + 0.2);
    return v;
}

double maxAbsDifference(const MultiVector* a, const MultiVector* b)
{
    double diff = 0.0;
    for (gko::size_type i = 0; i < a->get_size()[0]; ++i)
        diff = std::max(diff, std::abs(a->at(i, 0) - b->at(i, 0)));
    return diff;
}

}

TEST_CASE("PmisExt as multigrid level in GinkgoSolver - Ginkgo")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    auto reuseSetup = GENERATE(true, false);

    auto cgMg = writeConfig(
        "cg",
        R"({"type": "solver::Cg",
            "criteria": [{"type": "Iteration", "max_iters": 60},
                         {"type": "ResidualNorm", "baseline": "rhs_norm",
                          "reduction_factor": 1e-10}],
            "preconditioner": )"
            + multigridJson(R"({"type": "Iteration", "max_iters": 1})") + "}"
    );
    auto mg = writeConfig("mg", multigridJson(R"({"type": "Iteration", "max_iters": 60},
                         {"type": "ResidualNorm", "baseline": "rhs_norm",
                          "reduction_factor": 1e-10})"));

    for (const auto& config : {cgMg, mg})
    {
        SECTION(execName + " " + config + (reuseSetup ? " reuse" : " no reuse"))
        {
            auto solver = NeoN::la::Solver(
                exec,
                Dictionary {
                    {{"solver", std::string {"Ginkgo"}},
                     {"configFile", config},
                     {"reuseSetup", reuseSetup}}
                }
            );
            // same sparsity with changed values reuses the setup, a different size starts anew;
            // 60 iterations suffice only with a working coarse-grid correction
            for (auto [n, shift] :
                 {std::pair {24, 0.01}, std::pair {24, 0.05}, std::pair {16, 0.02}})
            {
                auto sys = laplacianSystem(exec, n, shift);
                Vector<scalar> x(exec, n * n, 0.0);
                solver.solve(sys, x);
                REQUIRE(maxError(x) < 1e-6);
            }
        }
    }
}

TEST_CASE("PmisExt level operators - Ginkgo")
{
    auto exec = gko::ReferenceExecutor::create();
    auto factory = gko::share(PmisExt::build().on(exec));
    auto A = laplacian2D(exec, 20, 0.0);

    SECTION("the coarse operator is the Galerkin product of the transfer operators")
    {
        auto level = factory->generate(A);
        auto prolong = gko::as<Csr>(level->get_prolong_op());
        auto restrict = gko::as<Csr>(level->get_restrict_op());
        auto coarse = gko::as<Csr>(level->get_coarse_op());

        const auto nFine = A->get_size()[0];
        const auto nCoarse = coarse->get_size()[0];
        REQUIRE(nCoarse > 0);
        REQUIRE(nCoarse < nFine);
        REQUIRE(prolong->get_size() == gko::dim<2> {nFine, nCoarse});
        REQUIRE(restrict->get_size() == gko::dim<2> {nCoarse, nFine});

        auto v = wave(exec, nCoarse);
        auto pv = MultiVector::create(exec, gko::dim<2> {nFine, 1});
        auto apv = MultiVector::create(exec, gko::dim<2> {nFine, 1});
        auto rapv = MultiVector::create(exec, gko::dim<2> {nCoarse, 1});
        auto cv = MultiVector::create(exec, gko::dim<2> {nCoarse, 1});
        prolong->apply(v, pv);
        A->apply(pv, apv);
        restrict->apply(apv, rapv);
        coarse->apply(v, cv);
        REQUIRE(maxAbsDifference(rapv.get(), cv.get()) < 1e-12);

        // the restriction is the transpose of the prolongation: (R w, v) = (w, P v)
        auto w = wave(exec, nFine);
        auto rw = MultiVector::create(exec, gko::dim<2> {nCoarse, 1});
        restrict->apply(w, rw);
        double lhs = 0.0;
        double rhs = 0.0;
        for (gko::size_type i = 0; i < nCoarse; ++i)
            lhs += rw->at(i, 0) * v->at(i, 0);
        for (gko::size_type i = 0; i < nFine; ++i)
            rhs += w->at(i, 0) * pv->at(i, 0);
        REQUIRE(lhs == Catch::Approx(rhs).epsilon(1e-12));
    }

    SECTION("the interpolation reproduces a constant in the rows with zero row sum")
    {
        auto level = factory->generate(A);
        auto prolong = gko::as<Csr>(level->get_prolong_op());
        const auto nFine = A->get_size()[0];
        const auto nCoarse = prolong->get_size()[1];
        auto ones = MultiVector::create(exec, gko::dim<2> {nCoarse, 1});
        ones->fill(1.0);
        auto p1 = MultiVector::create(exec, gko::dim<2> {nFine, 1});
        prolong->apply(ones, p1);
        // interior rows of the grid (zero row sum of A)
        for (gko::size_type j = 1; j + 1 < 20; ++j)
            for (gko::size_type i = 1; i + 1 < 20; ++i)
                REQUIRE(p1->at(j * 20 + i, 0) == Catch::Approx(1.0).epsilon(1e-12));
    }

    SECTION("generate_reuse keeps the transfer operators and refreshes the coarse operator")
    {
        auto reuseData = factory->create_empty_reuse_data();
        auto first = factory->generate_reuse(A, *reuseData);
        auto A2 = gko::share(gko::clone(A));
        A2->scale(gko::initialize<MultiVector>({2.0}, exec));
        auto second = factory->generate_reuse(A2, *reuseData);

        REQUIRE(second->get_prolong_op() == first->get_prolong_op());
        REQUIRE(second->get_restrict_op() == first->get_restrict_op());

        const auto nCoarse = first->get_coarse_op()->get_size()[0];
        auto v = wave(exec, nCoarse);
        auto c1 = MultiVector::create(exec, gko::dim<2> {nCoarse, 1});
        auto c2 = MultiVector::create(exec, gko::dim<2> {nCoarse, 1});
        first->get_coarse_op()->apply(v, c1);
        second->get_coarse_op()->apply(v, c2);
        c1->scale(gko::initialize<MultiVector>({2.0}, exec));
        REQUIRE(maxAbsDifference(c1.get(), c2.get()) < 1e-12);
    }
}

#endif
