// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

// Guarded like ginkgo.hpp: the generated NeoN.hpp umbrella header includes every header
// unconditionally, so this must be a no-op in a build configured without Ginkgo.
#if NF_WITH_GINKGO

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ginkgo/ginkgo.hpp>
#include <ginkgo/core/multigrid/multigrid_level.hpp>
#include <ginkgo/core/matrix/csr.hpp>

namespace NeoN::la::ginkgo
{

/**
 * @brief Classical multigrid level for strongly anisotropic M-matrix-like systems: PMIS coarsening
 * with the matrix-product form of the extended interpolation.
 *
 * Coupling of row i to column j: m_ij = -sign(a_ii) a_ij; j is a strong connection of i if
 * m_ij > 0 and m_ij >= strength_threshold * max_k m_ik. Off-diagonal entries of the sign of the
 * diagonal are weak. So the level takes the matrix with a positive or a negative diagonal.
 *
 * Coarsening (PMIS, De Sterck, Yang, Heys 2006): every point gets the weight "number of points
 * that strongly depend on it" plus a number in [0, 1) that is a fixed function of its index. In
 * rounds, an undecided point whose weight exceeds that of all undecided points it is strongly
 * connected to (either direction) becomes a C point, and the undecided points that strongly depend
 * on a new C point become F points. Points without a strong connection are F points that are not
 * interpolated (the smoother treats them).
 *
 * Interpolation ("MM-ext", Li, Sjogreen, Yang 2021): for an F point i
 *   w_ij = -1/D_i ( a_ij + sum_{k in F_i^s} a_ik a_kj / beta_k ),   beta_k = sum_{l in C_k^s} a_kl,
 * D_i = a_ii + the weak couplings of the row. C_k^s, F_k^s are the strong C and F connections of k.
 * It reaches C points at distance two, which PMIS needs (with the direct interpolation of
 * gko::multigrid::Pmis the iteration count is several times higher). Each row keeps its
 * max_row_entries largest weights, rescaled to the row sum. Restriction P^T, coarse operator
 * P^T A P.
 *
 * Only for a matrix that is local to the rank (gko::matrix::Csr or convertible), i.e. serial runs
 * and the Schwarz-wrapped multigrid in parallel. The coarsening and the interpolation are set up on
 * the host; the level's operators live on the executor of the factory. With
 * LinOpFactory::generate_reuse() the transfer operators are kept and only P^T A P is recomputed.
 */
template<typename ValueType = gko::default_precision, typename IndexType = gko::int32>
class PmisExt : public gko::LinOp, public gko::multigrid::EnableMultigridLevel<ValueType>
{
public:

    using value_type = ValueType;
    using index_type = IndexType;
    using csr = gko::matrix::Csr<ValueType, IndexType>;

    std::shared_ptr<const gko::LinOp> get_system_matrix() const { return system_matrix_; }

    GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory)
    {
        /** Strength threshold, see the class description. */
        double GKO_FACTORY_PARAMETER_SCALAR(strength_threshold, 0.25);
        /** Largest number of interpolation weights of a row; 0: no truncation. */
        unsigned GKO_FACTORY_PARAMETER_SCALAR(max_row_entries, 4u);
    };
    class reuse_data_type;
    GKO_ENABLE_LIN_OP_FACTORY_WITH_REUSE(PmisExt, parameters, Factory, reuse_data_type);
    GKO_ENABLE_BUILD_METHOD(Factory);

    /** The transfer operators of the first generate_reuse(). */
    class reuse_data_type : public gko::LinOpFactory::ReuseData
    {
        friend class PmisExt;

        bool initialized_ = false;
        gko::dim<2> size_ {};
        std::shared_ptr<const csr> prolong_;
        std::shared_ptr<const csr> restrict_;
    };

    /** Status of a point in the coarsening. */
    enum : int
    {
        undecided = -1,
        fine = 0,
        coarse = 1
    };

    /** The number in [0, 1) that breaks ties between the weights of the points (splitmix64). */
    static double tieBreak(std::uint64_t i)
    {
        std::uint64_t z = i + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    }

protected:

    void apply_impl(const gko::LinOp* b, gko::LinOp* x) const override
    {
        this->get_composition()->apply(b, x);
    }

    void apply_impl(
        const gko::LinOp* alpha, const gko::LinOp* b, const gko::LinOp* beta, gko::LinOp* x
    ) const override
    {
        this->get_composition()->apply(alpha, b, beta, x);
    }

    explicit PmisExt(std::shared_ptr<const gko::Executor> exec) : gko::LinOp(std::move(exec)) {}

    PmisExt(const Factory* factory, std::shared_ptr<const gko::LinOp> system_matrix)
        : PmisExt(factory, std::move(system_matrix), nullptr)
    {}

    PmisExt(
        const Factory* factory,
        std::shared_ptr<const gko::LinOp> system_matrix,
        reuse_data_type& reuse_data
    )
        : PmisExt(factory, std::move(system_matrix), &reuse_data)
    {}

    PmisExt(
        const Factory* factory,
        std::shared_ptr<const gko::LinOp> system_matrix,
        reuse_data_type* reuse_data
    )
        : gko::LinOp(factory->get_executor(), system_matrix->get_size()),
          gko::multigrid::EnableMultigridLevel<ValueType>(system_matrix),
          parameters_ {factory->get_parameters()}, system_matrix_ {system_matrix}
    {
        if (system_matrix_->get_size()[0] != 0)
        {
            generate(reuse_data);
        }
    }

    /** Throws if `input` can't be used with `reuse_data`. */
    static void check_reuse_consistent(
        const Factory*, const gko::LinOp* input, const reuse_data_type& reuse_data
    )
    {
        if (!reuse_data.initialized_) return;
        GKO_ASSERT_EQUAL_DIMENSIONS(input, reuse_data.size_);
    }

private:

    static std::shared_ptr<const csr> asCsr(std::shared_ptr<const gko::LinOp> op)
    {
        if (auto c = std::dynamic_pointer_cast<const csr>(op)) return c;
        auto convertible = dynamic_cast<const gko::ConvertibleTo<csr>*>(op.get());
        if (!convertible)
        {
            throw std::invalid_argument(
                "neon::PmisExt: the matrix is not convertible to Csr (a distributed matrix is not "
                "supported; use the multigrid inside the Schwarz preconditioner)"
            );
        }
        auto out = csr::create(op->get_executor());
        convertible->convert_to(out);
        return std::move(out);
    }

    void generate(reuse_data_type* reuseData)
    {
        auto exec = this->get_executor();
        auto A = asCsr(system_matrix_);
        std::shared_ptr<const csr> prolong, restrict;
        if (reuseData && reuseData->initialized_)
        {
            prolong = reuseData->prolong_;
            restrict = reuseData->restrict_;
        }
        else
        {
            auto pHost = interpolation(A.get());
            auto p = gko::share(gko::clone(exec, pHost));
            restrict = gko::share(gko::as<csr>(p->transpose()));
            prolong = p;
        }
        // P^T (A P)
        auto ap = csr::create(exec, prolong->get_size());
        A->apply(prolong, ap);
        auto coarseOp =
            gko::share(csr::create(exec, gko::dim<2> {prolong->get_size()[1], prolong->get_size()[1]}));
        restrict->apply(ap, coarseOp);
        this->set_multigrid_level(prolong, coarseOp, restrict);
        if (reuseData && !reuseData->initialized_)
        {
            reuseData->prolong_ = prolong;
            reuseData->restrict_ = restrict;
            reuseData->size_ = system_matrix_->get_size();
            reuseData->initialized_ = true;
        }
    }

    /** Coarsening and interpolation on the host; returns P (rows x C points) there. */
    std::unique_ptr<csr> interpolation(const csr* matrix) const
    {
        auto host = this->get_executor()->get_master();
        auto aHost = gko::clone(host, matrix);
        const auto n = static_cast<IndexType>(aHost->get_size()[0]);
        const auto* rp = aHost->get_const_row_ptrs();
        const auto* ci = aHost->get_const_col_idxs();
        const auto* va = aHost->get_const_values();
        const auto nnz = static_cast<std::size_t>(rp[n]);
        const double theta = parameters_.strength_threshold;

        // strong connections (flag per entry), diagonal, strong transpose graph
        std::vector<char> strong(nnz, 0);
        std::vector<ValueType> diag(n, ValueType {});
        std::vector<IndexType> tPtr(static_cast<std::size_t>(n) + 1, 0);
        for (IndexType i = 0; i < n; ++i)
        {
            for (auto e = rp[i]; e < rp[i + 1]; ++e)
            {
                if (ci[e] == i) diag[i] += va[e];
            }
            const double sgn = diag[i] < ValueType {} ? -1.0 : 1.0;
            double mx = 0.0;
            for (auto e = rp[i]; e < rp[i + 1]; ++e)
            {
                if (ci[e] != i) mx = std::max(mx, -sgn * va[e]);
            }
            for (auto e = rp[i]; e < rp[i + 1]; ++e)
            {
                const double m = -sgn * va[e];
                if (ci[e] != i && m > 0.0 && m >= theta * mx)
                {
                    strong[e] = 1;
                    ++tPtr[ci[e] + 1];
                }
            }
        }
        for (IndexType i = 0; i < n; ++i) tPtr[i + 1] += tPtr[i];
        std::vector<IndexType> tIdx(static_cast<std::size_t>(tPtr[n]));
        {
            std::vector<IndexType> fill(tPtr.begin(), tPtr.end() - 1);
            for (IndexType i = 0; i < n; ++i)
            {
                for (auto e = rp[i]; e < rp[i + 1]; ++e)
                {
                    if (strong[e]) tIdx[fill[ci[e]]++] = i;
                }
            }
        }

        // PMIS
        std::vector<double> weight(n);
        std::vector<int> status(n), next(n);
        IndexType nUndecided = 0;
        for (IndexType i = 0; i < n; ++i)
        {
            bool any = false;
            for (auto e = rp[i]; e < rp[i + 1] && !any; ++e) any = strong[e];
            weight[i] = static_cast<double>(tPtr[i + 1] - tPtr[i])
                      + tieBreak(static_cast<std::uint64_t>(i));
            status[i] = any ? undecided : fine;
            nUndecided += any;
        }
        while (nUndecided > 0)
        {
            // an undecided point heavier than all undecided points it is connected to: C
            for (IndexType i = 0; i < n; ++i)
            {
                next[i] = status[i];
                if (status[i] != undecided) continue;
                bool isMax = true;
                for (auto e = rp[i]; e < rp[i + 1] && isMax; ++e)
                {
                    const auto j = ci[e];
                    if (strong[e] && status[j] == undecided) isMax = weight[i] > weight[j];
                }
                for (auto e = tPtr[i]; e < tPtr[i + 1] && isMax; ++e)
                {
                    const auto j = tIdx[e];
                    if (status[j] == undecided) isMax = weight[i] > weight[j];
                }
                if (isMax) next[i] = coarse;
            }
            // undecided points that strongly depend on a C point: F
            IndexType left = 0;
            for (IndexType i = 0; i < n; ++i)
            {
                status[i] = next[i];
                if (next[i] != undecided) continue;
                for (auto e = rp[i]; e < rp[i + 1]; ++e)
                {
                    if (strong[e] && next[ci[e]] == coarse)
                    {
                        status[i] = fine;
                        break;
                    }
                }
                left += status[i] == undecided;
            }
            if (left >= nUndecided)
            {
                throw std::runtime_error("neon::PmisExt: no progress in the coarsening");
            }
            nUndecided = left;
        }
        std::vector<IndexType> cIndex(n, -1);
        IndexType nCoarse = 0;
        for (IndexType i = 0; i < n; ++i)
        {
            if (status[i] == coarse) cIndex[i] = nCoarse++;
        }
        if (nCoarse == 0)
        {
            throw std::runtime_error(
                "neon::PmisExt: no coarse points (the matrix has no strong connections)"
            );
        }

        // beta_k: sum of the strong couplings of the F point k to C points
        std::vector<ValueType> beta(n, ValueType {});
        for (IndexType k = 0; k < n; ++k)
        {
            if (status[k] == coarse) continue;
            for (auto e = rp[k]; e < rp[k + 1]; ++e)
            {
                if (strong[e] && status[ci[e]] == coarse) beta[k] += va[e];
            }
        }

        // interpolation weights row by row; marker: position of a coarse column in the current row
        const std::size_t pmx = parameters_.max_row_entries;
        std::vector<IndexType> pPtr(static_cast<std::size_t>(n) + 1, 0);
        std::vector<IndexType> pIdx;
        std::vector<ValueType> pVal;
        pIdx.reserve(static_cast<std::size_t>(2) * static_cast<std::size_t>(n));
        pVal.reserve(static_cast<std::size_t>(2) * static_cast<std::size_t>(n));
        std::vector<IndexType> marker(nCoarse, -1);
        std::vector<std::pair<IndexType, ValueType>> row;
        const auto add = [&](IndexType c, ValueType v)
        {
            if (marker[c] < 0)
            {
                marker[c] = static_cast<IndexType>(row.size());
                row.emplace_back(c, v);
            }
            else
            {
                row[marker[c]].second += v;
            }
        };
        for (IndexType i = 0; i < n; ++i)
        {
            row.clear();
            if (status[i] == coarse)
            {
                row.emplace_back(cIndex[i], ValueType {1});
            }
            else
            {
                // D_i: diagonal and everything of the row that is not passed on to C points
                ValueType d = diag[i];
                for (auto e = rp[i]; e < rp[i + 1]; ++e)
                {
                    const auto j = ci[e];
                    if (j == i) continue;
                    if (!strong[e])
                    {
                        d += va[e];
                    }
                    else if (status[j] == coarse)
                    {
                        add(cIndex[j], va[e]);
                    }
                    else if (beta[j] == ValueType {})
                    {
                        d += va[e];
                    }
                    else
                    {
                        const ValueType f = va[e] / beta[j];
                        for (auto g = rp[j]; g < rp[j + 1]; ++g)
                        {
                            if (strong[g] && status[ci[g]] == coarse) add(cIndex[ci[g]], f * va[g]);
                        }
                    }
                }
                // a row whose weak couplings cancel the diagonal: scale with the diagonal alone
                if (!(std::abs(d) > 1e-10 * std::abs(diag[i]))) d = diag[i];
                for (auto& [c, v] : row)
                {
                    marker[c] = -1;
                    v = -v / d;
                }
                if (pmx > 0 && row.size() > pmx)
                {
                    ValueType total {};
                    for (const auto& cv : row) total += cv.second;
                    std::partial_sort(
                        row.begin(), row.begin() + static_cast<std::ptrdiff_t>(pmx), row.end(),
                        [](const auto& a, const auto& b)
                        {
                            return std::abs(a.second) > std::abs(b.second)
                                || (std::abs(a.second) == std::abs(b.second) && a.first < b.first);
                        }
                    );
                    row.resize(pmx);
                    ValueType kept {};
                    for (const auto& cv : row) kept += cv.second;
                    if (kept != ValueType {})
                    {
                        for (auto& cv : row) cv.second *= total / kept;
                    }
                }
                std::sort(
                    row.begin(), row.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; }
                );
            }
            for (const auto& [c, v] : row)
            {
                pIdx.push_back(c);
                pVal.push_back(v);
            }
            pPtr[static_cast<std::size_t>(i) + 1] = static_cast<IndexType>(pIdx.size());
        }

        gko::array<IndexType> rowPtrs(host, pPtr.begin(), pPtr.end());
        gko::array<IndexType> cols(host, pIdx.begin(), pIdx.end());
        gko::array<ValueType> vals(host, pVal.begin(), pVal.end());
        return csr::create(
            host,
            gko::dim<2> {static_cast<gko::size_type>(n), static_cast<gko::size_type>(nCoarse)},
            std::move(vals),
            std::move(cols),
            std::move(rowPtrs)
        );
    }

    // NB: `parameters_` is provided by GKO_ENABLE_LIN_OP_FACTORY_WITH_REUSE; do not redeclare it.
    std::shared_ptr<const gko::LinOp> system_matrix_;
};

/**
 * @brief Config-file support for `{"type": "neon::PmisExt", ...}`, for the gko::config::registry
 * constructor. Keys: strength_threshold, max_row_entries (see PmisExt::parameters).
 */
template<typename ValueType = gko::default_precision, typename IndexType = gko::int32>
inline gko::config::configuration_map pmisExtConfigMap()
{
    return {{"neon::PmisExt",
             [](const gko::config::pnode& config,
                const gko::config::registry&,
                gko::config::type_descriptor) -> gko::deferred_factory_parameter<gko::LinOpFactory>
             {
                 auto params = PmisExt<ValueType, IndexType>::build();
                 for (const auto& [key, value] : config.get_map())
                 {
                     if (key == "type" || key == "value_type") continue;
                     if (key == "strength_threshold")
                         params.with_strength_threshold(value.get_real());
                     else if (key == "max_row_entries")
                     {
                         if (value.get_integer() < 0)
                             throw std::invalid_argument("neon::PmisExt: max_row_entries must be >= 0");
                         params.with_max_row_entries(static_cast<unsigned>(value.get_integer()));
                     }
                     else
                         throw std::invalid_argument("neon::PmisExt: unknown key '" + key + "'");
                 }
                 return params;
             }}};
}

} // namespace NeoN::la::ginkgo

#endif
