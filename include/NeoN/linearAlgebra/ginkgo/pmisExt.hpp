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
#include <unordered_map>
#include <utility>
#include <vector>

#include <ginkgo/ginkgo.hpp>
#include <ginkgo/core/multigrid/multigrid_level.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#if GINKGO_BUILD_MPI
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/distributed/partition.hpp>
#include <ginkgo/core/distributed/partition_helpers.hpp>
#include <ginkgo/core/distributed/row_gatherer.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#endif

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
 * For a matrix that is local to the rank (gko::matrix::Csr or convertible) and for a
 * gko::experimental::distributed::Matrix (one contiguous range of rows per rank, range r on rank
 * r). In the distributed case the same splitting rule and the same weights are applied across the
 * ranks: the weight of a point counts the strong dependences on all ranks and its tie-break
 * number is a function of the global row index; the halo data travel through the row gatherers of
 * the strength matrix S and of its transpose, and the distance-two part of the weights is the
 * distributed product (I + A_FF^s / beta) A_FC^s. P, P^T and P^T A P are distributed matrices.
 * The coarsening and the interpolation are set up on the host; the level's operators live on the
 * executor of the factory. With LinOpFactory::generate_reuse() the transfer operators are kept
 * and only P^T A P is recomputed.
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
        std::shared_ptr<const gko::LinOp> prolong_;
        std::shared_ptr<const gko::LinOp> restrict_;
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
            throw std::invalid_argument("neon::PmisExt: the matrix is not convertible to Csr");
        }
        auto out = csr::create(op->get_executor());
        convertible->convert_to(out);
        return std::move(out);
    }

    void generate(reuse_data_type* reuseData)
    {
        auto exec = this->get_executor();
#if GINKGO_BUILD_MPI
        if (dynamic_cast<const gko::experimental::distributed::DistributedBase*>(system_matrix_.get(
            )))
        {
            if (!generateDistributed<gko::int64>(reuseData)
                && !generateDistributed<gko::int32>(reuseData))
            {
                throw std::invalid_argument("neon::PmisExt: the distributed matrix is not a "
                                            "gko::experimental::distributed::Matrix of the value "
                                            "and index types of the level");
            }
            return;
        }
#endif
        auto A = asCsr(system_matrix_);
        std::shared_ptr<const csr> prolong, restrict;
        if (reuseData && reuseData->initialized_)
        {
            prolong = gko::as<const csr>(reuseData->prolong_);
            restrict = gko::as<const csr>(reuseData->restrict_);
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
        auto coarseOp = gko::share(
            csr::create(exec, gko::dim<2> {prolong->get_size()[1], prolong->get_size()[1]})
        );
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

#if GINKGO_BUILD_MPI
    /** The level of a distributed matrix; false if the matrix is not of this global index type. */
    template<typename GlobalIndexType>
    bool generateDistributed(reuse_data_type* reuseData)
    {
        using dist = gko::experimental::distributed::Matrix<ValueType, IndexType, GlobalIndexType>;
        auto in = std::dynamic_pointer_cast<const dist>(system_matrix_);
        if (!in) return false;
        auto exec = this->get_executor();
        auto comm = in->get_communicator();
        // the distributed product needs Csr blocks
        std::shared_ptr<const dist> A = in;
        if (!std::dynamic_pointer_cast<const csr>(A->get_diag_matrix())
            || !std::dynamic_pointer_cast<const csr>(A->get_off_diag_matrix()))
        {
            auto fine = gko::share(dist::create(exec, comm, csr::create(exec), csr::create(exec)));
            gko::as<gko::ConvertibleTo<dist>>(in.get())->convert_to(fine.get());
            this->set_fine_op(fine);
            A = fine;
        }
        std::shared_ptr<const dist> prolong, restrict;
        if (reuseData && reuseData->initialized_)
        {
            prolong = gko::as<const dist>(reuseData->prolong_);
            restrict = gko::as<const dist>(reuseData->restrict_);
        }
        else
        {
            prolong = distributedInterpolation<GlobalIndexType>(A.get());
            auto r = gko::share(dist::create(exec, A->get_row_gatherer()));
            prolong->transpose(r);
            restrict = r;
        }
        // P^T (A P); input and output of a product must not alias
        auto ap = dist::create(exec, A->get_row_gatherer());
        A->multiply(prolong, ap);
        auto coarseOp = gko::share(dist::create(exec, A->get_row_gatherer()));
        restrict->multiply(ap, coarseOp);
        this->set_multigrid_level(prolong, coarseOp, restrict);
        if (reuseData && !reuseData->initialized_)
        {
            reuseData->prolong_ = prolong;
            reuseData->restrict_ = restrict;
            reuseData->size_ = system_matrix_->get_size();
            reuseData->initialized_ = true;
        }
        return true;
    }

    /** The values of a distributed vector (one column, local part `local`) at the halo columns of
     * the off-diagonal block of `m`, in the order of these columns. Collective. */
    template<typename DistMatrix>
    static std::vector<double>
    gatherHalo(const DistMatrix& m, gko::size_type globalSize, const std::vector<double>& local)
    {
        auto host = m.get_executor();
        auto v = gko::experimental::distributed::Vector<double>::create(
            host, m.get_communicator(), gko::dim<2> {globalSize, 1}, gko::dim<2> {local.size(), 1}
        );
        std::copy(local.begin(), local.end(), v->get_local_values());
        const auto nHalo = m.get_off_diag_matrix()->get_size()[1];
        // the receive vector as gko::experimental::distributed::Matrix::apply builds it
        const auto gatherer = m.get_row_gatherer();
        auto out = gko::experimental::distributed::Vector<double>::create(
            host,
            m.get_communicator(),
            gko::dim<2> {gatherer->get_size()[0], 1},
            gko::dim<2> {nHalo, 1}
        );
        auto request = gatherer->apply_async(v, out);
        request.wait();
        return std::vector<double>(
            out->get_const_local_values(), out->get_const_local_values() + nHalo
        );
    }

    /** Coarsening and interpolation of a distributed matrix on the host; returns P on the executor
     * of the level, with the row partition of the matrix and a new coarse column partition. */
    template<typename GlobalIndexType>
    std::shared_ptr<
        const gko::experimental::distributed::Matrix<ValueType, IndexType, GlobalIndexType>>
    distributedInterpolation(
        const gko::experimental::distributed::Matrix<ValueType, IndexType, GlobalIndexType>* matrix
    ) const
    {
        using G = GlobalIndexType;
        using dist = gko::experimental::distributed::Matrix<ValueType, IndexType, G>;
        using gko::experimental::distributed::build_partition_from_local_size;
        auto exec = this->get_executor();
        auto host = exec->get_master();
        auto comm = matrix->get_communicator();
        const int rank = comm.rank();
        const auto nGlobal = matrix->get_size()[0];
        const double theta = parameters_.strength_threshold;

        // the rows of this rank with global column indices, row-major
        gko::matrix_data<ValueType, G> aData;
        matrix->write(aData);
        const auto part = matrix->get_row_partition();
        if (!part || static_cast<int>(part->get_num_ranges()) != comm.size())
        {
            throw std::invalid_argument(
                "neon::PmisExt: the distributed matrix needs one contiguous range of rows per rank"
            );
        }
        const G rowOffset = exec->copy_val_to_host(part->get_range_bounds() + rank);
        const G rowEnd = exec->copy_val_to_host(part->get_range_bounds() + rank + 1);
        const auto n = static_cast<IndexType>(rowEnd - rowOffset);
        auto rowPart = gko::share(build_partition_from_local_size<IndexType, G>(
            host, comm, static_cast<gko::size_type>(n)
        ));
        if (rowPart->get_range_bounds()[rank] != rowOffset || rowPart->get_size() != nGlobal)
        {
            throw std::invalid_argument(
                "neon::PmisExt: range r of the row partition is not on rank r"
            );
        }
        const auto& az = aData.nonzeros;
        std::vector<std::size_t> rp(static_cast<std::size_t>(n) + 1, 0);
        for (const auto& e : az)
        {
            if (e.row < rowOffset || e.row >= rowEnd)
            {
                throw std::runtime_error("neon::PmisExt: a row of another rank in the local matrix"
                );
            }
            ++rp[static_cast<std::size_t>(e.row - rowOffset) + 1];
        }
        for (IndexType i = 0; i < n; ++i)
            rp[i + 1] += rp[i];

        // strong part S of the matrix (with its values); diag, and dWeak = diagonal + weak
        // couplings
        std::vector<ValueType> diag(n, ValueType {}), dWeak(n, ValueType {});
        gko::matrix_data<ValueType, G> sData {gko::dim<2> {nGlobal, nGlobal}};
        for (IndexType i = 0; i < n; ++i)
        {
            const G gi = rowOffset + i;
            for (auto e = rp[i]; e < rp[i + 1]; ++e)
            {
                if (az[e].column == gi) diag[i] += az[e].value;
            }
            const double sgn = diag[i] < ValueType {} ? -1.0 : 1.0;
            double mx = 0.0;
            for (auto e = rp[i]; e < rp[i + 1]; ++e)
            {
                if (az[e].column != gi) mx = std::max(mx, -sgn * az[e].value);
            }
            dWeak[i] = diag[i];
            for (auto e = rp[i]; e < rp[i + 1]; ++e)
            {
                if (az[e].column == gi) continue;
                const double m = -sgn * az[e].value;
                if (m > 0.0 && m >= theta * mx)
                {
                    sData.nonzeros.emplace_back(gi, az[e].column, az[e].value);
                }
                else
                {
                    dWeak[i] += az[e].value;
                }
            }
        }
        const auto makeHost = [&]()
        { return gko::share(dist::create(host, comm, csr::create(host), csr::create(host))); };
        auto S = makeHost();
        S->read_distributed(sData, rowPart, rowPart);
        auto St = makeHost();
        S->transpose(St);
        const auto sd = gko::as<const csr>(S->get_diag_matrix());
        const auto so = gko::as<const csr>(S->get_off_diag_matrix());
        const auto td = gko::as<const csr>(St->get_diag_matrix());
        const auto to = gko::as<const csr>(St->get_off_diag_matrix());
        const auto* sdP = sd->get_const_row_ptrs();
        const auto* sdC = sd->get_const_col_idxs();
        const auto* sdV = sd->get_const_values();
        const auto* soP = so->get_const_row_ptrs();
        const auto* soC = so->get_const_col_idxs();
        const auto* soV = so->get_const_values();
        const auto* tdP = td->get_const_row_ptrs();
        const auto* tdC = td->get_const_col_idxs();
        const auto* toP = to->get_const_row_ptrs();
        const auto* toC = to->get_const_col_idxs();
        const auto haloS = [&](const std::vector<double>& v) { return gatherHalo(*S, nGlobal, v); };
        const auto haloT = [&](const std::vector<double>& v)
        { return gatherHalo(*St, nGlobal, v); };

        // PMIS; weight: strong dependences on the point on all ranks + tie-break of the global row
        std::vector<double> weight(n), status(n), next(n);
        long long nUndecided = 0;
        for (IndexType i = 0; i < n; ++i)
        {
            const bool any = sdP[i + 1] > sdP[i] || soP[i + 1] > soP[i];
            weight[i] = static_cast<double>((tdP[i + 1] - tdP[i]) + (toP[i + 1] - toP[i]))
                      + tieBreak(static_cast<std::uint64_t>(rowOffset + i));
            status[i] = any ? undecided : fine;
            nUndecided += any;
        }
        const auto sumRanks = [&](long long local)
        {
            long long global = 0;
            MPI_Allreduce(&local, &global, 1, MPI_LONG_LONG, MPI_SUM, comm.get());
            return global;
        };
        nUndecided = sumRanks(nUndecided);
        const auto weightS = haloS(weight);
        const auto weightT = haloT(weight);
        while (nUndecided > 0)
        {
            const auto statusS = haloS(status);
            const auto statusT = haloT(status);
            // an undecided point heavier than all undecided points it is connected to: C
            for (IndexType i = 0; i < n; ++i)
            {
                next[i] = status[i];
                if (status[i] != undecided) continue;
                bool isMax = true;
                for (auto e = sdP[i]; e < sdP[i + 1] && isMax; ++e)
                {
                    if (status[sdC[e]] == undecided) isMax = weight[i] > weight[sdC[e]];
                }
                for (auto e = soP[i]; e < soP[i + 1] && isMax; ++e)
                {
                    if (statusS[soC[e]] == undecided) isMax = weight[i] > weightS[soC[e]];
                }
                for (auto e = tdP[i]; e < tdP[i + 1] && isMax; ++e)
                {
                    if (status[tdC[e]] == undecided) isMax = weight[i] > weight[tdC[e]];
                }
                for (auto e = toP[i]; e < toP[i + 1] && isMax; ++e)
                {
                    if (statusT[toC[e]] == undecided) isMax = weight[i] > weightT[toC[e]];
                }
                if (isMax) next[i] = coarse;
            }
            // undecided points that strongly depend on a C point: F
            const auto nextS = haloS(next);
            long long left = 0;
            for (IndexType i = 0; i < n; ++i)
            {
                status[i] = next[i];
                if (next[i] != undecided) continue;
                bool toFine = false;
                for (auto e = sdP[i]; e < sdP[i + 1] && !toFine; ++e)
                {
                    toFine = next[sdC[e]] == coarse;
                }
                for (auto e = soP[i]; e < soP[i + 1] && !toFine; ++e)
                {
                    toFine = nextS[soC[e]] == coarse;
                }
                if (toFine) status[i] = fine;
                left += status[i] == undecided;
            }
            left = sumRanks(left);
            if (left >= nUndecided)
            {
                throw std::runtime_error("neon::PmisExt: no progress in the coarsening");
            }
            nUndecided = left;
        }

        // coarse numbering: the C points of rank r are a contiguous range
        IndexType nCoarse = 0;
        for (IndexType i = 0; i < n; ++i)
            nCoarse += status[i] == coarse;
        auto coarsePart = gko::share(build_partition_from_local_size<IndexType, G>(
            host, comm, static_cast<gko::size_type>(nCoarse)
        ));
        const auto nCoarseGlobal = coarsePart->get_size();
        if (nCoarseGlobal == 0)
        {
            throw std::runtime_error(
                "neon::PmisExt: no coarse points (the matrix has no strong connections)"
            );
        }
        const G coarseOffset = coarsePart->get_range_bounds()[rank];
        std::vector<double> cGlobal(n, -1.0), rowGlobal(n);
        {
            IndexType c = 0;
            for (IndexType i = 0; i < n; ++i)
            {
                rowGlobal[i] = static_cast<double>(rowOffset + i);
                if (status[i] == coarse) cGlobal[i] = static_cast<double>(coarseOffset + c++);
            }
        }
        // beta_k: sum of the strong couplings of the F point k to C points
        const auto statusS = haloS(status);
        std::vector<double> beta(n, 0.0);
        for (IndexType k = 0; k < n; ++k)
        {
            if (status[k] == coarse) continue;
            for (auto e = sdP[k]; e < sdP[k + 1]; ++e)
            {
                if (status[sdC[e]] == coarse) beta[k] += sdV[e];
            }
            for (auto e = soP[k]; e < soP[k + 1]; ++e)
            {
                if (statusS[soC[e]] == coarse) beta[k] += soV[e];
            }
        }
        const auto betaS = haloS(beta);
        const auto cGlobalS = haloS(cGlobal);
        const auto rowGlobalS = haloS(rowGlobal);

        // N = (I + A_FF^s / beta) A_FC^s on the F rows; D_i
        gko::matrix_data<ValueType, G> gData {gko::dim<2> {nGlobal, nGlobal}};
        gko::matrix_data<ValueType, G> fcData {gko::dim<2> {nGlobal, nCoarseGlobal}};
        std::vector<ValueType> dRow(dWeak);
        for (IndexType i = 0; i < n; ++i)
        {
            if (status[i] == coarse) continue;
            const G gi = rowOffset + i;
            gData.nonzeros.emplace_back(gi, gi, ValueType {1});
            const auto strongEntry = [&](bool isCoarse, double b, double cg, G gj, ValueType a)
            {
                if (isCoarse)
                {
                    fcData.nonzeros.emplace_back(gi, static_cast<G>(cg), a);
                }
                else if (b == 0.0)
                {
                    dRow[i] += a;
                }
                else
                {
                    gData.nonzeros.emplace_back(gi, gj, a / static_cast<ValueType>(b));
                }
            };
            for (auto e = sdP[i]; e < sdP[i + 1]; ++e)
            {
                const auto j = sdC[e];
                strongEntry(status[j] == coarse, beta[j], cGlobal[j], rowOffset + j, sdV[e]);
            }
            for (auto e = soP[i]; e < soP[i + 1]; ++e)
            {
                const auto j = soC[e];
                strongEntry(
                    statusS[j] == coarse,
                    betaS[j],
                    cGlobalS[j],
                    static_cast<G>(rowGlobalS[j]),
                    soV[e]
                );
            }
        }
        auto gMat = makeHost();
        gMat->read_distributed(gData, rowPart, rowPart);
        auto fcMat = makeHost();
        fcMat->read_distributed(fcData, rowPart, coarsePart);
        auto nMat = makeHost();
        gMat->multiply(fcMat, nMat);
        const auto nd = gko::as<const csr>(nMat->get_diag_matrix());
        const auto no = gko::as<const csr>(nMat->get_off_diag_matrix());
        std::vector<double> coarseIds(nCoarse);
        for (IndexType c = 0; c < nCoarse; ++c)
            coarseIds[c] = static_cast<double>(coarseOffset + c);
        const auto coarseIdsN = gatherHalo(*nMat, nCoarseGlobal, coarseIds);

        // the rows of P as global triplets
        const std::size_t pmx = parameters_.max_row_entries;
        std::vector<G> pRows, pCols;
        std::vector<ValueType> pVals;
        std::vector<std::pair<G, ValueType>> row;
        std::unordered_map<G, std::size_t> position;
        for (IndexType i = 0; i < n; ++i)
        {
            const G gi = rowOffset + i;
            row.clear();
            if (status[i] == coarse)
            {
                row.emplace_back(static_cast<G>(cGlobal[i]), ValueType {1});
            }
            else
            {
                position.clear();
                const auto add = [&](G c, ValueType v)
                {
                    const auto [it, isNew] = position.emplace(c, row.size());
                    if (isNew) row.emplace_back(c, v);
                    else
                        row[it->second].second += v;
                };
                for (auto e = nd->get_const_row_ptrs()[i]; e < nd->get_const_row_ptrs()[i + 1]; ++e)
                {
                    add(coarseOffset + nd->get_const_col_idxs()[e], nd->get_const_values()[e]);
                }
                for (auto e = no->get_const_row_ptrs()[i]; e < no->get_const_row_ptrs()[i + 1]; ++e)
                {
                    add(static_cast<G>(coarseIdsN[no->get_const_col_idxs()[e]]),
                        no->get_const_values()[e]);
                }
                // a row whose weak couplings cancel the diagonal: scale with the diagonal alone
                ValueType d = dRow[i];
                if (!(std::abs(d) > 1e-10 * std::abs(diag[i]))) d = diag[i];
                for (auto& cv : row)
                    cv.second = -cv.second / d;
                if (pmx > 0 && row.size() > pmx)
                {
                    ValueType total {};
                    for (const auto& cv : row)
                        total += cv.second;
                    std::partial_sort(
                        row.begin(),
                        row.begin() + static_cast<std::ptrdiff_t>(pmx),
                        row.end(),
                        [](const auto& a, const auto& b)
                        {
                            return std::abs(a.second) > std::abs(b.second)
                                || (std::abs(a.second) == std::abs(b.second) && a.first < b.first);
                        }
                    );
                    row.resize(pmx);
                    ValueType kept {};
                    for (const auto& cv : row)
                        kept += cv.second;
                    if (kept != ValueType {})
                    {
                        for (auto& cv : row)
                            cv.second *= total / kept;
                    }
                }
                std::sort(
                    row.begin(),
                    row.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; }
                );
            }
            for (const auto& [c, v] : row)
            {
                pRows.push_back(gi);
                pCols.push_back(c);
                pVals.push_back(v);
            }
        }

        // P on the executor of the level, on the row partition of the matrix
        auto coarsePartExec = gko::share(build_partition_from_local_size<IndexType, G>(
            exec, comm, static_cast<gko::size_type>(nCoarse)
        ));
        gko::device_matrix_data<ValueType, G> pData {
            exec,
            gko::dim<2> {nGlobal, nCoarseGlobal},
            gko::array<G> {exec, pRows.begin(), pRows.end()},
            gko::array<G> {exec, pCols.begin(), pCols.end()},
            gko::array<ValueType> {exec, pVals.begin(), pVals.end()}
        };
        auto prolong = gko::share(dist::create(exec, matrix->get_row_gatherer()));
        prolong->read_distributed(
            pData, part, coarsePartExec, gko::experimental::distributed::assembly_mode::local_only
        );
        return prolong;
    }
#endif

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
        for (IndexType i = 0; i < n; ++i)
            tPtr[i + 1] += tPtr[i];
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
            for (auto e = rp[i]; e < rp[i + 1] && !any; ++e)
                any = strong[e];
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
                    for (const auto& cv : row)
                        total += cv.second;
                    std::partial_sort(
                        row.begin(),
                        row.begin() + static_cast<std::ptrdiff_t>(pmx),
                        row.end(),
                        [](const auto& a, const auto& b)
                        {
                            return std::abs(a.second) > std::abs(b.second)
                                || (std::abs(a.second) == std::abs(b.second) && a.first < b.first);
                        }
                    );
                    row.resize(pmx);
                    ValueType kept {};
                    for (const auto& cv : row)
                        kept += cv.second;
                    if (kept != ValueType {})
                    {
                        for (auto& cv : row)
                            cv.second *= total / kept;
                    }
                }
                std::sort(
                    row.begin(),
                    row.end(),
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
    return {
        {"neon::PmisExt",
         [](const gko::config::pnode& config,
            const gko::config::registry&,
            gko::config::type_descriptor) -> gko::deferred_factory_parameter<gko::LinOpFactory>
         {
             auto params = PmisExt<ValueType, IndexType>::build();
             for (const auto& [key, value] : config.get_map())
             {
                 if (key == "type" || key == "value_type") continue;
                 if (key == "strength_threshold") params.with_strength_threshold(value.get_real());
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
         }}
    };
}

} // namespace NeoN::la::ginkgo

#endif
