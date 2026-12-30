// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#if NF_WITH_GINKGO

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

#include "NeoN/linearAlgebra/ginkgo.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/memory/umpire.hpp"

namespace
{

// Translate Ginkgo's short-form stopping criteria ({iteration: 100, initial_residual_norm: 0.1})
// into the typed list ([{type: Iteration, max_iters: 100}, {type: ResidualNorm, ...}]), with the
// mapping of Ginkgo's own parse_minimal_criteria. The Krylov solvers accept both forms; solver::Ir
// only takes the typed one.
gko::config::pnode typedCriteria(const gko::config::pnode& shortForm)
{
    using pnode = gko::config::pnode;
    static const std::map<std::string, std::pair<std::string, std::string>> residualCriteria = {
        {"relative_residual_norm", {"ResidualNorm", "rhs_norm"}},
        {"initial_residual_norm", {"ResidualNorm", "initial_resnorm"}},
        {"absolute_residual_norm", {"ResidualNorm", "absolute"}},
        {"relative_implicit_residual_norm", {"ImplicitResidualNorm", "rhs_norm"}},
        {"initial_implicit_residual_norm", {"ImplicitResidualNorm", "initial_resnorm"}},
        {"absolute_implicit_residual_norm", {"ImplicitResidualNorm", "absolute"}}
    };
    pnode::array_type typed;
    for (const auto& [key, value] : shortForm.get_map())
    {
        if (key == "iteration")
        {
            typed.emplace_back(
                pnode::map_type {{"type", pnode {std::string("Iteration")}}, {"max_iters", value}}
            );
        }
        else if (key == "time")
        {
            typed.emplace_back(
                pnode::map_type {{"type", pnode {std::string("Time")}}, {"time_limit", value}}
            );
        }
        else if (auto it = residualCriteria.find(key); it != residualCriteria.end())
        {
            typed.emplace_back(pnode::map_type {
                {"type", pnode {it->second.first}},
                {"baseline", pnode {it->second.second}},
                {"reduction_factor", value}
            });
        }
        else
        {
            NF_THROW("Unknown Ginkgo stopping criterion " + key);
        }
    }
    return pnode {typed};
}

}

gko::config::pnode NeoN::la::ginkgo::parse(const Dictionary& dictIn)
{
    Dictionary dict = dictIn;
    // Whether the entry key holds the string value, stored as std::string or const char*.
    auto holdsString = [&dict](const std::string& key, const std::string& value)
    {
        if (!dict.contains(key)) return false;
        const auto& entry = dict[key];
        if (entry.type() == typeid(std::string)) return std::any_cast<std::string>(entry) == value;
        if (entry.type() == typeid(const char*)) return std::any_cast<const char*>(entry) == value;
        return false;
    };

    // remove 'solver Ginkgo;' entry. Only a string is the backend key: solver::Ir carries its inner
    // solver as a sub-dictionary under 'solver'.
    if (holdsString("solver", "Ginkgo"))
    {
        dict.remove("solver");
    }

    // At the top level 'solver' selects the backend, so a top-level solver::Ir gives its inner
    // solver under 'preconditioner', which Ginkgo's Ir rejects; rename it to Ir's 'solver' key.
    if (holdsString("type", "solver::Ir") && dict.contains("preconditioner")
        && !dict.contains("solver"))
    {
        dict.insert("solver", dict["preconditioner"]);
        dict.remove("preconditioner");
    }

    if (dict.contains("coupled"))
    {
        dict.remove("coupled");
    }

    // 'reuseSetup' controls reusing the preconditioner setup across solves (see
    // GinkgoSolver::generateSolver); it is not a Ginkgo config key.
    if (dict.contains("reuseSetup"))
    {
        dict.remove("reuseSetup");
    }

    // 'reportName' is a human-readable solver label (e.g. DICPCG) carried for
    // residual reporting; it is not a Ginkgo config key.
    if (dict.contains("lagSetup"))
    {
        dict.remove("lagSetup");
    }

    if (dict.contains("reportName"))
    {
        dict.remove("reportName");
    }

    // 'l1ScaledResidual' opts into the L1-scaled residual stopping criterion
    // (handled separately via readL1ResidualControl); it is not a Ginkgo config key.
    if (dict.contains("l1ScaledResidual"))
    {
        dict.remove("l1ScaledResidual");
    }

    // 'preconditionerWrapper' names a user wrapper around the preconditioner (see
    // preconditionerWrappers); it is not a Ginkgo config key.
    if (dict.contains("preconditionerWrapper"))
    {
        dict.remove("preconditionerWrapper");
    }

    // 'checkFrequency' controls how often the L1 criterion evaluates the true residual
    // (handled via readL1ResidualControl); it is not a Ginkgo config key.
    if (dict.contains("checkFrequency"))
    {
        dict.remove("checkFrequency");
    }

    // 'minIter' / 'minIterFactor' steer the L1 criterion's minimum iteration count
    // (handled via readL1ResidualControl and the NeoFOAM PDESolver minIter steering);
    // they are not Ginkgo config keys.
    for (const auto& key : {std::string("minIter"), std::string("minIterFactor")})
    {
        if (dict.contains(key))
        {
            dict.remove(key);
        }
    }

    // check if an external file name is given
    if (dict.contains("configFile"))
    {
        std::string fn_str {};
        auto fn = dict["configFile"];
        if (fn.type() == typeid(std::string))
        {
            fn_str = std::any_cast<std::string>(fn);
        }
        else
        {
            auto token = std::any_cast<TokenList>(fn);
            std::stringstream s;
            if (token.empty())
            {
                throw std::runtime_error("configFile token list is empty");
            }

            for (sizeType i = 0; i + 1 < token.size(); ++i)
            {
                s << token.next<std::string>() << '/';
            }

            s << token.next<std::string>();
            fn_str = s.str();
        }

        return gko::ext::config::parse_json_file(fn_str);
    }

    auto parseData = [&](auto key)
    {
        auto parseAny = [&](auto blueprint)
        {
            using value_type = decltype(blueprint);
            if (dict[key].type() == typeid(value_type))
            {
                if constexpr (std::is_same_v<value_type, float>)
                    return gko::config::pnode(static_cast<double>(dict.get<value_type>(key)));
                else
                    return gko::config::pnode(dict.get<value_type>(key));
            }
            else
            {
                return gko::config::pnode();
            }
        };

        if (auto node = parseAny(std::string()))
        {
            return node;
        }
        if (auto node = parseAny(static_cast<const char*>(nullptr)))
        {
            return node;
        }
        if (auto node = parseAny(int {}))
        {
            return node;
        }
        if (auto node = parseAny(static_cast<unsigned int>(0)))
        {
            return node;
        }
        if (auto node = parseAny(double {}))
        {
            return node;
        }
        if (auto node = parseAny(float {}))
        {
            return node;
        }
        if (auto node = parseAny(bool {}))
        {
            return node;
        }

        NF_THROW("Dictionary key " + key + " has unsupported type: " + dict[key].type().name());
    };
    gko::config::pnode::map_type result;
    for (const auto& key : dict.keys())
    {
        gko::config::pnode node;
        if (dict.isDict(key))
        {
            node = parse(dict.subDict(key));
        }
        else
        {
            node = parseData(key);
        }
        result.emplace(key, node);
    }
    if (holdsString("type", "solver::Ir") && result.contains("criteria")
        && result.at("criteria").get_tag() == gko::config::pnode::tag_t::map
        && !result.at("criteria").get("type"))
    {
        result["criteria"] = typedCriteria(result.at("criteria"));
    }
    return gko::config::pnode {result};
}


namespace
{

// One memoized Ginkgo executor per NeoN executor kind (variant index: 0 Serial, 1 CPU, 2 GPU).
std::array<std::shared_ptr<gko::Executor>, 3>& gkoExecutorCache()
{
    static std::array<std::shared_ptr<gko::Executor>, 3> cache;
    return cache;
}

#if NF_WITH_UMPIRE && GKO_HAVE_UMPIRE
// Device executor that allocates from NeoN's Umpire DEVICE_POOL, so NeoN and Ginkgo share one pool.
// Umpire pools are not stream-ordered; this is safe because Ginkgo runs on the same Kokkos stream.
std::shared_ptr<gko::Executor> createPooledGkoExecutor(Kokkos::DefaultExecutionSpace space)
{
#if defined(KOKKOS_ENABLE_CUDA)
    return gko::CudaExecutor::create(
        Kokkos::device_id(),
        gko::ext::kokkos::create_default_host_executor(),
        std::make_shared<gko::UmpireCudaAllocator>("DEVICE_POOL"),
        space.cuda_stream()
    );
#elif defined(KOKKOS_ENABLE_HIP)
    return gko::HipExecutor::create(
        Kokkos::device_id(),
        gko::ext::kokkos::create_default_host_executor(),
        std::make_shared<gko::UmpireHipAllocator>("DEVICE_POOL"),
        space.hip_stream()
    );
#else
    return gko::ext::kokkos::create_executor(space);
#endif
}
#endif

std::shared_ptr<gko::Executor> createGkoExecutor(NeoN::Executor exec)
{
    // Defer to Ginkgo's Kokkos extension instead of a hand-rolled #ifdef mapping. Each NeoN
    // executor exposes its backing Kokkos execution space as ExecType::exec (Kokkos::Serial,
    // DefaultHostExecutionSpace or DefaultExecutionSpace), which is exactly what create_executor
    // consumes. Crucially it threads the Kokkos execution-space stream, host executor and
    // memory-space-matched device allocator through to the Ginkgo executor, so Ginkgo runs on the
    // same stream Kokkos filled the matrix/RHS views on rather than on Ginkgo's default stream.
    return std::visit(
        [](auto concreteExec) -> std::shared_ptr<gko::Executor>
        {
            using ExecType = std::decay_t<decltype(concreteExec)>;
#if NF_WITH_UMPIRE && GKO_HAVE_UMPIRE
            if constexpr (std::is_same_v<ExecType, NeoN::GPUExecutor>)
            {
                if (NeoN::UmpireMempoolHandler::hasPool(NeoN::MemorySpace::GPU))
                {
                    return createPooledGkoExecutor(typename ExecType::exec {});
                }
            }
#endif
            return gko::ext::kokkos::create_executor(typename ExecType::exec {});
        },
        exec
    );
}

} // namespace

// Memoized: GinkgoSolver is reconstructed on every solve, and creating a fresh Ginkgo executor each
// time is wasteful -- e.g. a CUDA executor rebuilds its cuBLAS/cuSPARSE handles on construction.
// Return a stable executor per NeoN executor kind so every solve shares it. The cache is released
// in a Kokkos finalize hook so the executor is destroyed while the device is still alive.
//
// NOTE the cache is keyed by NeoN executor kind (variant index), not by device id, so a single
// process driving more than one device of the same kind would share one executor. That matches the
// usual one-device-per-rank HPC layout; revisit if intra-process multi-device support is added.
std::shared_ptr<gko::Executor> NeoN::la::ginkgo::getGkoExecutor(NeoN::Executor exec)
{
    // Register the finalize hook exactly once, on first use, so the cached executors are released
    // while the Kokkos device (and its CUDA context) is still alive.
    static std::once_flag hookFlag;
    std::call_once(
        hookFlag,
        []
        {
            Kokkos::push_finalize_hook(
                []
                {
                    for (auto& e : gkoExecutorCache())
                    {
                        e.reset();
                    }
                }
            );
        }
    );

    // Guard the lazy fill: magic-static initialisation protects the array's construction but not
    // these element writes, so a mutex is needed if executors are ever built from several threads.
    static std::mutex cacheMutex;
    const std::lock_guard<std::mutex> guard {cacheMutex};
    auto& cache = gkoExecutorCache();
    const sizeType idx = exec.index();
    if (!cache[idx])
    {
        cache[idx] = createGkoExecutor(exec);
    }
    return cache[idx];
}


namespace NeoN::la::ginkgo
{

label computeNRows(const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>& sys)
{
    return 3 * sys.rhs().size();
}

label computeNRows(const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>& sys)
{
    return sys.rhs().size();
}

/*@brief create a new array by copying from view into ptr*/
template<typename T>
auto gkoCopyArray(std::shared_ptr<const gko::Executor> exec, std::span<T> values)
{
    return gko::make_const_array_view(exec, values.size(), values.data()).copy_to_array();
}

/* @brief create a ginkgo csr matrix by creating views into Csr<scalar> avoiding copies */
template<typename IndexType>
std::shared_ptr<const gko::LinOp>
createGkoMtxImpl(std::shared_ptr<const gko::Executor> exec, const CSRMatrix<scalar, IndexType>& mtx)
{
    const auto [coeffsV, sparsityV] = mtx.view();

    // NOTE we get a const view of the system but need a non const view to vals and indices
    auto vals = gko::array<scalar>::const_view(
        exec, static_cast<gko::size_type>(coeffsV.size()), coeffsV.data()
    );
    auto col = gko::array<IndexType>::const_view(
        exec, static_cast<gko::size_type>(sparsityV.colIdxs.size()), sparsityV.colIdxs.data()
    );
    auto row = gko::array<IndexType>::const_view(
        exec, static_cast<gko::size_type>(sparsityV.rowOffs.size()), sparsityV.rowOffs.data()
    );

    auto nrows = static_cast<gko::size_type>(mtx.nRows());
    return gko::share(gko::matrix::Csr<scalar, IndexType>::create_const(
        exec, gko::dim<2> {nrows, nrows}, std::move(vals), std::move(col), std::move(row)
    ));
}

template<typename IndexType>
std::shared_ptr<const gko::LinOp>
createGkoMtxImpl(std::shared_ptr<const gko::Executor> exec, const COOMatrix<scalar, IndexType>& mtx)
{
    const auto [coeffsV, sparsityV] = mtx.view();

    // NOTE we get a const view of the system but need a non const view to vals and indices
    auto vals = gko::array<scalar>::const_view(
        exec, static_cast<gko::size_type>(coeffsV.size()), coeffsV.data()
    );
    auto col = gko::array<IndexType>::const_view(
        exec, static_cast<gko::size_type>(sparsityV.colIdxs.size()), sparsityV.colIdxs.data()
    );
    // sparsityV.rowOffs holds COO per-entry row indices; Ginkgo Csr::create_const needs
    // CSR row offsets (size nRows+1), which live in CooSparsityPattern::rowOffs_.
    const auto& csrRowOffs = mtx.rowOffs();
    auto row = gko::array<IndexType>::const_view(
        exec, static_cast<gko::size_type>(csrRowOffs.size()), csrRowOffs.view().data()
    );

    auto nrows = static_cast<gko::size_type>(csrRowOffs.size() - 1);
    return gko::share(gko::matrix::Csr<scalar, IndexType>::create_const(
        exec, gko::dim<2> {nrows, nrows}, std::move(vals), std::move(col), std::move(row)
    ));
}

template<typename IndexType>
std::shared_ptr<const gko::LinOp>
createGkoMtxImpl(std::shared_ptr<const gko::Executor> exec, const CSRMatrix<Vec3, IndexType>& mtx)
{
    const auto rowsCopy = unpackRowOffs(mtx.rowOffs());
    const auto colsCopy = unpackColIdx(mtx.colIdxs(), rowsCopy, mtx.rowOffs());
    const auto valuesCopy = unpackMtxValues(mtx.values(), mtx.rowOffs(), rowsCopy);

    auto nrows = static_cast<gko::size_type>(3 * mtx.nRows());
    return gko::share(gko::matrix::Csr<scalar, IndexType>::create(
        exec,
        gko::dim<2> {nrows, nrows},
        gkoCopyArray(exec, valuesCopy.view()),
        gkoCopyArray(exec, colsCopy.view()),
        gkoCopyArray(exec, rowsCopy.view())
    ));
}

template<typename IndexType>
std::shared_ptr<const gko::LinOp>
createGkoMtxImpl(std::shared_ptr<const gko::Executor>, const COOMatrix<Vec3, IndexType>&)
{
    NF_THROW("createGkoMtxImpl: COOMatrix<Vec3> is not supported");
}

template<typename NeoNMatrixType>
std::shared_ptr<const gko::LinOp> createGkoMtx(const NeoNMatrixType& mtx)
{
    auto exec = getGkoExecutor(mtx.exec());
    return createGkoMtxImpl(exec, mtx);
}


template<typename VectorType>
SolverStatsEntry solve_impl(
    std::shared_ptr<const gko::Executor> exec,
    const VectorType& rhs,
    VectorType& xIn,
    std::shared_ptr<const gko::LinOp> mtx,
    std::unique_ptr<gko::LinOp> solver,
    const L1ResidualControl* l1Control = nullptr
)
{
    exec->synchronize();
    auto startEval = std::chrono::steady_clock::now();

    using vec = gko::matrix::MultiVector<scalar>;
    label nrows = rhs.size();
    const auto b = gkoVecView(exec, rhs.data(), nrows);
    auto x = gkoVecView(exec, xIn.data(), nrows);

    // L1-scaled residual path: stop and report on the scaled residual.
    if (l1Control != nullptr)
    {
        auto l1Res = solveWithL1Stop(exec, mtx, b, x, solver.get(), *l1Control);
        exec->synchronize();
        auto endEval = std::chrono::steady_clock::now();
        auto duration =
            static_cast<scalar>(
                std::chrono::duration_cast<std::chrono::microseconds>(endEval - startEval).count()
            )
            / 1000.0;
        return {
            static_cast<sizeType>(l1Res.numIter), l1Res.initResNorm, l1Res.finalResNorm, duration
        };
    }

    // copy of rhs to compute the initial residual inline
    auto rhsCopy = VectorType(rhs);
    auto res = gkoVecView(exec, rhsCopy.data(), nrows);

    auto one = gko::initialize<vec>({1.0}, exec);
    auto neg_one = gko::initialize<vec>({-1.0}, exec);
    mtx->apply(one, x, neg_one, res);

    auto init = gko::initialize<vec>({0.0}, exec);
    res->compute_norm2(init);
    scalar initResNorm = retrieve(init);

    std::shared_ptr<const gko::log::Convergence<scalar>> logger =
        gko::log::Convergence<scalar>::create();
    solver->add_logger(logger);
    solver->apply(b, x);

    scalar finalResNorm = retrieve(gko::as<vec>(logger->get_residual_norm()));
    auto numIter = static_cast<sizeType>(logger->get_num_iterations());
    exec->synchronize();

    auto endEval = std::chrono::steady_clock::now();
    auto duration =
        static_cast<scalar>(
            std::chrono::duration_cast<std::chrono::microseconds>(endEval - startEval).count()
        )
        / 1000.0;
    return {numIter, initResNorm, finalResNorm, duration};
}

SolverStats solve_impl(
    std::shared_ptr<const gko::Executor> exec,
    const Vector<Vec3>& rhs,
    Vector<Vec3>& xIn,
    std::shared_ptr<const gko::LinOp> mtx,
    std::unique_ptr<gko::LinOp> solver
)
{
    exec->synchronize();
    auto startEval = std::chrono::steady_clock::now();

    using vec = gko::matrix::MultiVector<scalar>;
    label nrows = rhs.size();
    const auto b = gkoVecView(exec, rhs.data(), nrows); // [nrows x 3]
    auto x = gkoVecView(exec, xIn.data(), nrows);       // [nrows x 3]

    auto rhsCopy = Vector<Vec3>(rhs);
    auto res = gkoVecView(exec, rhsCopy.data(), nrows);

    auto one = gko::initialize<vec>({1.0}, exec);
    auto neg_one = gko::initialize<vec>({-1.0}, exec);
    mtx->apply(one, x, neg_one, res);

    // compute_norm2 on [nrows x 3] writes a [1 x 3] result — one L2 norm per column.
    auto colNorms = [&](std::shared_ptr<gko::matrix::MultiVector<scalar>> v
                    ) -> std::array<scalar, 3>
    {
        auto nv = vec::create(exec, gko::dim<2> {1, 3});
        v->compute_norm2(nv);
        auto nh = vec::create(exec->get_host(), gko::dim<2> {1, 3});
        nh->copy_from(nv);
        return {nh->at(0, 0), nh->at(0, 1), nh->at(0, 2)};
    };
    auto initNorms = colNorms(res);

    std::shared_ptr<const gko::log::Convergence<scalar>> logger =
        gko::log::Convergence<scalar>::create();
    solver->add_logger(logger);
    solver->apply(b, x);

    auto rhsCopyFinal = Vector<Vec3>(rhs);
    auto resFinal = gkoVecView(exec, rhsCopyFinal.data(), nrows);
    mtx->apply(one, x, neg_one, resFinal);
    auto finalNorms = colNorms(resFinal);

    auto numIter = static_cast<sizeType>(logger->get_num_iterations());
    exec->synchronize();
    auto endEval = std::chrono::steady_clock::now();
    auto duration =
        static_cast<scalar>(
            std::chrono::duration_cast<std::chrono::microseconds>(endEval - startEval).count()
        )
        / 1000.0;

    SolverStats stats;
    for (int i = 0; i < 3; ++i)
        stats.entries.push_back({numIter, initNorms[i], finalNorms[i], duration});
    return stats;
}


std::map<std::string, PreconditionerWrapper>& preconditionerWrappers()
{
    static std::map<std::string, PreconditionerWrapper> wrappers;
    return wrappers;
}

namespace
{

/** The value buffer of the (local) Csr matrix, null for other operators. */
const void* localValues(const gko::LinOp* m)
{
    using csr = gko::matrix::Csr<scalar, localIdx>;
    if (auto c = dynamic_cast<const csr*>(m)) return c->get_const_values();
#ifdef NF_WITH_MPI_SUPPORT
    using dist = gko::experimental::distributed::Matrix<scalar, label, gko::int64>;
    if (auto d = dynamic_cast<const dist*>(m))
    {
        auto c = std::dynamic_pointer_cast<const csr>(d->get_local_matrix());
        return c ? c->get_const_values() : nullptr;
    }
#endif
    return nullptr;
}

/** True if `flag` holds on every rank of a distributed matrix (collective); `flag` otherwise. */
bool onAllRanks(const gko::LinOp* m, bool flag)
{
#ifdef NF_WITH_MPI_SUPPORT
    using dist = gko::experimental::distributed::Matrix<scalar, label, gko::int64>;
    if (auto d = dynamic_cast<const dist*>(m))
    {
        int mine = flag ? 1 : 0;
        int all = 0;
        MPI_Allreduce(&mine, &all, 1, MPI_INT, MPI_LAND, d->get_communicator().get());
        return all != 0;
    }
#endif
    return flag;
}

/** The kept preconditioners by configuration and value buffer. */
std::map<std::pair<std::string, const void*>, std::weak_ptr<LagState>>& lagRegistry()
{
    static std::map<std::pair<std::string, const void*>, std::weak_ptr<LagState>> registry;
    return registry;
}

std::uint64_t nextLagGeneration()
{
    static std::uint64_t generation = 0;
    return ++generation;
}

void appendDict(const Dictionary& d, std::string& out)
{
    auto keys = d.keys();
    std::sort(keys.begin(), keys.end());
    for (const auto& key : keys)
    {
        out += key + "=";
        if (d.isDict(key))
        {
            out += "{";
            appendDict(d.subDict(key), out);
            out += "}";
        }
        else if (d.isType<std::string>(key))
            out += d.get<std::string>(key);
        else if (d.isType<bool>(key))
            out += d.get<bool>(key) ? "true" : "false";
        else if (d.isType<int>(key))
            out += std::to_string(d.get<int>(key));
        else if (d.isType<label>(key))
            out += std::to_string(d.get<label>(key));
        else if (d.isType<scalar>(key))
            out += std::to_string(d.get<scalar>(key));
        else
            out += "?";
        out += ";";
    }
}

}

std::string GinkgoSolver::lagKey(const Dictionary& solverConfig)
{
    // everything but the stopping criteria: p and pFinal share a kept preconditioner
    std::string key;
    Dictionary d = solverConfig;
    for (const std::string drop :
         {"criteria", "reportName", "minIter", "minIterFactor", "checkFrequency"})
    {
        if (d.contains(drop)) d.remove(drop);
    }
    appendDict(d, key);
    return key;
}

bool GinkgoSolver::noteLaggedSolve(const SolverStatsEntry& entry) const
{
    if (lagSetup_ <= 0.0 || !lag_) return false;
    const bool reduced = entry.numIter >= 1 && entry.initResNorm > entry.finalResNorm;
    const scalar rate = !reduced                 ? 0.0
                      : entry.finalResNorm > 0.0 ? std::log(entry.initResNorm / entry.finalResNorm)
                                                       / static_cast<scalar>(entry.numIter)
                                                 : std::numeric_limits<scalar>::max();
    if (lagGeneration_ != lag_->generation)
    {
        // first solve of this solver with this preconditioner: the reference
        if (reduced)
        {
            lagGeneration_ = lag_->generation;
            lagRefRate_ = rate;
        }
        return false;
    }
    if (entry.numIter == 0) return false;
    if (rate < lagSetup_ * lagRefRate_) lag_->refresh = true;
    return rate < 0.25 * lagRefRate_;
}

std::unique_ptr<gko::LinOp> GinkgoSolver::generateSolver(std::shared_ptr<const gko::LinOp> mtx
) const
{
    // NEON_TIMING: wall clock of the solver and preconditioner setup, per solve
    if (std::getenv("NEON_TIMING") == nullptr) return generateSolverImpl(mtx);
    gkoExec_->synchronize();
    const auto start = std::chrono::steady_clock::now();
    auto solver = generateSolverImpl(mtx);
    gkoExec_->synchronize();
    Logging::info(
        "timing: solver setup {} ms",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
    );
    return solver;
}

std::unique_ptr<gko::LinOp> GinkgoSolver::generateSolverImpl(std::shared_ptr<const gko::LinOp> mtx
) const
{
    if (!reuseSetup_) return factory_->generate(mtx);
    const auto& reusable = precondFactory_ ? precondFactory_ : factory_;
    auto generateReuseOn = [&](std::shared_ptr<const gko::LinOp> m) -> std::unique_ptr<gko::LinOp>
    {
        if (reuseData_)
        {
            try
            {
                return reusable->generate_reuse(m, *reuseData_);
            }
            catch (const gko::DimensionMismatch&)
            {}
            catch (const gko::InvalidStateError&)
            {}
        }
        // first solve, or the matrix does not fit the recorded setup: record a new one
        reuseData_ = reusable->create_empty_reuse_data();
        return reusable->generate_reuse(m, *reuseData_);
    };
    if (!precondFactory_) return generateReuseOn(mtx);
    auto solver = factory_->generate(mtx);
    std::shared_ptr<gko::LinOp> precond;
    // lagSetup: the preconditioner of an earlier solve on the same value buffer
    const void* lagValues = nullptr;
    std::shared_ptr<LagState> lagState;
    if (lagSetup_ > 0.0 && lagActive_)
    {
        lagValues = localValues(mtx.get());
        const auto fits = [&](const std::shared_ptr<LagState>& state) {
            return state && state->precond && state->values == lagValues
                && state->size == mtx->get_size();
        };
        if (lagValues)
        {
            lagState = lag_;
            if (!fits(lagState))
            {
                auto& registry = lagRegistry();
                const auto it = registry.find({lagKey_, lagValues});
                lagState = it != registry.end() ? it->second.lock() : nullptr;
                if (it != registry.end() && !lagState) registry.erase(it);
                if (!fits(lagState)) lagState.reset();
            }
        }
        const bool usable = onAllRanks(mtx.get(), lagValues != nullptr);
        const bool refresh = lagState && lagState->refresh;
        const bool keep = onAllRanks(mtx.get(), lagState && !refresh);
        if (!usable) lagValues = nullptr;
        if (usable && keep)
        {
            lag_ = lagState;
            gko::as<gko::Preconditionable>(solver.get())->set_preconditioner(lag_->precond);
            return solver;
        }
        if (usable && std::getenv("NEON_TIMING") != nullptr)
        {
            Logging::info(
                "timing: lagSetup generates: {}",
                refresh ? "convergence rate" : "no preconditioner kept for this matrix buffer"
            );
        }
    }
    if (!lagValues) lag_.reset();
    if (!precondWrapper_.empty())
    {
        const auto& wrappers = preconditionerWrappers();
        const auto it = wrappers.find(precondWrapper_);
        if (it != wrappers.end())
        {
            precond = it->second(
                mtx,
                [&](std::shared_ptr<const gko::LinOp> m) -> std::shared_ptr<gko::LinOp>
                { return gko::share(generateReuseOn(m)); }
            );
        }
        else if (!wrapperWarned_)
        {
            wrapperWarned_ = true;
            Logging::warn(
                "preconditionerWrapper {} is not registered: the base preconditioner is used",
                precondWrapper_
            );
        }
    }
    if (!precond) precond = gko::share(generateReuseOn(mtx));
    if (lagValues)
    {
        if (!lagState)
        {
            lagState = std::make_shared<LagState>();
            lagRegistry()[{lagKey_, lagValues}] = lagState;
        }
        lagState->precond = precond;
        lagState->values = lagValues;
        lagState->size = mtx->get_size();
        lagState->refresh = false;
        lagState->generation = nextLagGeneration();
        lag_ = lagState;
    }
    gko::as<gko::Preconditionable>(solver.get())->set_preconditioner(precond);
    return solver;
}

SolverStatsEntry GinkgoSolver::withL1Report(
    SolverStatsEntry entry,
    const gko::LinOp* mtx,
    const gko::AbstractMultiVector* b,
    const gko::AbstractMultiVector* x
) const
{
    // The in-config criterion decides convergence but only reports through l1Report_; the
    // generic solve path returns unscaled norms. Its iteration count is kept: another criterion
    // of the config may stop the solve, and the logger counts every iteration.
    if (l1InConfig_ && l1Report_.fired)
    {
        entry.initResNorm = l1Report_.initResNorm;
        // The criterion skips its report between checkFrequency checks and before minIter, so
        // if another criterion stopped the solve there the report predates the last iteration.
        entry.finalResNorm = l1Report_.numIter == entry.numIter
                               ? l1Report_.finalResNorm
                               : scaledL1Residual(mtx, b, x, l1Report_.normFactor);
    }
    return entry;
}

SolverStats GinkgoSolver::solve(
    const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>& sys, Vector<scalar>& x
) const
{
    auto gkoMtx = createGkoMtx(sys.matrix());
    // When the configFile names the L1 criterion it is already built into the solver and
    // governs convergence (l1InConfig_); suppress the post-hoc attach so it is not applied
    // twice. The flag-only case (criterion not in the config) still attaches it here.
    const L1ResidualControl* l1Control =
        (l1Control_ && !l1InConfig_) ? &l1Control_.value() : nullptr;
    const auto b = gkoVecView(gkoExec_, sys.rhs().data(), sys.rhs().size());
    const auto xView = gkoVecView(gkoExec_, x.data(), x.size());
    auto solveOnce = [&]()
    {
        l1Report_.fired = false;
        auto entry = solve_impl(gkoExec_, sys.rhs(), x, gkoMtx, generateSolver(gkoMtx), l1Control);
        return withL1Report(entry, gkoMtx.get(), b.get(), xView.get());
    };
    lagActive_ = true;
    auto entry = solveOnce();
    if (noteLaggedSolve(entry))
    {
        // the kept preconditioner no longer fits: generate and continue from x
        const auto again = solveOnce();
        noteLaggedSolve(again);
        entry.numIter += again.numIter;
        entry.finalResNorm = again.finalResNorm;
        entry.solveTime += again.solveTime;
    }
    lagActive_ = false;
    return {entry};
}

/* @brief create a ginkgo csr matrix by unpacking and copying the Csr<Vec3> input */
template<typename IndexType>
std::shared_ptr<const gko::matrix::Csr<scalar, IndexType>> createGkoMtxImpl(
    std::shared_ptr<const gko::Executor> exec,
    const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, IndexType>>& sys
)
{
    // NOTE we get a const view of the system but need a non const view to vals and indices
    const auto mtx = sys.matrix();
    const auto rowsCopy = unpackRowOffs(mtx.rowOffs());
    const auto colsCopy = unpackColIdx(mtx.colIdxs(), rowsCopy, mtx.rowOffs());
    const auto valuesCopy = unpackMtxValues(mtx.values(), mtx.rowOffs(), rowsCopy);

    auto nrows = static_cast<gko::size_type>(computeNRows(sys));
    return gko::share(gko::matrix::Csr<scalar, IndexType>::create(
        exec,
        gko::dim<2> {nrows, nrows},
        gkoCopyArray(exec, valuesCopy.view()),
        gkoCopyArray(exec, colsCopy.view()),
        gkoCopyArray(exec, rowsCopy.view())
    ));
}

// wrapper to solve a single component of a <vec3> equation
template<unsigned int I>
void solveComponent(
    auto& sys, auto& x, auto& exec, auto& generate, auto& stats, const L1ResidualControl* l1Control
)
{
    auto rhs = getComponent<I>(sys.rhs());
    auto xcopy = getComponent<I>(x);
    auto values = getComponent<I>(sys.matrix().values());
    auto sparsity = sys.matrix().sparsity();
    auto mtx = CSRMatrix<scalar, localIdx> {values, sparsity};
    auto gkoMtx = createGkoMtx(mtx);
    stats.entries.push_back(solve_impl(exec, rhs, xcopy, gkoMtx, generate(gkoMtx), l1Control));
    setComponent<I>(xcopy, x);
}

SolverStats GinkgoSolver::solve(
    const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>& sys, Vector<Vec3>& x
) const
{
    // When the configFile names the L1 criterion it is already built into the solver and
    // governs convergence (l1InConfig_); suppress the post-hoc attach so it is not applied
    // twice. The flag-only case (criterion not in the config) still attaches it here.
    const L1ResidualControl* l1Control =
        (l1Control_ && !l1InConfig_) ? &l1Control_.value() : nullptr;
    if (coupled_)
    {
        const auto gkoMtx = createGkoMtx(sys.matrix());
        auto rhsCopy = unpackVecValues(sys.rhs());
        auto xCopy = unpackVecValues(x);

        auto stats =
            solve_impl(gkoExec_, rhsCopy, xCopy, gkoMtx, generateSolver(gkoMtx), l1Control);

        packVecValues(xCopy, x);
        return {stats};
    }
    else
    {
        auto stats = SolverStats {};
        auto generate = [this](auto mtx) { return generateSolver(mtx); };
        solveComponent<0>(sys, x, gkoExec_, generate, stats, l1Control);
        solveComponent<1>(sys, x, gkoExec_, generate, stats, l1Control);
        solveComponent<2>(sys, x, gkoExec_, generate, stats, l1Control);
        return stats;
    }
}


// Solve one component of a scalar-matrix / Vec3-rhs system under an implicit transform BC
// (slip/symmetry). The component's diagonal correction is temporarily subtracted from the shared
// scalar diagonal (in place, no matrix copy), the column is solved by reusing solve_impl — so the
// l1ScaledResidual criterion is honoured for free — and the diagonal is restored. The loop is over
// cells and each iteration writes its own (distinct) diagonal entry, so plain writes suffice.
// NOTE: the device kernels live in shiftImplicitTransformDiag, which is not templated on
// GenerateType: nvcc forbids an extended __device__ lambda inside a function whose template
// arguments include a function-local type (the `generate` lambda), or `auto` parameters.
template<
    unsigned int I,
    typename ExecType,
    typename ValuesType,
    typename MatAddrType,
    typename DiagType>
void shiftImplicitTransformDiag(
    const ExecType& exec,
    ValuesType values,
    const MatAddrType& ma,
    DiagType diagC,
    localIdx nrows,
    scalar sign
)
{
    parallelFor(
        exec,
        {0, nrows},
        NEON_LAMBDA(const localIdx cell) { values[ma.diagIdx(cell)] += sign * diagC[cell][I]; },
        "shiftImplicitTransformDiag"
    );
}

template<
    unsigned int I,
    typename SystemType,
    typename ExecType,
    typename GenerateType,
    typename ValuesType,
    typename MatAddrType,
    typename DiagType>
void solveImplicitTransformComponent(
    const SystemType& sys,
    Vector<Vec3>& x,
    const ExecType& exec,
    std::shared_ptr<const gko::Executor> gkoExec,
    std::shared_ptr<const gko::LinOp> gkoMtx,
    const GenerateType& generate,
    SolverStats& stats,
    const L1ResidualControl* l1Control,
    ValuesType values,
    const MatAddrType& ma,
    DiagType diagC,
    localIdx nrows
)
{
    shiftImplicitTransformDiag<I>(exec, values, ma, diagC, nrows, -1.0);
    gkoExec->synchronize();

    auto rhs = getComponent<I>(sys.rhs());
    auto xcopy = getComponent<I>(x);
    stats.entries.push_back(solve_impl(gkoExec, rhs, xcopy, gkoMtx, generate(gkoMtx), l1Control));
    setComponent<I>(xcopy, x);

    shiftImplicitTransformDiag<I>(exec, values, ma, diagC, nrows, 1.0);
    gkoExec->synchronize();
}

SolverStats GinkgoSolver::solve(
    const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>& sys,
    Vector<Vec3>& x
) const
{
    auto gkoMtx = createGkoMtx(sys.matrix());

    // When the configFile names the L1 criterion it is already built into the solver and
    // governs convergence (l1InConfig_); suppress the post-hoc attach so it is not applied
    // twice. The flag-only case (criterion not in the config) still attaches it here.
    const L1ResidualControl* l1Control =
        (l1Control_ && !l1InConfig_) ? &l1Control_.value() : nullptr;

    // Implicit transform-BC path (slip/symmetry with "implicit"): the per-component diagonal
    // correction differs per column, so solve the three components segregated, reusing solve_impl
    // (which honours the l1ScaledResidual criterion). Each column's correction is temporarily
    // subtracted from the shared scalar diagonal in place — no matrix copy — and restored after;
    // createGkoMtx only views the matrix, so the edits are seen at generate()/apply() time, and the
    // const_cast is safe because the storage is owned mutably by the caller.
    if (sys.diagCmpt() && sys.diagCmpt()->size() > 0)
    {
        auto values = const_cast<Vector<scalar>&>(sys.matrix().values()).view();
        const auto ma = sys.faceToMatrixAddress()->view(sys.matrix().rowOffs().view());
        auto diagC = sys.diagCmpt()->view();
        const localIdx nrows = sys.rhs().size();
        gkoExec_->synchronize();

        SolverStats stats;
        auto generate = [this](auto mtx) { return generateSolver(mtx); };
        solveImplicitTransformComponent<0>(
            sys, x, exec_, gkoExec_, gkoMtx, generate, stats, l1Control, values, ma, diagC, nrows
        );
        solveImplicitTransformComponent<1>(
            sys, x, exec_, gkoExec_, gkoMtx, generate, stats, l1Control, values, ma, diagC, nrows
        );
        solveImplicitTransformComponent<2>(
            sys, x, exec_, gkoExec_, gkoMtx, generate, stats, l1Control, values, ma, diagC, nrows
        );
        return stats;
    }
    if (l1Control)
    {
        gkoExec_->synchronize();
        auto startEval = std::chrono::steady_clock::now();

        label nrows = sys.rhs().size();
        const auto b = gkoVecView(gkoExec_, sys.rhs().data(), nrows); // [nrows x 3]
        auto xView = gkoVecView(gkoExec_, x.data(), nrows);           // [nrows x 3]
        auto solver = generateSolver(gkoMtx);
        auto l1Res = solveWithL1Stop(gkoExec_, gkoMtx, b, xView, solver.get(), *l1Control);

        gkoExec_->synchronize();
        auto endEval = std::chrono::steady_clock::now();
        auto duration =
            static_cast<scalar>(
                std::chrono::duration_cast<std::chrono::microseconds>(endEval - startEval).count()
            )
            / 1000.0;

        SolverStats stats;
        for (int i = 0; i < 3; ++i)
            stats.entries.push_back(
                {static_cast<sizeType>(l1Res.numIter),
                 l1Res.perColInitNorms[i],
                 l1Res.perColFinalNorms[i],
                 duration}
            );
        return stats;
    }
    using vec = gko::matrix::MultiVector<scalar>;
    label nrows = sys.rhs().size();
    // Mutable [nrows x 3] view of x — write-through to x.data()
    auto xDense = gkoVecView(gkoExec_, x.data(), nrows);
    const scalar* rhsScalar = reinterpret_cast<const scalar*>(sys.rhs().data());

    gkoExec_->synchronize();
    SolverStats stats;
    for (gko::size_type col = 0; col < 3; ++col)
    {
        auto t0 = std::chrono::steady_clock::now();
        gko::span spanAll {gko::size_type {0}, static_cast<gko::size_type>(nrows)};
        gko::span spanC {col, col + 1};

        // [nrows x 1] const strided view of rhs column col (no copy)
        // Data at rhsScalar+col, stride 3; array size = 3*nrows-col covers all nrows elements
        auto b_col = gko::share(vec::create_const(
            gkoExec_,
            gko::dim<2> {static_cast<gko::size_type>(nrows), 1},
            gko::array<scalar>::const_view(
                gkoExec_, static_cast<gko::size_type>(3 * nrows - col), rhsScalar + col
            ),
            3
        ));

        // [nrows x 1] mutable strided view of x column col — write-through to x.data()
        auto x_col = xDense->create_subview(spanAll, spanC);

        auto initNorm_v = vec::create(gkoExec_, gko::dim<2> {1, 1});
        b_col->compute_norm2(initNorm_v); // initResNorm = ||b_col||₂  (x starts at 0)
        scalar initResNorm = retrieve(initNorm_v);

        auto solver = generateSolver(gkoMtx);
        std::shared_ptr<const gko::log::Convergence<scalar>> logger =
            gko::log::Convergence<scalar>::create();
        solver->add_logger(logger);
        solver->apply(b_col, x_col);

        scalar finalResNorm = retrieve(gko::as<vec>(logger->get_residual_norm()));
        gko::size_type numIter = logger->get_num_iterations();
        gkoExec_->synchronize();
        auto duration = static_cast<scalar>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                std::chrono::steady_clock::now() - t0
                        )
                                                .count())
                      / 1000.0;
        stats.entries.push_back(
            {static_cast<sizeType>(numIter), initResNorm, finalResNorm, duration}
        );
    }
    return stats;
}

template std::shared_ptr<const gko::LinOp>
createGkoMtx<CSRMatrix<scalar, localIdx>>(const CSRMatrix<scalar, localIdx>&);

template std::shared_ptr<const gko::LinOp>
createGkoMtx<COOMatrix<scalar, localIdx>>(const COOMatrix<scalar, localIdx>&);

}

#endif
