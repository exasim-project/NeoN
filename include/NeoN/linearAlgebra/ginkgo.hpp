// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#if NF_WITH_GINKGO

#include <chrono>
#include <functional>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include <ginkgo/ginkgo.hpp>
#include <ginkgo/extensions/kokkos.hpp>
#include <ginkgo/extensions/config/json_config.hpp>

#include "NeoN/fields/field.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/utilities.hpp"
#include "NeoN/linearAlgebra/ginkgo/mergedPgm.hpp" // MergedPgm mergeLevels-style coarsening


namespace NeoN::la::ginkgo
{

std::shared_ptr<gko::Executor> getGkoExecutor(Executor exec);

gko::config::pnode parse(const Dictionary& dict);

/** @brief A user-supplied wrapper around the preconditioner of a GinkgoSolver.
 *
 * Called at every solver generation with the system matrix and a generator of the configured
 * (base) preconditioner, which may be applied to another matrix of the same layout (e.g. a
 * modified copy). Returns the preconditioner to use. Lets an application add knowledge about
 * the matrix that the generic preconditioners lack (e.g. strongly coupled cell groups spanning
 * ranks). Selected by the solver entry `preconditionerWrapper <name>`; needs reuseSetup and a
 * preconditioner given as a dictionary.
 */
using PreconditionerGenerator =
    std::function<std::shared_ptr<gko::LinOp>(std::shared_ptr<const gko::LinOp>)>;
using PreconditionerWrapper = std::function<
    std::shared_ptr<gko::LinOp>(std::shared_ptr<const gko::LinOp>, const PreconditionerGenerator&)>;

/** @brief Registry of the preconditioner wrappers by name (process-wide). */
std::map<std::string, PreconditionerWrapper>& preconditionerWrappers();

/** @brief create a ginkgo matrix by creating views */
template<typename NeoNMatrixType>
std::shared_ptr<const gko::LinOp> createGkoMtx(const NeoNMatrixType& mtx);

#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/distributed/communicationPattern.hpp"

template<typename IndexType>
std::shared_ptr<const gko::LinOp> createGkoMtxDist(
    std::shared_ptr<const gko::Executor> exec,
    const gko::mpi::communicator& comm,
    const CSRMatrix<scalar, IndexType>& mtx,
    const COOMatrix<scalar, IndexType>& bmtx,
    const CommunicationPattern& commPattern,
    std::shared_ptr<gko::distributed::index_map<label, gko::int64>>& imapCache,
    std::shared_ptr<gko::matrix::Coo<scalar, IndexType>>& nonLocalMtxCache,
    std::shared_ptr<const gko::LinOp>& distMtxCache,
    const scalar*& localValPtrCache
);
#endif // NF_WITH_MPI_SUPPORT

template<typename T>
gko::array<T> gkoArrayView(std::shared_ptr<const gko::Executor> exec, std::span<T> values)
{
    return gko::make_array_view(exec, values.size(), values.data());
}

/** @brief Non-owning mutable MultiVector view; 1 column for scalar*, 3 columns for Vec3* */
template<typename T>
std::shared_ptr<gko::matrix::MultiVector<scalar>>
gkoVecView(std::shared_ptr<const gko::Executor> exec, T* ptr, localIdx s)
{
    constexpr sizeType cols = std::is_same_v<T, Vec3> ? 3 : 1;
    auto size = static_cast<sizeType>(s);
    return gko::share(gko::matrix::MultiVector<scalar>::create(
        exec,
        gko::dim<2> {size, cols},
        gkoArrayView<scalar>(exec, std::span<scalar> {reinterpret_cast<scalar*>(ptr), cols * size}),
        cols
    ));
}

/** @brief Non-owning const MultiVector view; 1 column for scalar*, 3 columns for Vec3* */
template<typename T>
std::shared_ptr<const gko::matrix::MultiVector<scalar>>
gkoVecView(std::shared_ptr<const gko::Executor> exec, const T* ptr, localIdx s)
{
    constexpr sizeType cols = std::is_same_v<T, Vec3> ? 3 : 1;
    auto size = static_cast<sizeType>(s);
    return gko::share(gko::matrix::MultiVector<scalar>::create_const(
        exec,
        gko::dim<2> {size, cols},
        gko::array<scalar>::const_view(exec, cols * size, reinterpret_cast<const scalar*>(ptr)),
        cols
    ));
}

/** @brief retrieve a scalar value from a ginkgo multi-vector on any executor */
template<typename InType>
scalar retrieve(const InType& in)
{
    using vec = gko::matrix::MultiVector<scalar>;
    auto host = vec::create(in->get_executor()->get_host(), gko::dim<2> {1});
    host->copy_from(in);
    return host->at(0);
}

/** @brief Control parameters for the L1-scaled residual stopping criterion.
 *
 * An absolute tolerance and a relative tolerance (relative to the initial residual) on
 * the L1-scaled residual, plus iteration bounds.
 */
struct L1ResidualControl
{
    scalar tolerance;        //!< absolute tolerance on the scaled L1 residual
    scalar relTol;           //!< relative tolerance (vs. initial residual); 0 disables
    gko::size_type maxIter;  //!< maximum iteration count
    gko::size_type minIter;  //!< minimum iteration count before tolerances are tested
    localIdx checkFrequency; //!< evaluate the (expensive) true residual every N iterations; <=1 =
                             //!< every iteration
};

/** @brief Result of a solve governed by the L1-scaled residual stopping criterion.
 *
 * Doubles as the report sink for the config-registered criterion (see
 * makeL1CriterionFactory): @c fired tells the solve path whether the criterion actually ran
 * (and therefore whether initResNorm/finalResNorm/numIter hold scaled L1 values).
 */
struct L1ResidualResult
{
    gko::size_type numIter = 0; //!< iterations performed
    scalar initResNorm = 0.0;   //!< combined scaled L1 initial residual (sum of columns)
    scalar finalResNorm = 0.0;  //!< combined scaled L1 final residual (sum of columns)
    scalar normFactor = 0.0;    //!< combined L1 norm factor, set on the first check (config path)
    bool fired = false;         //!< set by the criterion on its first check (config path)
    // Per-column scaled residuals; populated only for multi-RHS (Vec3) solves (size == ncols).
    std::vector<scalar> perColInitNorms;
    std::vector<scalar> perColFinalNorms;
};

/** @brief Registry key under which the L1-scaled residual criterion is stored so a Ginkgo
 * configFile can reference it by name in its "criteria" array, e.g.
 *   "criteria": [ {"type": "Iteration", "max_iters": 150}, "neon::l1ScaledResidual" ]
 * The "neon::" prefix avoids clashing with Ginkgo's own config type names.
 */
inline constexpr const char* l1CriterionKey = "neon::l1ScaledResidual";

/** @brief Build the L1-scaled residual criterion as a Ginkgo CriterionFactory for storage in
 * a gko::config::registry, so it can be named from a configFile (@see l1CriterionKey).
 *
 * The matrix / RHS are taken from the CriterionArgs at solve time, so they need not be known
 * here. When @p report is non-null the criterion writes the scaled initial/final residual and
 * iteration count there. Defined in ginkgoL1Stop.cpp.
 */
std::shared_ptr<gko::stop::CriterionFactory> makeL1CriterionFactory(
    std::shared_ptr<const gko::Executor> exec,
    const L1ResidualControl& control,
    L1ResidualResult* report
);

/** @brief The L1-scaled residual sum|b - A x| / @p normFactor of the current @p x.
 *
 * @p b and @p x are both Dense or both distributed Vectors (globally reduced). Lets the solve
 * path refresh the final residual when the criterion's report predates the last iteration.
 * Defined in ginkgoL1Stop.cpp.
 */
scalar scaledL1Residual(
    const gko::LinOp* mtx,
    const gko::AbstractMultiVector* b,
    const gko::AbstractMultiVector* x,
    scalar normFactor
);

/** @brief Solve @p solver with an L1-scaled residual stopping criterion attached.
 *
 * Attaches a criterion that stops on the L1-scaled residual sum|b - A x| / normFactor
 * and returns the scaled initial/final residual and iteration count. @p x is updated in
 * place. Defined in ginkgoL1StopSerial.cpp (serial / rank-local).
 */
L1ResidualResult solveWithL1Stop(
    std::shared_ptr<const gko::Executor> exec,
    std::shared_ptr<const gko::LinOp> mtx,
    std::shared_ptr<const gko::matrix::MultiVector<scalar>> b,
    std::shared_ptr<gko::matrix::MultiVector<scalar>> x,
    gko::LinOp* solver,
    const L1ResidualControl& control
);

#ifdef NF_WITH_MPI_SUPPORT
/** @brief Distributed counterpart of solveWithL1Stop.
 *
 * Same L1-scaled residual stopping criterion, but over distributed vectors so the
 * norm factor and residual norms are reduced globally across ranks. Shares the
 * implementation with the serial overload (see ginkgoL1Stop.cpp).
 */
L1ResidualResult solveWithL1StopDist(
    std::shared_ptr<const gko::Executor> exec,
    std::shared_ptr<const gko::LinOp> mtx,
    std::shared_ptr<const gko::distributed::Vector<scalar>> b,
    std::shared_ptr<gko::distributed::Vector<scalar>> x,
    gko::LinOp* solver,
    const L1ResidualControl& control
);
#endif

/** @brief Read the boolean flag @p key of @p cfg, or @p fallback if it is absent.
 *
 * A boolean read from a dictionary file is stored as a word/string, not a bool, so the flag is
 * accepted as a bool, an int, or a truthy word/string ("true"/"yes"/"on"/"1").
 */
inline bool readFlag(const Dictionary& cfg, const std::string& key, bool fallback)
{
    if (!cfg.contains(key)) return fallback;
    if (cfg.isType<bool>(key)) return cfg.get<bool>(key);
    if (cfg.isType<int>(key)) return cfg.get<int>(key) != 0;
    if (cfg.isType<std::string>(key))
    {
        const std::string v = cfg.get<std::string>(key);
        return v == "true" || v == "yes" || v == "on" || v == "1";
    }
    return false;
}

/** @brief Read 'lagSetup': the fraction of the convergence rate of a freshly generated
 * preconditioner below which a kept one is generated again; 0 or absent: generated every solve.
 */
inline scalar readLagSetup(const Dictionary& cfg)
{
    const std::string key = "lagSetup";
    if (!cfg.contains(key)) return 0.0;
    if (cfg.isType<int>(key)) return scalar(cfg.get<int>(key));
    if (cfg.isType<label>(key)) return scalar(cfg.get<label>(key));
    if (cfg.isType<scalar>(key)) return cfg.get<scalar>(key);
    return readFlag(cfg, key, false) ? 0.7 : 0.0;
}

/** @brief A preconditioner kept across solves (lagSetup), shared by the solvers with the same
 * preconditioner configuration on the same matrix value buffer (e.g. p and pFinal).
 */
struct LagState
{
    std::shared_ptr<gko::LinOp> precond;
    const void* values = nullptr; //!< value buffer of the (local) matrix it was generated on
    gko::dim<2> size {};
    bool refresh = false;         //!< generate at the next solve
    std::uint64_t generation = 0; //!< changes with every generate
};

/** @brief Read the L1-scaled residual stopping controls from a solver configuration.
 *
 * Returns std::nullopt unless the solver dictionary opts in via "l1ScaledResidual".
 * The flag is accepted as a bool, an int, or a truthy word/string ("true"/"yes"/"on"/"1")
 * so it works both programmatically and when read from a dictionary file (where a
 * boolean token arrives as a word). Tolerances and the iteration cap are read from the
 * "criteria" sub-dict (absolute_residual_norm / initial_residual_norm / iteration).
 */
inline std::optional<L1ResidualControl> readL1ResidualControl(const Dictionary& cfg)
{
    if (!readFlag(cfg, "l1ScaledResidual", false))
    {
        return std::nullopt;
    }

    L1ResidualControl control {0.0, 0.0, 1000, 0, 1};

    // criteria entries may be stored as int, label or scalar depending on source
    auto readScalar = [](const Dictionary& d, const std::string& key, scalar fallback)
    {
        if (!d.contains(key)) return fallback;
        if (d.isType<int>(key)) return scalar(d.get<int>(key));
        if (d.isType<label>(key)) return scalar(d.get<label>(key));
        return d.get<scalar>(key);
    };
    auto readInt = [](const Dictionary& d, const std::string& key, localIdx fallback)
    {
        if (!d.contains(key)) return fallback;
        if (d.isType<int>(key)) return localIdx(d.get<int>(key));
        if (d.isType<scalar>(key)) return localIdx(d.get<scalar>(key));
        return d.get<localIdx>(key);
    };

    // OpenFOAM-style top-level keys (the configFile solver path keeps them: there is no
    // mapped "criteria" subdict there). Read first so they seed the control...
    control.tolerance = readScalar(cfg, "tolerance", control.tolerance);
    control.relTol = readScalar(cfg, "relTol", control.relTol);
    control.maxIter = readInt(cfg, "maxIter", control.maxIter);

    // ...then let a mapped "criteria" subdict (Ginkgo-style keys) override when present,
    // preserving the existing behaviour for fvSolution-mapped solvers.
    if (cfg.contains("criteria"))
    {
        const Dictionary& criteria = cfg.subDict("criteria");
        control.tolerance = readScalar(criteria, "absolute_residual_norm", control.tolerance);
        control.relTol = readScalar(criteria, "initial_residual_norm", control.relTol);
        control.maxIter = readInt(criteria, "iteration", control.maxIter);
    }
    control.minIter = readInt(cfg, "minIter", control.minIter);
    control.checkFrequency = readInt(cfg, "checkFrequency", control.checkFrequency);

    return control;
}

/** @brief Recursively test whether a Ginkgo config tree references @p name as a (criterion)
 * string anywhere — used to detect a configFile that names the L1 criterion so the solver
 * can rely on the in-config criterion instead of attaching one post-hoc.
 */
inline bool pnodeReferencesString(const gko::config::pnode& node, const std::string& name)
{
    using tag = gko::config::pnode::tag_t;
    switch (node.get_tag())
    {
    case tag::string:
        return node.get_string() == name;
    case tag::array:
        for (const auto& e : node.get_array())
            if (pnodeReferencesString(e, name)) return true;
        return false;
    case tag::map:
        for (const auto& kv : node.get_map())
            if (pnodeReferencesString(kv.second, name)) return true;
        return false;
    default:
        return false;
    }
}

class GinkgoSolver : public SolverFactory::template Register<GinkgoSolver>
{

    using Base = SolverFactory::template Register<GinkgoSolver>;

public:

    GinkgoSolver(Executor exec, const Dictionary& solverConfig)
        : Base(exec), gkoExec_(getGkoExecutor(exec)), coupled_(solverConfig.get("coupled", false)),
          reuseSetup_(readFlag(solverConfig, "reuseSetup", true)),
          lagSetup_(readLagSetup(solverConfig)), l1Control_(readL1ResidualControl(solverConfig)),
          config_(parse(solverConfig))
    {
        if (lagSetup_ > 0.0) lagKey_ = lagKey(solverConfig);
        if (solverConfig.contains("preconditionerWrapper"))
        {
            precondWrapper_ = solverConfig.get<std::string>("preconditionerWrapper");
        }
        // Register NeoN's L1-scaled residual criterion in the Ginkgo config registry so a
        // configFile can name it (l1CriterionKey) in its "criteria" array. Only needed when
        // the L1 stop is requested (l1ScaledResidual); the factory carries the tolerances and
        // a report sink. If the parsed config actually references it, the criterion lives
        // INSIDE the built solver (l1InConfig_) and reports via l1Report_; otherwise the
        // existing post-hoc attach in solve() handles the flag-only case unchanged.
        gko::config::registry reg(mergedPgmConfigMap<scalar>());
        if (l1Control_)
        {
            l1CritFactory_ = makeL1CriterionFactory(gkoExec_, *l1Control_, &l1Report_);
            reg.emplace(std::string(l1CriterionKey), l1CritFactory_);
            l1InConfig_ = pnodeReferencesString(config_, l1CriterionKey);
        }

        // Register NeoN's MergedPgm coarseners (mergeLevels-style: merge k Pgm steps into one level
        // via index-composed prolongations). A configFile's `mg_level` can then name them, e.g.
        // "mg_level": ["neon::pgmMerge2"]. Named-registry pattern, same as the L1 criterion above.
        // For other parameters (e.g. scale_correction) a config names the type itself, e.g.
        // {"type": "neon::MergedPgm", "merge_levels": 2, "scale_correction": true}, which the
        // registry's mergedPgmConfigMap parses.
        // pgmMerge1 = merge_levels 1 = plain Pgm (single coarsening step), but via the SAME
        // MergedPgm code path as 2/3 -- so the reuse (generate_reuse) and distributed branches
        // behave identically across the merge-levels sweep, unlike swapping in native gko
        // multigrid::Pgm.
        reg.emplace("neon::pgmMerge1", makeMergedPgmFactory<scalar>(gkoExec_, 1));
        reg.emplace("neon::pgmMerge2", makeMergedPgmFactory<scalar>(gkoExec_, 2));
        reg.emplace("neon::pgmMerge3", makeMergedPgmFactory<scalar>(gkoExec_, 3));
        reg.emplace("neon::pgmMerge4", makeMergedPgmFactory<scalar>(gkoExec_, 4));

        // With reuseSetup, a preconditioner given as a config map is parsed as a factory of its
        // own and generated through generate_reuse() in generateSolver(), since the Krylov solvers
        // do not forward reuse to their preconditioner. Its type descriptor is the one the solver
        // would pass to it, unless the config sets a value_type, which is then left to Ginkgo.
        const auto td = gko::config::make_type_descriptor<scalar>();
        auto gkoSolverConfig = config_;
        const auto& precondConfig = config_.get("preconditioner");
        if (reuseSetup_ && precondConfig.get_tag() == gko::config::pnode::tag_t::map
            && !config_.get("value_type"))
        {
            precondFactory_ = gko::config::parse(precondConfig, reg, td).on(gkoExec_);
            auto map = config_.get_map();
            map.erase("preconditioner");
            gkoSolverConfig = gko::config::pnode(map);
        }
        factory_ = gko::config::parse(gkoSolverConfig, reg, td).on(gkoExec_);
    }

    static std::string name() { return "Ginkgo"; }

    static std::string doc() { return "TBD"; }

    static std::string schema() { return "none"; }

    virtual SolverStats solve(
        const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>& sys, Vector<scalar>& x
    ) const final;

    virtual SolverStats solve(
        const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>& sys, Vector<Vec3>& x
    ) const final;

    virtual SolverStats solve(
        const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&
            sys,
        Vector<Vec3>& x
    ) const final;

#ifdef NF_WITH_MPI_SUPPORT
    virtual SolverStats solveDist(
        const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>& sys, Vector<scalar>& x
    ) const final;

    virtual SolverStats solveDist(
        const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>& sys, Vector<Vec3>& x
    ) const final;

    virtual SolverStats solveDist(
        const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&
            sys,
        Vector<Vec3>& x
    ) const final;
#endif

    // TODO why use a smart pointer here?
    virtual std::unique_ptr<SolverFactory> clone() const final
    {
        NF_ERROR_EXIT("Not implemented");
        return {};
    }

private:

    /** @brief Generate the solver for @p mtx, reusing the setup of the previous solves.
     *
     * With reuseSetup, the preconditioner (or the solver itself when the config has no separate
     * preconditioner, e.g. a Multigrid solver) goes through generate_reuse() with reuse data kept
     * across solves, so e.g. Pgm/MergedPgm keep their aggregates and only recompute the coarse
     * matrices. Factories without reuse support simply generate. A matrix that does not fit the
     * recorded setup (size, sparsity or distribution changed) starts a new one.
     */
    std::unique_ptr<gko::LinOp> generateSolver(std::shared_ptr<const gko::LinOp> mtx) const;
    std::unique_ptr<gko::LinOp> generateSolverImpl(std::shared_ptr<const gko::LinOp> mtx) const;

    /** @brief Record the outcome of a scalar solve for lagSetup.
     *
     * With lagSetup f > 0 the preconditioner of a scalar solve is kept for the following solves
     * (same value buffer and size) instead of being generated again. It is then the
     * preconditioner of an earlier matrix: the Krylov solver still solves the current system to
     * its tolerance, only the number of iterations can grow. The rate ln(r0 / r) / iterations
     * of every solve is compared with that of the first solve of this solver with the kept
     * preconditioner; below f times that rate the next solve generates again.
     * @return true if the solve converged at less than a quarter of the reference rate: the
     * caller generates again and continues the solve.
     */
    bool noteLaggedSolve(const SolverStatsEntry& entry) const;
    /** The key of the shared LagState: preconditioner, wrapper and lagSetup of the configuration.
     */
    static std::string lagKey(const Dictionary& solverConfig);

    std::shared_ptr<const gko::Executor> gkoExec_;
    bool coupled_;
    // Reuse the preconditioner/multigrid setup across solves (dictionary key reuseSetup).
    bool reuseSetup_;
    // Keep the generated preconditioner across scalar solves (dictionary key lagSetup, see
    // noteLaggedSolve); 0: off.
    scalar lagSetup_ = 0.0;
    std::string lagKey_;             //!< preconditioner configuration, the key of the shared state
    mutable bool lagActive_ = false; //!< set by the scalar solve paths around generateSolver
    mutable std::shared_ptr<LagState> lag_;
    mutable std::uint64_t lagGeneration_ = 0; //!< generation lagRefRate_ belongs to
    mutable scalar lagRefRate_ = -1.0;
    std::optional<L1ResidualControl> l1Control_;
    gko::config::pnode config_;
    std::shared_ptr<const gko::LinOpFactory> factory_;
    // Preconditioner factory split off the config for reuse (null without reuseSetup or when the
    // config has no preconditioner map); generateSolver() attaches what it generates.
    std::shared_ptr<const gko::LinOpFactory> precondFactory_;
    std::string precondWrapper_; //!< name in preconditionerWrappers(), empty: none
    mutable bool wrapperWarned_ = false;
    // Reuse data of precondFactory_, or of factory_ without one; null until the first solve.
    mutable std::unique_ptr<gko::LinOpFactory::ReuseData> reuseData_;
    // L1-scaled residual criterion registered into the config registry (l1Control_ set).
    std::shared_ptr<gko::stop::CriterionFactory> l1CritFactory_;
    // True when config_ names the L1 criterion, so it is built into factory_'s solver and
    // reports through l1Report_ (the in-config path); false keeps the post-hoc attach.
    bool l1InConfig_ = false;
    // Report sink the in-config criterion writes its scaled L1 residual / iters into.
    mutable L1ResidualResult l1Report_;

    /* @brief Replace the solve's unscaled norms with the in-config L1 criterion's scaled ones,
     * if that criterion ran during the solve. @p mtx, @p b and @p x (the solution after the
     * solve) refresh the final residual when the report is stale.
     */
    SolverStatsEntry withL1Report(
        SolverStatsEntry entry,
        const gko::LinOp* mtx,
        const gko::AbstractMultiVector* b,
        const gko::AbstractMultiVector* x
    ) const;
#ifdef NF_WITH_MPI_SUPPORT
    // Both caches are null until the first solve; after that topology is fixed.
    mutable std::shared_ptr<gko::distributed::index_map<label, gko::int64>> cachedImap_;
    mutable std::shared_ptr<gko::matrix::Coo<scalar, localIdx>> cachedNonLocalMtx_;
    // Distributed-matrix wrapper and the local value buffer it views. While the buffer is unchanged
    // (NeoN re-assembles in place), createGkoMtxDist returns the wrapper instead of rebuilding it,
    // which would redo Ginkgo's Csr load-balancing analysis and the row-gatherer setup every solve.
    mutable std::shared_ptr<const gko::LinOp> cachedDistMtx_;
    mutable const scalar* cachedLocalValPtr_ = nullptr;
#endif
};


}

#endif
