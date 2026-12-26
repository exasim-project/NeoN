// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/linearAlgebra/ginkgo/mergedPgm.hpp"

// Guarded like the header: this file is compiled in every configuration.
#if NF_WITH_GINKGO

#include "NeoN/core/parallelAlgorithms.hpp"

// Kernels of MergedPgm. They live in a source file rather than the header because NEON_LAMBDA
// must not be used in headers, see the note at its definition in parallelAlgorithms.hpp.

namespace NeoN::la::ginkgo::detail
{

template<typename ValueType>
void rayleighScale(
    const gko::matrix::MultiVector<ValueType>* num,
    const gko::matrix::MultiVector<ValueType>* den,
    gko::matrix::MultiVector<ValueType>* sf
)
{
    const auto* n = num->get_const_values();
    const auto* d = den->get_const_values();
    auto* s = sf->get_values();
    forEachOn(
        *sf->get_executor(),
        sf->get_size()[1],
        NEON_LAMBDA(const localIdx c) { s[c] = d[c] != ValueType {} ? n[c] / d[c] : ValueType {1}; }
    );
}

template<typename ValueType>
void fusedScaledUpdate(
    const gko::Executor& exec,
    localIdx rows,
    localIdx nc,
    ValueType* xv,
    localIdx xs,
    const ValueType* dv,
    localIdx ds,
    const ValueType* av,
    localIdx ads,
    const ValueType* rv,
    localIdx rs,
    const ValueType* sv,
    const ValueType* di,
    const ValueType* al,
    bool alphaPerCol,
    const ValueType* be,
    bool betaPerCol
)
{
    forEachOn(
        exec,
        static_cast<gko::size_type>(rows * nc),
        NEON_LAMBDA(const localIdx k) {
            const localIdx i = k / nc;
            const localIdx c = k % nc;
            const ValueType s = sv[c];
            const ValueType upd =
                s * dv[i * ds + c] + di[i] * (rv[i * rs + c] - s * av[i * ads + c]);
            const ValueType b = be[betaPerCol ? c : 0];
            const ValueType xo = b == ValueType {} ? ValueType {} : b * xv[i * xs + c];
            xv[i * xs + c] = xo + al[alphaPerCol ? c : 0] * upd;
        }
    );
}

template<typename ValueType>
void setIdentity(gko::matrix::MultiVector<ValueType>* m)
{
    m->fill(ValueType {});
    auto* v = m->get_values();
    const localIdx stride = static_cast<localIdx>(m->get_stride());
    forEachOn(
        *m->get_executor(),
        m->get_size()[0],
        NEON_LAMBDA(const localIdx i) { v[i * stride + i] = ValueType {1}; }
    );
}

template<typename ValueType, typename IndexType>
std::shared_ptr<const gko::matrix::Diagonal<ValueType>>
invertedDiagonal(const gko::matrix::Csr<ValueType, IndexType>* mtx)
{
    // invert in place on mtx's executor (no copy of the diagonal to the host and back)
    auto diag = gko::share(mtx->extract_diagonal());
    auto* v = diag->get_values();
    forEachOn(
        *diag->get_executor(),
        diag->get_size()[0],
        NEON_LAMBDA(const localIdx i) {
            v[i] = v[i] != ValueType {} ? ValueType {1} / v[i] : ValueType {};
        }
    );
    return diag;
}

template void rayleighScale<
    float>(const gko::matrix::MultiVector<float>*, const gko::matrix::MultiVector<float>*, gko::matrix::MultiVector<float>*);
template void fusedScaledUpdate<float>(
    const gko::Executor&,
    localIdx,
    localIdx,
    float*,
    localIdx,
    const float*,
    localIdx,
    const float*,
    localIdx,
    const float*,
    localIdx,
    const float*,
    const float*,
    const float*,
    bool,
    const float*,
    bool
);
template void setIdentity<float>(gko::matrix::MultiVector<float>*);
template std::shared_ptr<const gko::matrix::Diagonal<float>>
invertedDiagonal<float, gko::int32>(const gko::matrix::Csr<float, gko::int32>*);
template std::shared_ptr<const gko::matrix::Diagonal<float>>
invertedDiagonal<float, gko::int64>(const gko::matrix::Csr<float, gko::int64>*);
template void rayleighScale<
    double>(const gko::matrix::MultiVector<double>*, const gko::matrix::MultiVector<double>*, gko::matrix::MultiVector<double>*);
template void fusedScaledUpdate<double>(
    const gko::Executor&,
    localIdx,
    localIdx,
    double*,
    localIdx,
    const double*,
    localIdx,
    const double*,
    localIdx,
    const double*,
    localIdx,
    const double*,
    const double*,
    const double*,
    bool,
    const double*,
    bool
);
template void setIdentity<double>(gko::matrix::MultiVector<double>*);
template std::shared_ptr<const gko::matrix::Diagonal<double>>
invertedDiagonal<double, gko::int32>(const gko::matrix::Csr<double, gko::int32>*);
template std::shared_ptr<const gko::matrix::Diagonal<double>>
invertedDiagonal<double, gko::int64>(const gko::matrix::Csr<double, gko::int64>*);

} // namespace NeoN::la::ginkgo::detail

#endif
