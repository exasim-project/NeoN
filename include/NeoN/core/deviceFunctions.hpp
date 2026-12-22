// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

// Do not use NEON_LAMBDA or KOKKOS_LAMBDA in headers. Define the kernel in a source file, where a
// lambda is safe, or, for a template that must stay in a header because it takes arbitrary types,
// use a named functor (see detail::ContainerAssignKernel). Under nvcc the host-side call slots of
// an extended lambda are TU-local (anonymous namespace), while the surrounding template code is
// weak and merged once per DSO; if the copy that builds the lambda and the copy that calls it come
// from different TUs, the call goes through an unset slot to 0x0.
// The pre-commit hook no-lambda-kernels-in-headers enforces this rule (for KOKKOS_LAMBDA too).
#ifdef NN_WITH_KOKKOS
#define NEON_LAMBDA KOKKOS_LAMBDA
#define NEON_INLINE_FUNCTION KOKKOS_INLINE_FUNCTION
// NEON_IF_ON_DEVICE((code)) compiles code only into device (GPU) functions.
#define NEON_IF_ON_DEVICE(CODE) KOKKOS_IF_ON_DEVICE(CODE)
#else
#define NEON_LAMBDA [&]
#define NEON_INLINE_FUNCTION inline
#define NEON_IF_ON_DEVICE(CODE)
#endif

// Functions and types callable inside kernels. Use these instead of the Kokkos:: names, so that
// NeoN code does not depend on the backend directly. For now they are aliases of, or thin
// forwarders to, the Kokkos versions; a NeoN implementation can replace one without touching the
// call sites.
namespace NeoN
{

// math
// Kokkos declares these as non-template overloads (sqrt(double), ...). Pulled in with a using
// declaration, they would collide with ::sqrt(double) etc. in any code that writes
// `using namespace NeoN;` at global scope, including the host stub nvcc generates for such a
// file. Forwarding templates lose overload resolution against those non-templates instead.
template<typename T>
NEON_INLINE_FUNCTION auto abs(T x) -> decltype(Kokkos::abs(x))
{
    return Kokkos::abs(x);
}

template<typename T>
NEON_INLINE_FUNCTION auto fabs(T x) -> decltype(Kokkos::fabs(x))
{
    return Kokkos::fabs(x);
}

template<typename T, typename U>
NEON_INLINE_FUNCTION auto fmin(T x, U y) -> decltype(Kokkos::fmin(x, y))
{
    return Kokkos::fmin(x, y);
}

template<typename T, typename U>
NEON_INLINE_FUNCTION auto pow(T x, U y) -> decltype(Kokkos::pow(x, y))
{
    return Kokkos::pow(x, y);
}

template<typename T>
NEON_INLINE_FUNCTION auto sqrt(T x) -> decltype(Kokkos::sqrt(x))
{
    return Kokkos::sqrt(x);
}

template<typename T>
NEON_INLINE_FUNCTION auto tanh(T x) -> decltype(Kokkos::tanh(x))
{
    return Kokkos::tanh(x);
}

// Kokkos::min and Kokkos::max are templates already
using Kokkos::max;
using Kokkos::min;

// atomics
using Kokkos::atomic_add;
using Kokkos::atomic_max;
using Kokkos::atomic_min;
using Kokkos::atomic_sub;

// reducers for parallelReduce
using Kokkos::Max;
using Kokkos::Min;
using Kokkos::Sum;

using Kokkos::abort;
using Kokkos::pair;

}
