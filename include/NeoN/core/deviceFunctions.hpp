// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

// Functions and types callable inside kernels. Use these instead of the Kokkos:: names, so that
// NeoN code does not depend on the backend directly. For now they are aliases of the Kokkos
// versions; a NeoN implementation can replace an alias without touching the call sites.
namespace NeoN
{

// math
using Kokkos::abs;
using Kokkos::fabs;
using Kokkos::fmin;
using Kokkos::max;
using Kokkos::min;
using Kokkos::pow;
using Kokkos::sqrt;
using Kokkos::tanh;

// atomics
using Kokkos::atomic_add;
using Kokkos::atomic_fetch_add;
using Kokkos::atomic_fetch_inc;
using Kokkos::atomic_inc;
using Kokkos::atomic_max;
using Kokkos::atomic_min;
using Kokkos::atomic_store;
using Kokkos::atomic_sub;

// reducers for parallelReduce
using Kokkos::Max;
using Kokkos::Min;
using Kokkos::Sum;

using Kokkos::abort;
using Kokkos::pair;

}
