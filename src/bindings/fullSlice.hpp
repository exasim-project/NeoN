// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>

namespace NeoN::bindings
{

// Only `x[:] = value` is supported. In a field a partial slice would leave the boundary values
// undefined relative to the internal ones; in a vector it would be a device copy per call.
inline void requireFullSlice(nanobind::handle key)
{
    if (!nanobind::isinstance<nanobind::slice>(key) || !key.attr("start").is_none()
        || !key.attr("stop").is_none() || !key.attr("step").is_none())
    {
        throw nanobind::index_error(
            "fields and vectors only support full-slice assignment: x[:] = value"
        );
    }
}

} // namespace NeoN::bindings
