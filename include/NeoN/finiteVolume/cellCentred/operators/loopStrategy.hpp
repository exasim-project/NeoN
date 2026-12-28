// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "NeoN/core/input.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief how an operator accumulates the contributions of the internal faces into the cells
 *
 * faceBased: one thread per face adds to the owner and the neighbour cell, with atomic updates.
 * cellBased: one thread per cell sums the faces of the cell, without atomics.
 * Both give the same result up to round-off.
 */
enum class LoopStrategy
{
    faceBased,
    cellBased
};

/* @brief the strategy used when fvSchemes selects none */
inline constexpr LoopStrategy DEFAULT_LOOP_STRATEGY = LoopStrategy::cellBased;

/* @brief the keyword of a strategy: "faceBased" or "cellBased" */
std::string toString(LoopStrategy strategy);

/* @brief the strategy named by a keyword, throws for an unknown keyword */
LoopStrategy loopStrategyFromString(const std::string& keyword);

/* @brief the strategy of the operators of one schemes subdictionary of fvSchemes
 *
 * Looks up the entry `strategy faceBased;` or `strategy cellBased;` in the subdictionary
 * fvSchemes.subDict (e.g. "divSchemes"), then at the top level of fvSchemes, and returns
 * DEFAULT_LOOP_STRATEGY if neither has one. An empty subDict looks only at the top level.
 */
LoopStrategy readLoopStrategy(const Dictionary& fvSchemes, const std::string& subDict = "");

/* @brief the strategy of the fused div+Laplacian operators: divSchemes.strategy, else
 * laplacianSchemes.strategy, else the top-level strategy, else DEFAULT_LOOP_STRATEGY
 */
LoopStrategy readFusedLoopStrategy(const Dictionary& fvSchemes);

/* @brief the strategy of the Dictionary input of an operator factory: its key `strategy`, else
 * fallback; for a TokenList input always fallback
 */
LoopStrategy readFactoryLoopStrategy(const Input& input, LoopStrategy fallback);

} // namespace NeoN::finiteVolume::cellCentred
