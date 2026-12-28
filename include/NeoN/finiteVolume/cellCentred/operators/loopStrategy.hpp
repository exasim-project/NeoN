// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <utility>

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
inline constexpr LoopStrategy defaultLoopStrategy = LoopStrategy::cellBased;

/* @brief the keyword of a strategy: "faceBased" or "cellBased" */
std::string toString(LoopStrategy strategy);

/* @brief the strategy named by a keyword, throws for an unknown keyword */
LoopStrategy loopStrategyFromString(const std::string& keyword);

/* @brief whether the keyword names a strategy */
bool isLoopStrategy(const std::string& keyword);

/* @brief the global strategy of an fvSchemes dictionary: the top-level entry
 * `loopStrategy faceBased;` or `loopStrategy cellBased;`, defaultLoopStrategy if absent
 */
LoopStrategy readLoopStrategy(const Dictionary& schemes);

/* @brief removes a trailing strategy keyword from a scheme entry, e.g. the `cellBased` of
 * `Gauss linear corrected cellBased`, and returns it; returns fallback if there is none
 */
LoopStrategy extractLoopStrategy(TokenList& tokens, LoopStrategy fallback);

/* @brief splits the strategy off the input of an operator factory
 *
 * A TokenList loses its trailing strategy keyword, a Dictionary is searched for the key
 * `loopStrategy`. Returns the input without the keyword and the strategy, fallback if none.
 */
std::pair<Input, LoopStrategy> splitLoopStrategy(const Input& input, LoopStrategy fallback);

} // namespace NeoN::finiteVolume::cellCentred
