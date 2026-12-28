// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/operators/loopStrategy.hpp"

#include "NeoN/core/error.hpp"

namespace NeoN::finiteVolume::cellCentred
{

std::string toString(LoopStrategy strategy)
{
    return strategy == LoopStrategy::faceBased ? "faceBased" : "cellBased";
}

bool isLoopStrategy(const std::string& keyword)
{
    return keyword == "faceBased" || keyword == "cellBased";
}

LoopStrategy loopStrategyFromString(const std::string& keyword)
{
    if (!isLoopStrategy(keyword))
    {
        NF_THROW("unknown loop strategy '" + keyword + "', valid are faceBased and cellBased");
    }
    return keyword == "faceBased" ? LoopStrategy::faceBased : LoopStrategy::cellBased;
}

LoopStrategy readLoopStrategy(const Dictionary& schemes)
{
    if (!schemes.contains("loopStrategy"))
    {
        return defaultLoopStrategy;
    }
    return loopStrategyFromString(schemes.get<std::string>("loopStrategy"));
}

LoopStrategy extractLoopStrategy(TokenList& tokens, LoopStrategy fallback)
{
    if (tokens.empty())
    {
        return fallback;
    }
    const auto last = tokens.size() - 1;
    if (!tokens.isType<std::string>(last) || !isLoopStrategy(tokens.get<std::string>(last)))
    {
        return fallback;
    }
    const auto strategy = loopStrategyFromString(tokens.get<std::string>(last));
    tokens.remove(last);
    return strategy;
}

std::pair<Input, LoopStrategy> splitLoopStrategy(const Input& input, LoopStrategy fallback)
{
    if (std::holds_alternative<Dictionary>(input))
    {
        const auto& dict = std::get<Dictionary>(input);
        return {input, dict.contains("loopStrategy") ? readLoopStrategy(dict) : fallback};
    }
    TokenList tokens = std::get<TokenList>(input);
    const auto strategy = extractLoopStrategy(tokens, fallback);
    return {tokens, strategy};
}

} // namespace NeoN::finiteVolume::cellCentred
