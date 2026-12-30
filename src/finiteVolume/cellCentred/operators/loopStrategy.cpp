// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/operators/loopStrategy.hpp"

#include "NeoN/core/error.hpp"

#include <optional>

namespace NeoN::finiteVolume::cellCentred
{

std::string toString(LoopStrategy strategy)
{
    return strategy == LoopStrategy::faceBased ? "faceBased" : "cellBased";
}

LoopStrategy loopStrategyFromString(const std::string& keyword)
{
    if (keyword != "faceBased" && keyword != "cellBased")
    {
        NF_THROW("unknown loop strategy '" + keyword + "', valid are faceBased and cellBased");
    }
    return keyword == "faceBased" ? LoopStrategy::faceBased : LoopStrategy::cellBased;
}

namespace
{

/* @brief the per-entry override `strategy(<entry>)` in fvSchemes.subDict, if present */
std::optional<LoopStrategy> readEntryLoopStrategy(
    const Dictionary& fvSchemes, const std::string& subDict, const std::string& entry
)
{
    if (subDict.empty() || entry.empty() || !fvSchemes.isDict(subDict))
    {
        return std::nullopt;
    }
    const auto& dict = fvSchemes.subDict(subDict);
    const std::string key = "strategy(" + entry + ")";
    if (!dict.contains(key))
    {
        return std::nullopt;
    }
    return loopStrategyFromString(dict.get<std::string>(key));
}

}

LoopStrategy
readLoopStrategy(const Dictionary& fvSchemes, const std::string& subDict, const std::string& entry)
{
    if (auto strategy = readEntryLoopStrategy(fvSchemes, subDict, entry))
    {
        return *strategy;
    }
    if (!subDict.empty() && fvSchemes.isDict(subDict)
        && fvSchemes.subDict(subDict).contains("strategy"))
    {
        return loopStrategyFromString(fvSchemes.subDict(subDict).get<std::string>("strategy"));
    }
    if (fvSchemes.contains("strategy"))
    {
        return loopStrategyFromString(fvSchemes.get<std::string>("strategy"));
    }
    return DEFAULT_LOOP_STRATEGY;
}

LoopStrategy readFusedLoopStrategy(
    const Dictionary& fvSchemes, const std::string& divEntry, const std::string& laplacianEntry
)
{
    if (auto strategy = readEntryLoopStrategy(fvSchemes, "divSchemes", divEntry))
    {
        return *strategy;
    }
    if (auto strategy = readEntryLoopStrategy(fvSchemes, "laplacianSchemes", laplacianEntry))
    {
        return *strategy;
    }
    if (fvSchemes.isDict("divSchemes") && fvSchemes.subDict("divSchemes").contains("strategy"))
    {
        return readLoopStrategy(fvSchemes, "divSchemes");
    }
    return readLoopStrategy(fvSchemes, "laplacianSchemes");
}

LoopStrategy readFactoryLoopStrategy(const Input& input, LoopStrategy fallback)
{
    if (std::holds_alternative<Dictionary>(input))
    {
        const auto& dict = std::get<Dictionary>(input);
        if (dict.contains("strategy"))
        {
            return loopStrategyFromString(dict.get<std::string>("strategy"));
        }
    }
    return fallback;
}

} // namespace NeoN::finiteVolume::cellCentred
