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

LoopStrategy loopStrategyFromString(const std::string& keyword)
{
    if (keyword != "faceBased" && keyword != "cellBased")
    {
        NF_THROW("unknown loop strategy '" + keyword + "', valid are faceBased and cellBased");
    }
    return keyword == "faceBased" ? LoopStrategy::faceBased : LoopStrategy::cellBased;
}

LoopStrategy readLoopStrategy(const Dictionary& fvSchemes, const std::string& subDict)
{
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

LoopStrategy readFusedLoopStrategy(const Dictionary& fvSchemes)
{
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
