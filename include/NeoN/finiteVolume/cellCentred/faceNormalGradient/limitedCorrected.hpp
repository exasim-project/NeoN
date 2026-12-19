// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/tokenList.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/corrected.hpp"

#include <Kokkos_Core.hpp>

#include <string>
#include <variant>


namespace NeoN::finiteVolume::cellCentred
{

/* @brief limiter that bounds the correction relative to the orthogonal part, on magnitudes */
struct LimitedCorrection
{
    scalar limitCoeff = 0.333;

    static std::string name() { return "limited"; }

    static std::string doc()
    {
        return "Limited corrected face normal gradient with bounded non-orthogonality correction";
    }

    static LimitedCorrection read(const Input& inputs)
    {
        if (std::holds_alternative<NeoN::Dictionary>(inputs))
        {
            const auto& dict = std::get<NeoN::Dictionary>(inputs);
            if (dict.contains("limitCoeff"))
            {
                return {dict.get<scalar>("limitCoeff")};
            }
            return {};
        }
        // TokenList: accept either OF form
        //   terse:   "limited" <coeff>
        //   verbose: "limited" "corrected" <coeff>
        // The factory has already consumed "limited"; consume an optional
        // "corrected" sub-scheme token if present, then read the coefficient.
        const auto& tl = std::get<NeoN::TokenList>(inputs);
        if (tl.peekIs<std::string>())
        {
            const std::string& sub = tl.next<std::string>();
            NF_ASSERT(
                sub == "corrected", "limited snGrad: only 'corrected' sub-scheme is supported"
            );
        }
        return {tl.next<scalar>()};
    }

    template<typename ValueType>
    NEON_INLINE_FUNCTION scalar operator()(const ValueType& ortho, const ValueType& corr) const
    {
        const scalar absCorr = mag(corr);
        return (absCorr > scalar(0)) ? Kokkos::min(
                   limitCoeff * mag(ortho) / ((scalar(1) - limitCoeff) * absCorr + ROOTVSMALL),
                   scalar(1)
               )
                                     : scalar(1);
    }
};

template<typename ValueType>
using LimitedCorrected = CorrectedScheme<ValueType, LimitedCorrection>;

// Instantiated in corrected.cpp, so includers do not compile the members again.
extern template class CorrectedScheme<scalar, LimitedCorrection>;
extern template class CorrectedScheme<Vec3, LimitedCorrection>;

} // namespace NeoN
