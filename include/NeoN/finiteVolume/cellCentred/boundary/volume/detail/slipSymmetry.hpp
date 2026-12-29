// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

#include "NeoN/fields/field.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

// Shared implementation behind the `slip` and `symmetry` boundary conditions: they apply the same
// operator and differ only in their registered name and in where they may be applied (slip on a
// wall/regular patch, symmetry on a symmetry-plane patch). The operator is, per face:
//   scalar => zero-gradient
//   vector => tangential projection of the boundary value (the normal component is removed), plus a
//             normal-damping surface-normal gradient that drives the normal component of the cell
//             value towards zero.
//
// The normal damping can be realised two ways, selected by NormalDamping:
//   - Deferred: written into refGrad as -deltaCoeffs*(v·n)*n, so it enters the per-component RHS
//     through the existing fixed-gradient assembly. Keeps the shared scalar matrix + multi-RHS
//     solve, at the cost of lagging the normal coupling by one outer iteration.
//   - Implicit: refGrad is left zero here; the BoundaryAttributes::transformImplicit flag signals
//     the Laplacian assembly to add a per-component diagonal correction (γ|S|·deltaCoeffs·|n_c|)
//     instead, which the solver applies column-by-column. Fully implicit, single matrix, but the
//     solve runs segregated rather than multi-RHS.
//
// NOTE: a future Tensor specialization (e.g. for a transported Reynolds-stress field) must use the
// full reflective transform (T + H·T·H)/2 with H = I - 2 n⊗n, NOT a per-component projection.
namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
{

enum class NormalDamping
{
    Deferred, ///< normal damping via refGrad -> per-component RHS (multi-RHS friendly)
    Implicit  ///< normal damping via per-component diagonal correction (segregated solve)
};

/** @brief Read the "implicit" flag from a slip/symmetry patch dictionary.
 *
 * Defaults to TRUE (Implicit). The velocity is solved as a shared scalar matrix with a Vec3
 * (multi-RHS) Ginkgo solve, so the direction-dependent slip/symmetry normal damping
 * (gamma|S|*Delta*|n_c|, different per component) cannot be carried by the shared scalar diagonal.
 * Implicit mode routes it through the per-component diagCmpt store, which the solver applies
 * column-by-column, constraining the wall-normal velocity in the solve. The Deferred alternative
 * only writes the damping into refGrad (RHS) and lags it one outer iteration, which is too weak to
 * hold the normal component on a developed field and lets the wall-normal velocity diverge in the
 * momentum solve at slip/symmetry boundaries.
 * Set "implicit no" on a patch to opt back into the Deferred treatment. A boolean read from a
 * dictionary arrives as a word/string, so accept bool, int, and the common truthy spellings.
 */
inline bool readTransformImplicit(const Dictionary& dict)
{
    const std::string key = "implicit";
    if (!dict.contains(key)) return true;
    if (dict.isType<bool>(key)) return dict.get<bool>(key);
    if (dict.isType<int>(key)) return dict.get<int>(key) != 0;
    if (dict.isType<std::string>(key))
    {
        const std::string v = dict.get<std::string>(key);
        return (v == "true" || v == "yes" || v == "on" || v == "1");
    }
    return false;
}

/** @brief Map the implicit flag onto the NormalDamping mode. */
inline NormalDamping normalDampingMode(bool implicit)
{
    return implicit ? NormalDamping::Implicit : NormalDamping::Deferred;
}

// Primary declaration
template<typename ValueType>
void setSlipSymmetryValue(
    Field<ValueType>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    NormalDamping mode
);

// --- Scalar specialization: zero-gradient (mode is irrelevant; no normal component) ---
template<>
void setSlipSymmetryValue<NeoN::scalar>(
    Field<NeoN::scalar>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    [[maybe_unused]] NormalDamping mode
);

// --- Vec3 specialization: tangential projection + normal damping ---
template<>
void setSlipSymmetryValue<NeoN::Vec3>(
    Field<NeoN::Vec3>& domainVector,
    const UnstructuredMesh& mesh,
    std::pair<localIdx, localIdx> range,
    NormalDamping mode
);

} // namespace NeoN::finiteVolume::cellCentred::volumeBoundary::detail
