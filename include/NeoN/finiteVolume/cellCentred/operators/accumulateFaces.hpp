// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "NeoN/core/atomicOps.hpp"
#include "NeoN/core/deviceFunctions.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/loopStrategy.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/cellToFaceStencil.hpp"
#include "NeoN/linearAlgebra/faceToMatrixAddress.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

// The kernels below are named functors, not NEON_LAMBDAs, because they are templates that must
// live in a header (see the note at NEON_LAMBDA's definition in core/deviceFunctions.hpp).

namespace NeoN::finiteVolume::cellCentred
{

/* @brief accumulation by summation */
struct SumOp
{
    template<typename T>
    NEON_INLINE_FUNCTION static T combine(const T& a, const T& b)
    {
        return a + b;
    }

    template<typename T>
    NEON_INLINE_FUNCTION static void combineAtomic(const AtomicOps& atomic, T& target, const T& v)
    {
        atomic(target) += v;
    }
};

/* @brief accumulation by the maximum, per component for Vec3 and Tensor */
struct MaxOp
{
    template<typename T>
    NEON_INLINE_FUNCTION static T combine(const T& a, const T& b)
    {
        return maxOf(a, b);
    }

    template<typename T>
    NEON_INLINE_FUNCTION static void combineAtomic(const AtomicOps& atomic, T& target, const T& v)
    {
        atomic(target).max(v);
    }
};

/* @brief accumulation by the minimum, per component for Vec3 and Tensor */
struct MinOp
{
    template<typename T>
    NEON_INLINE_FUNCTION static T combine(const T& a, const T& b)
    {
        return minOf(a, b);
    }

    template<typename T>
    NEON_INLINE_FUNCTION static void combineAtomic(const AtomicOps& atomic, T& target, const T& v)
    {
        atomic(target).min(v);
    }
};

/* @brief the element of a cell in the output: the cell index itself */
struct CellIndex
{
    NEON_INLINE_FUNCTION localIdx operator()(const localIdx celli) const { return celli; }
};

/* @brief the element of a cell in the output: its diagonal entry in the system matrix values */
struct MatrixDiagIndex
{
    la::FaceToMatrixView ma;

    NEON_INLINE_FUNCTION localIdx operator()(const localIdx celli) const
    {
        return ma.diagIdx(celli);
    }
};

namespace accumulateDetail
{

template<typename Op, typename ValueType, typename Contribution, typename Index>
struct FaceBasedKernel
{
    View<const label> owner;
    View<const label> neighbour;
    View<ValueType> out;
    Contribution contribution;
    Index index;
    AtomicOps atomic;

    NEON_INLINE_FUNCTION void operator()(const localIdx facei) const
    {
        const auto own = owner[facei];
        const auto nei = neighbour[facei];
        Op::combineAtomic(atomic, out[index(own)], ValueType(contribution(facei, own, true)));
        Op::combineAtomic(atomic, out[index(nei)], ValueType(contribution(facei, nei, false)));
    }
};

template<typename ValueType, typename Flux>
struct FluxFaceBasedKernel
{
    View<const label> owner;
    View<const label> neighbour;
    View<ValueType> out;
    Flux flux;
    AtomicOps atomic;

    NEON_INLINE_FUNCTION void operator()(const localIdx facei) const
    {
        const ValueType value = flux(facei);
        atomic(out[owner[facei]]) += value;
        atomic(out[neighbour[facei]]) -= value;
    }
};

template<typename Op, typename ValueType, typename Contribution, typename Index>
struct CellBasedKernel
{
    View<const label> owner;
    View<const localIdx> cellFaces;
    View<const localIdx> cellFaceOffsets;
    localIdx nInternalFaces;
    View<ValueType> out;
    Contribution contribution;
    Index index;

    NEON_INLINE_FUNCTION void operator()(const localIdx celli) const
    {
        const auto i = index(celli);
        ValueType acc = out[i];
        for (auto s = cellFaceOffsets[celli]; s < cellFaceOffsets[celli + 1]; ++s)
        {
            const auto facei = cellFaces[s];
            if (facei >= nInternalFaces)
                break; // a cell's boundary faces come after its internal ones
            acc = Op::combine(acc, ValueType(contribution(facei, celli, owner[facei] == celli)));
        }
        out[i] = acc;
    }
};

/* @brief +flux to the owner, -flux to the neighbour, as a contribution */
template<typename Flux>
struct FluxContribution
{
    Flux flux;

    NEON_INLINE_FUNCTION auto
    operator()(const localIdx facei, const localIdx, const bool isOwner) const
    {
        return flux(facei) * (isOwner ? scalar(1) : scalar(-1));
    }
};

inline std::string kernelName(const std::string& name, LoopStrategy strategy)
{
    return name + "::" + toString(strategy);
}

} // namespace accumulateDetail

/* @brief accumulates a contribution of every internal face into its owner and neighbour cell
 *
 * For every internal face f and each of its two cells c, out[index(c)] is combined (Op: SumOp,
 * MaxOp or MinOp) with contribution(f, c, isOwner), where isOwner is true for the owner cell.
 * faceBased loops over the faces with atomic updates, cellBased loops over the cells and their
 * faces from readOrCreateCellFaces(mesh) without atomics. The contribution may also write
 * elements that belong to the pair (f, c) alone, e.g. the off-diagonal matrix entry of face f in
 * the row of cell c. Boundary faces are not visited.
 *
 * @param exec the executor of out
 * @param strategy face- or cell-based loop
 * @param mesh the mesh
 * @param out the per-cell values to accumulate into, element index(c) for cell c
 * @param contribution device functor (localIdx facei, localIdx celli, bool isOwner) -> value
 * @param name kernel name, suffixed with ::faceBased or ::cellBased
 * @param index device functor localIdx celli -> element of out, CellIndex by default
 */
template<typename Op = SumOp, typename ValueType, typename Contribution, typename Index = CellIndex>
void accumulateFaceContributions(
    const Executor& exec,
    LoopStrategy strategy,
    const UnstructuredMesh& mesh,
    View<ValueType> out,
    const Contribution& contribution,
    const std::string& name,
    const Index& index = {}
)
{
    const auto owner = mesh.faceOwners().view();
    if (strategy == LoopStrategy::faceBased)
    {
        parallelFor(
            exec,
            {0, mesh.nInternalFaces()},
            accumulateDetail::FaceBasedKernel<Op, ValueType, Contribution, Index> {
                owner, mesh.faceNeighbors().view(), out, contribution, index, atomicOps(exec)
            },
            accumulateDetail::kernelName(name, strategy)
        );
        return;
    }
    const auto cellFaces = readOrCreateCellFaces(mesh);
    parallelFor(
        exec,
        {0, mesh.nCells()},
        accumulateDetail::CellBasedKernel<Op, ValueType, Contribution, Index> {
            owner,
            cellFaces->values().view(),
            cellFaces->segments().view(),
            static_cast<localIdx>(mesh.nInternalFaces()),
            out,
            contribution,
            index
        },
        accumulateDetail::kernelName(name, strategy)
    );
}

/* @brief adds the flux of every internal face to its owner cell and subtracts it from its
 * neighbour cell: out[owner(f)] += flux(f), out[neighbour(f)] -= flux(f)
 *
 * The conservative special case of accumulateFaceContributions; faceBased evaluates the flux
 * once per face.
 *
 * @param flux device functor localIdx facei -> value
 */
template<typename ValueType, typename Flux>
void accumulateFaceFluxes(
    const Executor& exec,
    LoopStrategy strategy,
    const UnstructuredMesh& mesh,
    View<ValueType> out,
    const Flux& flux,
    const std::string& name
)
{
    if (strategy == LoopStrategy::faceBased)
    {
        parallelFor(
            exec,
            {0, mesh.nInternalFaces()},
            accumulateDetail::FluxFaceBasedKernel<ValueType, Flux> {
                mesh.faceOwners().view(), mesh.faceNeighbors().view(), out, flux, atomicOps(exec)
            },
            accumulateDetail::kernelName(name, strategy)
        );
        return;
    }
    accumulateFaceContributions(
        exec, strategy, mesh, out, accumulateDetail::FluxContribution<Flux> {flux}, name
    );
}

} // namespace NeoN::finiteVolume::cellCentred
