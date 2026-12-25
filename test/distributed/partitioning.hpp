// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

namespace NeoN
{

namespace detail
{

/** @brief Partition a field of a 1D uniform mesh into the rank-local part.
 *
 * The owned cells or the internal faces are the rank's slice of the global internal vector, the
 * ghost cells or the processor faces take the global value behind the processor face. The physical
 * patches get calculated boundary conditions with the global boundary values.
 *
 * @param oriented whether the field is a face flux: a processor face points out of its owner, so
 * on the left processor face of a rank the flux of the global mesh changes its sign.
 */
template<typename FieldType>
FieldType oneDPartitionField(
    FieldType field,
    UnstructuredMesh& mesh,
    NeoN::mpi::Environment mpiEnviron,
    const bool oriented = false
)
{
    using ValueType = typename FieldType::VectorValueType;
    const auto globalInternalH = field.internalVector().copyToHost();
    const auto globalInternal = globalInternalH.view();
    const localIdx localSize = static_cast<localIdx>(globalInternal.size()) / mpiEnviron.sizeRank();
    const localIdx firstIdx = mpiEnviron.rank() * mesh.nCells();

    FieldType ret(
        field.exec(),
        field.name + "Part",
        mesh,
        finiteVolume::cellCentred::createCalculatedBCs<
            typename std::decay_t<decltype(field.boundaryConditions())>::value_type>(mesh)
    );
    auto retInternalH = ret.internalVector().copyToHost();
    auto retInternal = retInternalH.view();
    for (localIdx i = 0; i < localSize; ++i)
    {
        retInternal[i] = globalInternal[firstIdx + i];
    }

    // the processor faces, one per patch, their neighbour (ghost) is the global cell or face
    // behind them
    const auto& procPatches = mesh.procPatches();
    for (localIdx procFacei = 0; procFacei < procPatches.nPatches(); ++procFacei)
    {
        const bool left = procPatches.neighbourRank[static_cast<sizeType>(procFacei)]
                        < static_cast<localIdx>(mpiEnviron.rank());
        const localIdx gIdx = left ? firstIdx - 1 : firstIdx + localSize;
        const scalar sign = (oriented && left) ? scalar(-1) : scalar(1);
        retInternal[localSize + procFacei] = sign * globalInternal[gIdx];
    }
    ret.internalVector() = retInternalH.copyToExecutor(field.exec());
    if constexpr (std::is_same_v<FieldType, finiteVolume::cellCentred::VolumeField<ValueType>>)
    {
        ret.boundaryData().markGhostsExchanged(true);
    }

    // Copy physical boundary face values from the global field.
    // First rank owns the leading global boundary faces; last rank owns the trailing ones.
    const auto nBoundaryFaces = static_cast<localIdx>(mesh.nBoundaryFaces());
    if (nBoundaryFaces > 0)
    {
        const auto nGlobalBdFaces = static_cast<localIdx>(field.boundaryData().value().size());
        const auto globalBdH = field.boundaryData().value().copyToHost();
        auto retBdH = ret.boundaryData().value().copyToHost();
        const bool isFirst = (mpiEnviron.rank() == 0);
        for (localIdx bfi = 0; bfi < nBoundaryFaces; bfi++)
        {
            const localIdx globalBfi = isFirst ? bfi : (nGlobalBdFaces - nBoundaryFaces + bfi);
            retBdH.view()[bfi] = globalBdH.view()[globalBfi];
        }
        ret.boundaryData().value() = retBdH.copyToExecutor(field.exec());
    }

    return ret;
}

/** @brief Check the geometry of the physical boundary and the processor faces of a part.
 *
 * Both point out of their owner, a cell of a uniform mesh with cellSize; the neighbour of a
 * processor face is the ghost cell behind it.
 */
inline void requireConsistentPartGeometry(const UnstructuredMesh& meshPart, const scalar cellSize)
{
    const scalar tol = 100 * std::numeric_limits<scalar>::epsilon();
    const auto cellCenters = meshPart.cellCenters().copyToHost();

    const auto& bMesh = meshPart.boundaryMesh();
    const auto bOwners = bMesh.faceOwners().copyToHost();
    const auto bFaceCenters = bMesh.faceCenters().copyToHost();
    const auto ownerCenters = bMesh.ownerCellCenters().copyToHost();
    const auto bNormals = bMesh.faceNormals().copyToHost();
    const auto delta = bMesh.delta().copyToHost();
    const auto deltaCoeffs = bMesh.deltaCoeffs().copyToHost();
    for (localIdx bfi = 0; bfi < static_cast<localIdx>(meshPart.nBoundaryFaces()); ++bfi)
    {
        const auto d = bFaceCenters.view()[bfi] - ownerCenters.view()[bfi];
        REQUIRE(mag(ownerCenters.view()[bfi] - cellCenters.view()[bOwners.view()[bfi]]) < tol);
        REQUIRE(mag(delta.view()[bfi] - d) < tol);
        REQUIRE((d & bNormals.view()[bfi]) > 0);
        REQUIRE(deltaCoeffs.view()[bfi] * mag(d) == Catch::Approx(1.0));
    }

    const auto owners = meshPart.faceOwners().copyToHost();
    const auto neighbours = meshPart.faceNeighbors().copyToHost();
    const auto faceCenters = meshPart.faceCenters().copyToHost();
    const auto normals = meshPart.faceNormals().copyToHost();
    REQUIRE(owners.size() == meshPart.nInternalAndProcFaces());
    REQUIRE(neighbours.size() == meshPart.nInternalAndProcFaces());
    for (localIdx g = 0; g < static_cast<localIdx>(meshPart.nProcFaces()); ++g)
    {
        const auto facei = static_cast<localIdx>(meshPart.nInternalFaces()) + g;
        REQUIRE(neighbours.view()[facei] == static_cast<label>(meshPart.nCells()) + g);
        const auto d = faceCenters.view()[facei] - cellCenters.view()[owners.view()[facei]];
        REQUIRE((d & normals.view()[facei]) > 0);
        REQUIRE(mag(d) == Catch::Approx(0.5 * cellSize));
    }
}

} // namespace detail

} // namespace NeoN
