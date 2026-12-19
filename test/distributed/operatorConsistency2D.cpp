// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

// Compares the operators of a serial run with a partitioned run on a non-orthogonal 2D mesh.
// The partition stores the processor faces like NeoFOAM passes on a decomposePar case: the face
// belongs to the local cell, its normal and flux point out of it, its weight is the interpolation
// weight of the local cell and its delta is the full centre-to-centre vector.

#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>

#include "catch2_common.hpp"

#include "../dsl/common.hpp"

namespace dsl = NeoN::dsl;

namespace NeoN
{

namespace
{

constexpr localIdx NX = 6;
constexpr localIdx NY = 6;

// deterministic data, identical on all ranks
scalar wave(scalar a, scalar b, scalar c) { return std::sin(a * b + c); }

template<typename ValueType>
ValueType sample(scalar seed)
{
    if constexpr (std::is_same_v<ValueType, scalar>)
    {
        return wave(2.9, seed, 0.2);
    }
    else
    {
        return Vec3(wave(2.9, seed, 0.2), wave(0.7, seed, 1.9), wave(2.1, seed, 0.6));
    }
}

/* @brief a 2D uniform mesh with the cell centres moved off the face-normal lines, so that all
** internal faces are non-orthogonal and have weights != 0.5
*/
UnstructuredMesh createSkewedMesh(const Executor& exec)
{
    auto base = create2DUniformMesh(exec, NX, NY);
    const scalar h = scalar(1) / static_cast<scalar>(NX);
    auto cellCentersH = base.cellCenters().copyToHost();
    auto cc = cellCentersH.view();
    for (localIdx c = 0; c < static_cast<localIdx>(cellCentersH.size()); ++c)
    {
        cc[c][0] += 0.2 * h * wave(1.7, static_cast<scalar>(c), 0.3);
        cc[c][1] += 0.2 * h * wave(2.3, static_cast<scalar>(c), 1.1);
    }

    const auto& bMesh = base.boundaryMesh();
    const auto ownersH = bMesh.faceOwners().copyToHost();
    const auto faceCentersH = bMesh.faceCenters().copyToHost();
    const auto nBFaces = static_cast<sizeType>(ownersH.size());
    std::vector<Vec3> ownerCenters(nBFaces);
    std::vector<Vec3> delta(nBFaces);
    std::vector<scalar> deltaCoeffs(nBFaces);
    for (sizeType f = 0; f < nBFaces; ++f)
    {
        const auto fi = static_cast<localIdx>(f);
        ownerCenters[f] = cc[ownersH.view()[fi]];
        delta[f] = faceCentersH.view()[fi] - ownerCenters[f];
        deltaCoeffs[f] = scalar(1) / mag(delta[f]);
    }

    BoundaryMesh boundaryMesh(
        exec,
        bMesh.faceOwners(),
        bMesh.faceCenters(),
        {exec, ownerCenters},
        bMesh.faceNormals(),
        bMesh.faceAreas(),
        bMesh.faceUnitNormals(),
        {exec, delta},
        bMesh.weights(),
        {exec, deltaCoeffs},
        bMesh.offset()
    );

    return UnstructuredMesh(
        exec,
        base.points(),
        base.cellVolumes(),
        cellCentersH.copyToExecutor(exec),
        base.faceNormals(),
        base.faceCenters(),
        base.faceAreas(),
        base.faceOwners(),
        base.faceNeighbors(),
        std::move(boundaryMesh)
    );
}

/* @brief maps from the rank-local part back to the serial mesh */
struct PartMaps
{
    std::vector<localIdx> cells;         // serial cell of each local cell
    std::vector<localIdx> internalFaces; // serial internal face of each local internal face
    std::vector<localIdx> boundaryFaces; // serial boundary face of each local physical face
    std::vector<localIdx> procFaces;     // serial internal face of each processor face
    std::vector<bool> procIsOwner;       // the local cell is the serial owner of the proc face
    std::vector<localIdx> procNeiCells;  // serial cell on the other side of the proc face
};

/* @brief the rank-local part of the serial mesh */
struct Part : PartMaps
{
    UnstructuredMesh mesh;
};

/* @brief diagonal bands of cells, so that the processor faces have x and y normals and the local
** cell is the serial owner on one side of the band and the serial neighbour on the other
*/
localIdx rankOf(const Vec3& cellCenter, localIdx nRanks)
{
    const auto i = static_cast<localIdx>(cellCenter[0] * NX);
    const auto j = static_cast<localIdx>(cellCenter[1] * NY);
    return ((i + j) * nRanks) / (NX + NY - 1);
}

Part partition(const UnstructuredMesh& mesh, const mpi::Environment& mpiEnviron)
{
    const auto exec = mesh.exec();
    const auto rank = mpiEnviron.rank();
    const auto nRanks = mpiEnviron.sizeRank();

    const auto ccH = mesh.cellCenters().copyToHost();
    const auto cc = ccH.view();
    const auto ownH = mesh.faceOwners().copyToHost();
    const auto neiH = mesh.faceNeighbors().copyToHost();
    const auto sfH = mesh.faceNormals().copyToHost();
    const auto cfH = mesh.faceCenters().copyToHost();
    const auto magSfH = mesh.faceAreas().copyToHost();
    const auto own = ownH.view();
    const auto nei = neiH.view();
    const auto sf = sfH.view();
    const auto cf = cfH.view();
    const auto magSf = magSfH.view();

    PartMaps part;

    const auto nCells = static_cast<localIdx>(mesh.nCells());
    std::vector<localIdx> cellRank(static_cast<sizeType>(nCells));
    std::vector<localIdx> toLocal(static_cast<sizeType>(nCells), -1);
    for (localIdx c = 0; c < nCells; ++c)
    {
        cellRank[static_cast<sizeType>(c)] = rankOf(cc[c], nRanks);
        if (cellRank[static_cast<sizeType>(c)] == rank)
        {
            toLocal[static_cast<sizeType>(c)] = static_cast<localIdx>(part.cells.size());
            part.cells.push_back(c);
        }
    }
    auto local = [&](localIdx c) { return toLocal[static_cast<sizeType>(c)]; };
    auto rankOfCell = [&](localIdx c) { return cellRank[static_cast<sizeType>(c)]; };

    std::vector<Vec3> cellCenters, faceNormals, faceCenters;
    std::vector<scalar> cellVolumes, faceAreas;
    std::vector<label> faceOwners, faceNeighbours;
    const auto volH = mesh.cellVolumes().copyToHost();
    for (auto c : part.cells)
    {
        cellCenters.push_back(cc[c]);
        cellVolumes.push_back(volH.view()[c]);
    }

    // internal faces, and the cut faces per neighbour rank in serial face order
    std::map<localIdx, std::vector<localIdx>> cutFaces;
    const auto nInternalFaces = static_cast<localIdx>(mesh.nInternalFaces());
    for (localIdx f = 0; f < nInternalFaces; ++f)
    {
        const auto ro = rankOfCell(own[f]);
        const auto rn = rankOfCell(nei[f]);
        if (ro == rank && rn == rank)
        {
            part.internalFaces.push_back(f);
            faceOwners.push_back(static_cast<label>(local(own[f])));
            faceNeighbours.push_back(static_cast<label>(local(nei[f])));
            faceNormals.push_back(sf[f]);
            faceCenters.push_back(cf[f]);
            faceAreas.push_back(magSf[f]);
        }
        else if (ro == rank || rn == rank)
        {
            cutFaces[ro == rank ? rn : ro].push_back(f);
        }
    }

    // physical patches keep their order and may be empty, the processor patches follow
    const auto& bMesh = mesh.boundaryMesh();
    const auto bOwnH = bMesh.faceOwners().copyToHost();
    const auto bCfH = bMesh.faceCenters().copyToHost();
    const auto bSfH = bMesh.faceNormals().copyToHost();
    const auto bMagSfH = bMesh.faceAreas().copyToHost();
    const auto bNfH = bMesh.faceUnitNormals().copyToHost();
    const auto bDeltaH = bMesh.delta().copyToHost();
    const auto bWH = bMesh.weights().copyToHost();
    const auto bDcH = bMesh.deltaCoeffs().copyToHost();

    std::vector<label> bOwners;
    std::vector<Vec3> bCenters, bOwnerCenters, bNormals, bUnitNormals, bDelta;
    std::vector<scalar> bAreas, bWeights, bDeltaCoeffs;
    std::vector<localIdx> offset {0};
    const auto& serialOffset = bMesh.offset();
    for (sizeType patchi = 0; patchi + 1 < serialOffset.size(); ++patchi)
    {
        for (localIdx bf = serialOffset[patchi]; bf < serialOffset[patchi + 1]; ++bf)
        {
            const auto c = bOwnH.view()[bf];
            if (rankOfCell(c) != rank) continue;
            part.boundaryFaces.push_back(bf);
            bOwners.push_back(static_cast<label>(local(c)));
            bCenters.push_back(bCfH.view()[bf]);
            bOwnerCenters.push_back(cc[c]);
            bNormals.push_back(bSfH.view()[bf]);
            bAreas.push_back(bMagSfH.view()[bf]);
            bUnitNormals.push_back(bNfH.view()[bf]);
            bDelta.push_back(bDeltaH.view()[bf]);
            bWeights.push_back(bWH.view()[bf]);
            bDeltaCoeffs.push_back(bDcH.view()[bf]);
        }
        offset.push_back(static_cast<localIdx>(bOwners.size()));
    }

    // the processor faces follow the internal faces, pointing out of the local cell; their
    // geometry is given as processorFvPatch computes it
    ProcessorPatches procPatches;
    procPatches.distributed = true;
    std::vector<scalar> procWeights, procDeltaCoeffs;
    std::vector<Vec3> procCorrectionVectors;
    const auto nLocalCells = static_cast<label>(part.cells.size());
    for (const auto& [neiRank, faces] : cutFaces)
    {
        procPatches.neighbourRank.push_back(neiRank);
        for (auto f : faces)
        {
            const bool isOwner = rankOfCell(own[f]) == rank;
            const auto c = isOwner ? own[f] : nei[f];
            const auto cNei = isOwner ? nei[f] : own[f];
            const scalar sign = isOwner ? 1 : -1;
            const Vec3 n = sign * sf[f] / magSf[f];
            const Vec3 delta = cc[cNei] - cc[c];
            part.procFaces.push_back(f);
            part.procIsOwner.push_back(isOwner);
            part.procNeiCells.push_back(cNei);
            faceNeighbours.push_back(nLocalCells + static_cast<label>(procWeights.size()));
            faceOwners.push_back(static_cast<label>(local(c)));
            faceNormals.push_back(sign * sf[f]);
            faceCenters.push_back(cf[f]);
            faceAreas.push_back(magSf[f]);
            // interpolation weight of the local cell, as processorFvPatch::makeWeights
            procWeights.push_back((n & (cc[cNei] - cf[f])) / (n & delta));
            procDeltaCoeffs.push_back(scalar(1) / (n & delta));
            procCorrectionVectors.push_back(n - delta * procDeltaCoeffs.back());
        }
        procPatches.offset.push_back(static_cast<localIdx>(procWeights.size()));
    }

    BoundaryMesh boundaryMesh(
        exec,
        {exec, bOwners},
        {exec, bCenters},
        {exec, bOwnerCenters},
        {exec, bNormals},
        {exec, bAreas},
        {exec, bUnitNormals},
        {exec, bDelta},
        {exec, bWeights},
        {exec, bDeltaCoeffs},
        offset
    );

    UnstructuredMesh meshPart(
        exec,
        mesh.points(),
        {exec, cellVolumes},
        {exec, cellCenters},
        {exec, faceNormals},
        {exec, faceCenters},
        {exec, faceAreas},
        {exec, faceOwners},
        {exec, faceNeighbours},
        std::move(boundaryMesh),
        std::move(procPatches),
        ProcessorFaceGeometry {
            {exec, procWeights}, {exec, procDeltaCoeffs}, {exec, procCorrectionVectors}
        }
    );
    return Part {std::move(part), std::move(meshPart)};
}

template<typename ValueType>
fvcc::VolumeField<ValueType> createVolumeField(const UnstructuredMesh& mesh)
{
    const auto nCells = static_cast<localIdx>(mesh.nCells());
    std::vector<ValueType> values(static_cast<sizeType>(nCells));
    for (localIdx c = 0; c < nCells; ++c)
    {
        values[static_cast<sizeType>(c)] = sample<ValueType>(static_cast<scalar>(c));
    }
    fvcc::VolumeField<ValueType> u(
        mesh.exec(),
        "u",
        mesh,
        Vector<ValueType>(mesh.exec(), values),
        fvcc::createCalculatedBCs<fvcc::VolumeBoundary<ValueType>>(mesh)
    );
    u.correctBoundaryConditions();
    auto bH = u.boundaryData().value().copyToHost();
    for (localIdx bf = 0; bf < static_cast<localIdx>(bH.size()); ++bf)
    {
        bH.view()[bf] = sample<ValueType>(100 + static_cast<scalar>(bf));
    }
    u.boundaryData().value() = bH.copyToExecutor(mesh.exec());
    return u;
}

template<typename ValueType>
fvcc::VolumeField<ValueType> partitionField(const fvcc::VolumeField<ValueType>& u, const Part& part)
{
    const auto exec = part.mesh.exec();
    const auto uH = u.internalVector().copyToHost();
    const auto uBH = u.boundaryData().value().copyToHost();
    std::vector<ValueType> values;
    for (auto c : part.cells)
    {
        values.push_back(uH.view()[c]);
    }
    fvcc::VolumeField<ValueType> uPart(
        exec,
        u.name,
        part.mesh,
        Vector<ValueType>(exec, values),
        fvcc::createCalculatedBCs<fvcc::VolumeBoundary<ValueType>>(part.mesh)
    );
    auto bH = uPart.boundaryData().value().copyToHost();
    for (sizeType bf = 0; bf < part.boundaryFaces.size(); ++bf)
    {
        bH.view()[static_cast<localIdx>(bf)] = uBH.view()[part.boundaryFaces[bf]];
    }
    uPart.boundaryData().value() = bH.copyToExecutor(exec);
    // fills the processor faces with the neighbour cell values
    uPart.correctBoundaryConditions();
    return uPart;
}

/* @brief face values from f(serial face index, serial owner side), proc faces flip with
** the orientation if it is a flux
*/
fvcc::SurfaceField<scalar> createSurfaceField(
    const UnstructuredMesh& mesh, const std::string& name, std::function<scalar(localIdx)> value
)
{
    fvcc::SurfaceField<scalar> sf(
        mesh.exec(), name, mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh)
    );
    const auto nInternalFaces = static_cast<localIdx>(mesh.nInternalFaces());
    std::vector<scalar> internal(static_cast<sizeType>(nInternalFaces));
    for (localIdx f = 0; f < nInternalFaces; ++f)
    {
        internal[static_cast<sizeType>(f)] = value(f);
    }
    sf.internalVector() = Vector<scalar>(mesh.exec(), internal);
    auto bH = sf.boundaryData().value().copyToHost();
    for (localIdx bf = 0; bf < static_cast<localIdx>(bH.size()); ++bf)
    {
        bH.view()[bf] = value(nInternalFaces + bf);
    }
    sf.boundaryData().value() = bH.copyToExecutor(mesh.exec());
    return sf;
}

fvcc::SurfaceField<scalar>
partitionSurfaceField(const fvcc::SurfaceField<scalar>& sf, const Part& part, bool isFlux)
{
    const auto exec = part.mesh.exec();
    const auto sfH = sf.internalVector().copyToHost();
    const auto sfBH = sf.boundaryData().value().copyToHost();
    fvcc::SurfaceField<scalar> sfPart(
        exec,
        sf.name,
        part.mesh,
        fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(part.mesh)
    );
    // the internal faces, then the processor faces
    std::vector<scalar> internal;
    for (auto f : part.internalFaces)
    {
        internal.push_back(sfH.view()[f]);
    }
    for (sizeType pf = 0; pf < part.procFaces.size(); ++pf)
    {
        const scalar sign = (isFlux && !part.procIsOwner[pf]) ? -1 : 1;
        internal.push_back(sign * sfH.view()[part.procFaces[pf]]);
    }
    sfPart.internalVector() = Vector<scalar>(exec, internal);
    auto bH = sfPart.boundaryData().value().copyToHost();
    const auto nBoundaryFaces = static_cast<localIdx>(part.boundaryFaces.size());
    for (localIdx bf = 0; bf < nBoundaryFaces; ++bf)
    {
        bH.view()[bf] = sfBH.view()[part.boundaryFaces[static_cast<sizeType>(bf)]];
    }
    sfPart.boundaryData().value() = bH.copyToExecutor(exec);
    return sfPart;
}

template<typename ValueType>
void checkCells(
    const Part& part, const Vector<ValueType>& serial, const Vector<ValueType>& parallel
)
{
    // CHECK instead of REQUIRE, so all ranks still reach the same communication calls
    const scalar tol = 1e-10;
    const auto serialH = serial.copyToHost();
    const auto parallelH = parallel.copyToHost();
    REQUIRE(parallelH.size() == part.cells.size());
    for (sizeType i = 0; i < part.cells.size(); ++i)
    {
        const auto s = serialH.view()[part.cells[i]];
        const auto p = parallelH.view()[static_cast<localIdx>(i)];
        INFO("serial cell " << part.cells[i] << " serial " << s << " parallel " << p);
        CHECK(mag(p - s) <= tol * (1 + mag(s)));
    }
}

/* @brief the owned cells of a partitioned field against the serial field */
template<typename ValueType>
void checkCells(
    const Part& part,
    const fvcc::VolumeField<ValueType>& serial,
    const fvcc::VolumeField<ValueType>& parallel
)
{
    REQUIRE(serial.nGhost() == 0);
    REQUIRE(parallel.nGhost() == static_cast<localIdx>(part.procFaces.size()));
    checkCells(
        part, serial.internalVector(), take(parallel.internalVector(), {0, parallel.nOwned()})
    );
}

/* @brief rows of A x with the serial cell values x, the processor columns from the
** offDiagonalMatrix
*/
template<typename LinearSystem>
std::vector<scalar>
matrixTimesCellValues(const LinearSystem& ls, const std::vector<localIdx>& cells, const Part* part)
{
    auto x = [](localIdx serialCell) { return 1 + 0.5 * wave(0.9, serialCell, 0.4); };
    const auto& matrix = ls.matrix();
    const auto rowOffsH = matrix.sparsity()->rowOffs().copyToHost();
    const auto colIdxsH = matrix.sparsity()->colIdxs().copyToHost();
    const auto valuesH = matrix.values().copyToHost();
    std::vector<scalar> ax(cells.size(), 0);
    for (sizeType row = 0; row < cells.size(); ++row)
    {
        const auto r = static_cast<localIdx>(row);
        for (auto j = rowOffsH.view()[r]; j < rowOffsH.view()[r + 1]; ++j)
        {
            ax[row] += valuesH.view()[j] * x(cells[static_cast<sizeType>(colIdxsH.view()[j])]);
        }
    }
    if (part != nullptr && !part->procFaces.empty())
    {
        const auto& offDiag = ls.offDiagonalMatrix();
        const auto rowIdxsH = offDiag.sparsity()->rowIdxs().copyToHost();
        const auto offValuesH = offDiag.values().copyToHost();
        const auto& sortPerm = la::procFaceRowOrder(part->mesh).sortPerm;
        for (sizeType k = 0; k < sortPerm.size(); ++k)
        {
            const auto procFacei = static_cast<sizeType>(sortPerm[k]);
            const auto ki = static_cast<localIdx>(k);
            ax[static_cast<sizeType>(rowIdxsH.view()[ki])] +=
                offValuesH.view()[ki] * x(part->procNeiCells[procFacei]);
        }
    }
    return ax;
}

template<typename LinearSystem>
void checkSystem(const Part& part, const LinearSystem& ls, const LinearSystem& lsPart)
{
    checkCells(part, ls.matrix().diag(), lsPart.matrix().diag());
    checkCells(part, ls.rhs(), lsPart.rhs());

    std::vector<localIdx> serialCells(static_cast<sizeType>(ls.rhs().size()));
    std::iota(serialCells.begin(), serialCells.end(), 0);
    const auto ax = matrixTimesCellValues(ls, serialCells, nullptr);
    const auto axPart = matrixTimesCellValues(lsPart, part.cells, &part);
    for (sizeType i = 0; i < part.cells.size(); ++i)
    {
        INFO("A x of serial cell " << part.cells[i]);
        CHECK(axPart[i] == Catch::Approx(ax[static_cast<sizeType>(part.cells[i])]).margin(1e-10));
    }
}

Dictionary schemes(const TokenList& divScheme, const TokenList& lapScheme)
{
    return Dictionary {
        {"divSchemes", Dictionary {{"div(phi,u)", divScheme}}},
        {"laplacianSchemes", Dictionary {{"laplacian(gamma,u)", lapScheme}}}
    };
}

}

TEMPLATE_TEST_CASE("Distributed operators match serial on a non-orthogonal mesh", "", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    NeoN::mpi::Environment mpiEnviron;
    auto mesh = createSkewedMesh(exec);
    auto part = partition(mesh, mpiEnviron);
    REQUIRE(part.mesh.nProcFaces() > 0);

    // mixed flux directions on the processor faces in x and y
    const auto nInternalFaces = static_cast<localIdx>(mesh.nInternalFaces());
    const auto faceNormalsH = mesh.faceNormals().copyToHost();
    const auto bFaceNormalsH = mesh.boundaryMesh().faceNormals().copyToHost();
    auto faceNormal = [&](localIdx f) {
        return f < nInternalFaces ? faceNormalsH.view()[f]
                                  : bFaceNormalsH.view()[f - nInternalFaces];
    };
    auto phi = createSurfaceField(
        mesh,
        "phi",
        [&](localIdx f) { return (faceNormal(f) & Vec3(1.0, -0.6, 0.0)) + 0.1 * wave(3.1, f, 0.5); }
    );
    auto gamma =
        createSurfaceField(mesh, "gamma", [](localIdx f) { return 1 + 0.5 * wave(1.9, f, 0.1); });
    auto u = createVolumeField<TestType>(mesh);

    auto phiPart = partitionSurfaceField(phi, part, true);
    auto gammaPart = partitionSurfaceField(gamma, part, false);
    auto uPart = partitionField(u, part);

    SECTION("explicit div " + execName)
    {
        const auto scheme = GENERATE(
            TokenList({std::string("Gauss"), std::string("upwind")}),
            TokenList({std::string("Gauss"), std::string("linear")}),
            TokenList({std::string("Gauss"), std::string("linearUpwind")}),
            TokenList({std::string("Gauss"), std::string("limitedLinear"), scalar(1)})
        );
        if constexpr (std::is_same_v<TestType, Vec3>)
        {
            // limitedLinear is scalar only
            if (scheme.template get<std::string>(1) == "limitedLinear") return;
        }
        INFO("scheme " << scheme.template get<std::string>(1));
        auto serialOp = fvcc::DivOperator(dsl::Operator::Type::Explicit, phi, u, scheme);
        auto parallelOp = fvcc::DivOperator(dsl::Operator::Type::Explicit, phiPart, uPart, scheme);
        Vector<TestType> serial(exec, mesh.nCells(), zero<TestType>());
        Vector<TestType> parallel(exec, part.mesh.nCells(), zero<TestType>());
        serialOp.explicitOperation(serial);
        parallelOp.explicitOperation(parallel);
        checkCells(part, serial, parallel);
    }

    SECTION("explicit laplacian " + execName)
    {
        const auto scheme = GENERATE(
            TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")}),
            TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")}),
            TokenList(
                {std::string("Gauss"),
                 std::string("linear"),
                 std::string("limited"),
                 std::string("corrected"),
                 scalar(0.5)}
            )
        );
        INFO("scheme " << scheme.template get<std::string>(2));
        dsl::SpatialOperator serialOp = dsl::exp::laplacian(gamma, u);
        dsl::SpatialOperator parallelOp = dsl::exp::laplacian(gammaPart, uPart);
        serialOp.read(Input(scheme));
        parallelOp.read(Input(scheme));
        Vector<TestType> serial(exec, mesh.nCells(), zero<TestType>());
        Vector<TestType> parallel(exec, part.mesh.nCells(), zero<TestType>());
        serialOp.explicitOperation(serial);
        parallelOp.explicitOperation(parallel);
        checkCells(part, serial, parallel);
    }

    if constexpr (std::is_same_v<TestType, scalar>)
    {
        SECTION("explicit grad " + execName)
        {
            const bool cellLimited = GENERATE(false, true);
            INFO("cellLimited " << cellLimited);
            auto grad = [&](const fvcc::VolumeField<scalar>& field)
            {
                if (cellLimited)
                {
                    const Input scheme =
                        TokenList({std::string("Gauss"), std::string("linear"), scalar(1)});
                    return fvcc::CellLimitedGrad(exec, field.mesh(), scheme)
                        .grad(field, dsl::Coeff {});
                }
                return fvcc::GaussGreenGrad(exec, field.mesh()).grad(field);
            };
            checkCells(part, grad(u), grad(uPart));
        }

        SECTION("reconstruct " + execName)
        {
            checkCells(part, fvcc::reconstruct(phi), fvcc::reconstruct(phiPart));
        }

        SECTION("Courant number " + execName)
        {
            const auto [maxSerial, meanSerial] = fvcc::computeCoNum(phi, 0.1);
            const auto [maxParallel, meanParallel] = fvcc::computeCoNum(phiPart, 0.1);
            CHECK(maxParallel == Catch::Approx(maxSerial).epsilon(1e-12));
            CHECK(meanParallel == Catch::Approx(meanSerial).epsilon(1e-12));
        }
    }

    SECTION("implicit div and laplacian " + execName)
    {
        const auto divScheme = GENERATE(
            TokenList({std::string("Gauss"), std::string("upwind")}),
            TokenList({std::string("Gauss"), std::string("linear")}),
            TokenList({std::string("Gauss"), std::string("linearUpwind")}),
            TokenList({std::string("Gauss"), std::string("limitedLinear"), scalar(1)})
        );
        const auto lapScheme = GENERATE(
            TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")}),
            TokenList(
                {std::string("Gauss"),
                 std::string("linear"),
                 std::string("limited"),
                 std::string("corrected"),
                 scalar(0.5)}
            )
        );
        const bool fused = GENERATE(false, true);
        const bool cellBased = GENERATE(false, true);
        const auto divName = divScheme.template get<std::string>(1);
        if (fused && divName != "upwind" && divName != "linearUpwind") return;
        if constexpr (std::is_same_v<TestType, Vec3>)
        {
            if (divName == "limitedLinear") return;
        }
        INFO(
            "div " << divName << " laplacian " << lapScheme.template get<std::string>(2)
                   << (fused ? " fused" : " unfused") << (cellBased ? " cell based" : " face based")
        );

        auto assemble = [&](auto& phiF, auto& gammaF, auto& uF, const UnstructuredMesh& m)
        {
            auto expr = dsl::imp::div(phiF, uF) + dsl::imp::laplacian(gammaF, uF);
            if (fused)
            {
                expr = dsl::optimize(expr);
            }
            expr.read(schemes(divScheme, lapScheme));
            std::shared_ptr<la::MeshIterationStrategy> strategy =
                cellBased ? std::shared_ptr<la::MeshIterationStrategy>(
                    std::make_shared<la::CellBasedIterator>()
                )
                          : std::make_shared<la::FaceBasedIterator>();
            auto ls = la::createEmptyLinearSystem<scalar, TestType>(m, strategy);
            ls.keepFaceFluxCorrection(true);
            expr.template assemble<scalar>(1.0, 1.0, ls, m);
            return ls;
        };
        auto ls = assemble(phi, gamma, u, mesh);
        auto lsPart = assemble(phiPart, gammaPart, uPart, part.mesh);
        checkSystem(part, ls, lsPart);

        // the non-orthogonal flux correction, internal faces then processor faces
        if constexpr (std::is_same_v<TestType, scalar>)
        {
            REQUIRE(ls.faceFluxCorrection());
            REQUIRE(lsPart.faceFluxCorrection());
            const auto ffcH = ls.faceFluxCorrection()->copyToHost();
            const auto ffcPartH = lsPart.faceFluxCorrection()->copyToHost();
            const auto nInternal = part.internalFaces.size();
            REQUIRE(ffcPartH.size() == nInternal + part.procFaces.size());
            for (sizeType i = 0; i < nInternal + part.procFaces.size(); ++i)
            {
                const bool isProc = i >= nInternal;
                const auto f = isProc ? part.procFaces[i - nInternal] : part.internalFaces[i];
                const scalar sign = (isProc && !part.procIsOwner[i - nInternal]) ? -1 : 1;
                INFO("serial face " << f << (isProc ? " (processor)" : ""));
                CHECK(
                    ffcPartH.view()[static_cast<localIdx>(i)]
                    == Catch::Approx(sign * ffcH.view()[f]).margin(1e-10)
                );
            }
        }
    }

    // each row takes the multipliers of its own cell, on both sides of a processor face
    SECTION("implicit div and laplacian with cell-varying multipliers " + execName)
    {
        const bool fusedPart = GENERATE(false, true);
        const bool cellBasedPart = GENERATE(false, true);
        INFO((fusedPart ? "fused" : "unfused") << (cellBasedPart ? " cell based" : " face based"));

        auto multiplier = [&](const std::vector<localIdx>& cells, scalar shift)
        {
            std::vector<scalar> values;
            for (auto c : cells)
            {
                values.push_back(2 + wave(1.3, static_cast<scalar>(c), shift));
            }
            return Vector<scalar>(exec, values);
        };
        auto assemble = [&](auto& phiF,
                            auto& gammaF,
                            auto& uF,
                            const UnstructuredMesh& m,
                            const std::vector<localIdx>& cells,
                            bool fused,
                            bool cellBased)
        {
            const auto divCoeff = multiplier(cells, 0.2);
            const auto lapCoeff = multiplier(cells, 1.4);
            auto expr =
                divCoeff * dsl::imp::div(phiF, uF) + lapCoeff * dsl::imp::laplacian(gammaF, uF);
            if (fused)
            {
                expr = dsl::optimize(expr);
            }
            expr.read(schemes(
                TokenList({std::string("Gauss"), std::string("upwind")}),
                TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")})
            ));
            std::shared_ptr<la::MeshIterationStrategy> strategy =
                cellBased ? std::shared_ptr<la::MeshIterationStrategy>(
                    std::make_shared<la::CellBasedIterator>()
                )
                          : std::make_shared<la::FaceBasedIterator>();
            auto ls = la::createEmptyLinearSystem<scalar, TestType>(m, strategy);
            expr.template assemble<scalar>(1.0, 1.0, ls, m);
            return ls;
        };
        std::vector<localIdx> serialCells(static_cast<sizeType>(mesh.nCells()));
        std::iota(serialCells.begin(), serialCells.end(), 0);

        auto ls = assemble(phi, gamma, u, mesh, serialCells, false, false);
        auto lsPart =
            assemble(phiPart, gammaPart, uPart, part.mesh, part.cells, fusedPart, cellBasedPart);

        checkSystem(part, ls, lsPart);
    }

    // the matrix relaxation reads the owned rows of the field and takes the sign convention from
    // the diagonal summed over all ranks
    SECTION("relaxed implicit div and laplacian " + execName)
    {
        const auto fvSchemes = schemes(
            TokenList({std::string("Gauss"), std::string("upwind")}),
            TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")})
        );
        auto assemble = [&](auto& phiF, auto& gammaF, auto& uF, const UnstructuredMesh& m)
        {
            auto expr = dsl::imp::div(phiF, uF) - dsl::imp::laplacian(gammaF, uF);
            expr.read(fvSchemes);
            auto ls = la::createEmptyLinearSystem<scalar, TestType>(m);
            expr.template assemble<scalar>(1.0, 1.0, ls, m);
            dsl::applyMatrixRelaxation(ls, uF, 0.7);
            return ls;
        };
        auto ls = assemble(phi, gamma, u, mesh);
        auto lsPart = assemble(phiPart, gammaPart, uPart, part.mesh);
        checkSystem(part, ls, lsPart);
    }

    // the fused ddt + div + laplacian on the partition against the un-fused operators in serial
    SECTION("implicit fused ddt, div and laplacian " + execName)
    {
        const auto lapScheme = GENERATE(
            TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")}),
            TokenList(
                {std::string("Gauss"),
                 std::string("linear"),
                 std::string("limited"),
                 std::string("corrected"),
                 scalar(0.5)}
            )
        );
        const bool cellBased = GENERATE(false, true);
        INFO(
            "laplacian " << lapScheme.template get<std::string>(2)
                         << (cellBased ? " cell based" : " face based")
        );
        auto fvSchemes =
            schemes(TokenList({std::string("Gauss"), std::string("upwind")}), lapScheme);
        fvSchemes.insert("ddtSchemes", Dictionary {{"ddt(u)", std::string("BDF1")}});
        const scalar dt = 0.1;

        // ddt reads the old time, which only a field in a database has; the old values differ
        // from the current ones by one in every component
        Database db;
        auto withOldTime = [&](const fvcc::VolumeField<TestType>& field,
                               const std::string& name) -> fvcc::VolumeField<TestType>&
        {
            auto& fields = fvcc::VectorCollection::instance(db, name);
            auto& registered = fields.registerVector<fvcc::VolumeField<TestType>>(
                fvcc::CreateFromExistingVector<fvcc::VolumeField<TestType>> {
                    .name = "u",
                    .field = field,
                    .timeIndex = 1,
                    .iterationIndex = 0,
                    .subCycleIndex = 0
                }
            );
            fvcc::oldTime(registered) += one<TestType>();
            return registered;
        };
        auto& uReg = withOldTime(u, "serial");
        auto& uPartReg = withOldTime(uPart, "partition");

        auto emptySystem = [&](const UnstructuredMesh& m)
        {
            std::shared_ptr<la::MeshIterationStrategy> strategy =
                cellBased ? std::shared_ptr<la::MeshIterationStrategy>(
                    std::make_shared<la::CellBasedIterator>()
                )
                          : std::make_shared<la::FaceBasedIterator>();
            return la::createEmptyLinearSystem<TestType>(m, strategy);
        };

        auto ddtOp = dsl::imp::ddt(uReg);
        dsl::SpatialOperator<TestType> divOp = dsl::imp::div(phi, uReg);
        dsl::SpatialOperator<TestType> lapOp = -1.0 * dsl::imp::laplacian(gamma, uReg);
        ddtOp.read(fvSchemes);
        divOp.read(fvSchemes);
        lapOp.read(fvSchemes);
        auto ls = emptySystem(mesh);
        ddtOp.implicitOperation(ls, 0.0, dt);
        divOp.implicitOperation(ls);
        lapOp.implicitOperation(ls);

        dsl::SpatialOperator<TestType> divPart = dsl::imp::div(phiPart, uPartReg);
        dsl::SpatialOperator<TestType> lapPart = -1.0 * dsl::imp::laplacian(gammaPart, uPartReg);
        divPart.read(fvSchemes);
        lapPart.read(fvSchemes);
        dsl::TemporalOperator<TestType> fusedPart = fvcc::GaussGreenDdtDivLaplacian<TestType>(
            exec, divPart.getConfig(), lapPart.getConfig()
        );
        fusedPart.read(fvSchemes);
        auto lsPart = emptySystem(part.mesh);
        fusedPart.implicitOperation(lsPart, 0.0, dt);

        if constexpr (std::is_same_v<TestType, scalar>)
        {
            checkSystem(part, ls, lsPart);
        }
        else
        {
            // a Vec3 matrix holds the scalar coefficients times one<Vec3>, whose A x the scalar
            // case checks
            checkCells(part, ls.matrix().diag(), lsPart.matrix().diag());
            checkCells(part, ls.rhs(), lsPart.rhs());
        }
    }
}

/* Boundary condition whose update throws, as a Python closure can */
template<typename ValueType>
class ThrowingBoundary :
    public fvcc::VolumeBoundaryFactory<ValueType>::template Register<ThrowingBoundary<ValueType>>
{
    using Base =
        fvcc::VolumeBoundaryFactory<ValueType>::template Register<ThrowingBoundary<ValueType>>;

public:

    using Base::correctBoundaryCondition;

    ThrowingBoundary(const UnstructuredMesh& mesh, const Dictionary& dict, localIdx patchID)
        : Base(mesh, dict, patchID, {.assignable = true, .fixesValue = false})
    {}

    void correctBoundaryCondition(Field<ValueType>&) final
    {
        throw std::runtime_error("patch update failed");
    }

    static std::string name() { return "throwing"; }

    std::string getName() const override { return name(); }

    static std::string doc() { return "throws"; }

    static std::string schema() { return "none"; }

    std::unique_ptr<fvcc::VolumeBoundaryFactory<ValueType>> clone() const final
    {
        return std::make_unique<ThrowingBoundary>(*this);
    }
};

template class ThrowingBoundary<scalar>;
template class ThrowingBoundary<Vec3>;

TEMPLATE_TEST_CASE("Ghost cells hold the owned values of the neighbour ranks", "", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    NeoN::mpi::Environment mpiEnviron;
    auto mesh = createSkewedMesh(exec);
    auto part = partition(mesh, mpiEnviron);
    auto u = createVolumeField<TestType>(mesh);
    auto uPart = partitionField(u, part);
    const auto nCells = static_cast<localIdx>(part.mesh.nCells());
    const auto nGhost = static_cast<localIdx>(part.mesh.nGhostCells());

    SECTION("layout " + execName)
    {
        REQUIRE(u.nGhost() == 0);
        REQUIRE(u.internalVector().size() == mesh.nCells());
        REQUIRE(nGhost == static_cast<localIdx>(part.procFaces.size()));
        REQUIRE(nGhost > 0);
        REQUIRE(uPart.nOwned() == nCells);
        REQUIRE(uPart.nGhost() == nGhost);
        REQUIRE(uPart.internalVector().size() == static_cast<sizeType>(nCells + nGhost));

        // a new field's ghost cells are zero until the first exchange
        fvcc::VolumeField<TestType> fresh(
            exec,
            "fresh",
            part.mesh,
            fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(part.mesh)
        );
        const auto freshH = fresh.internalVector().copyToHost();
        for (localIdx g = 0; g < nGhost; ++g)
        {
            CHECK(freshH.view()[nCells + g] == zero<TestType>());
        }
    }

    SECTION("ghost values by global cell id " + execName)
    {
        auto checkGhosts = [&]()
        {
            const auto uH = u.internalVector().copyToHost();
            const auto partH = uPart.internalVector().copyToHost();
            const auto bH = uPart.boundaryData().value().copyToHost();
            // the boundary holds the physical faces only, the ghost cells are the only copy
            REQUIRE(bH.size() == part.mesh.nBoundaryFaces());
            for (localIdx g = 0; g < nGhost; ++g)
            {
                const auto serialCell = part.procNeiCells[static_cast<sizeType>(g)];
                INFO("ghost " << g << " serial cell " << serialCell);
                CHECK(partH.view()[nCells + g] == uH.view()[serialCell]);
            }
        };
        checkGhosts();

        // the owned values change and the ghost cells are invalid, only an exchange restores them
        u.internalVector() *= scalar(2);
        uPart.internalVector() *= scalar(2);
        fill(uPart.internalVector(), zero<TestType>(), {nCells, nCells + nGhost});
        uPart.correctBoundaryConditions();
        checkGhosts();
    }

    SECTION("an exception of a patch update leaves the ghost cells received " + execName)
    {
        std::vector<fvcc::VolumeBoundary<TestType>> boundaries;
        for (localIdx patchi = 0; patchi < part.mesh.nBoundaries(); ++patchi)
        {
            const Dictionary dict({{"type", std::string("throwing")}});
            boundaries.emplace_back(part.mesh, dict, patchi);
        }
        REQUIRE(!boundaries.empty());
        fvcc::VolumeField<TestType> field(exec, "field", part.mesh, boundaries);
        field.internalVector() = uPart.internalVector();
        fill(field.internalVector(), zero<TestType>(), {nCells, nCells + nGhost});

        REQUIRE_THROWS_AS(field.correctBoundaryConditions(), std::runtime_error);

        CHECK(equal(field.internalVector(), uPart.internalVector()));
    }

    SECTION("exchanges the ghost cells only " + execName)
    {
        uPart.internalVector() *= scalar(2);
        fill(uPart.boundaryData().value(), 7 * one<TestType>());
        fill(uPart.internalVector(), zero<TestType>(), {nCells, nCells + nGhost});
        auto cells = uPart.internalVector();

        uPart.exchangeGhostCells();
        exchangeGhostCells(part.mesh, cells);

        const auto uH = u.internalVector().copyToHost();
        const auto partH = uPart.internalVector().copyToHost();
        for (localIdx g = 0; g < nGhost; ++g)
        {
            const auto serialCell = part.procNeiCells[static_cast<sizeType>(g)];
            CHECK(partH.view()[nCells + g] == scalar(2) * uH.view()[serialCell]);
        }
        CHECK(equal(cells, uPart.internalVector()));
        auto boundary = uPart.boundaryData().value();
        CHECK(equal(boundary, 7 * one<TestType>()));
    }

    SECTION("the neighbour holds the same processor faces " + execName)
    {
        // each side numbers its faces itself, the value says which serial face it is
        std::vector<TestType> faceValues;
        std::vector<TestType> expected;
        for (sizeType pf = 0; pf < part.procFaces.size(); ++pf)
        {
            const auto face = static_cast<scalar>(part.procFaces[pf]);
            const scalar side = part.procIsOwner[pf] ? 1 : -1;
            faceValues.push_back(side * sample<TestType>(face));
            expected.push_back(-side * sample<TestType>(face));
        }
        const Vector<TestType> local(exec, faceValues);

        const auto received = neighbourFaceValues(part.mesh, local.view());

        REQUIRE_THAT(received, Equals(expected, EqualInt()));
    }

    // reductions run over the owned cells, the ghost cells are owned by another rank
    SECTION("owned reductions match serial " + execName)
    {
        auto sumOf = [](const Vector<TestType>& values, auto toScalar)
        {
            const auto valuesH = values.copyToHost();
            scalar sum = 0;
            for (localIdx c = 0; c < static_cast<localIdx>(valuesH.size()); ++c)
            {
                sum += toScalar(valuesH.view()[c]);
            }
            return sum;
        };
        auto component = [](const TestType& v)
        {
            if constexpr (std::is_same_v<TestType, scalar>)
            {
                return v;
            }
            else
            {
                return v[0] + v[1] + v[2];
            }
        };
        auto magSqr = [](const TestType& v) { return mag(v) * mag(v); };

        const auto owned = take(uPart.internalVector(), {0, uPart.nOwned()});
        scalar sum = sumOf(owned, component);
        scalar sumSqr = sumOf(owned, magSqr);
        mpi::reduce(part.mesh, sum, mpi::ReduceOp::Sum);
        mpi::reduce(part.mesh, sumSqr, mpi::ReduceOp::Sum);
        CHECK(sum == Catch::Approx(sumOf(u.internalVector(), component)).epsilon(1e-12));
        CHECK(
            std::sqrt(sumSqr)
            == Catch::Approx(std::sqrt(sumOf(u.internalVector(), magSqr))).epsilon(1e-12)
        );

        // every rank holds the whole serial mesh, nothing to reduce
        scalar serialSum = sum;
        mpi::reduce(mesh, serialSum, mpi::ReduceOp::Sum);
        CHECK(serialSum == sum);

        // the whole internal vector counts the ghost cells a second time
        scalar sumSqrAll = sumOf(uPart.internalVector(), magSqr);
        mpi::reduce(part.mesh, sumSqrAll, mpi::ReduceOp::Sum);
        CHECK(sumSqrAll > sumSqr * (1 + 1e-6));
    }
}

}
