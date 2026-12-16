// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>
#include <string>
#include <vector>

#include "NeoN/mesh/unstructured/haloMap.hpp"

namespace NeoN
{

HaloMap procFaceHaloMap(const UnstructuredMesh& mesh, const bool sendCells)
{
    const auto& bMesh = mesh.boundaryMesh();
    const auto& offset = bMesh.offset();
    const auto nPatches = static_cast<localIdx>(bMesh.nBoundaries());
    const auto nProcPatches = static_cast<localIdx>(bMesh.nProcBoundaryPatches());
    const auto nBoundaryFaces = static_cast<localIdx>(mesh.nBoundaryFaces());
    const auto nProcFaces = static_cast<localIdx>(mesh.nProcBoundaryFaces());

    std::vector<int> ranks;
    std::vector<localIdx> offsets {0};
    for (localIdx patchi = nPatches - nProcPatches; patchi < nPatches; ++patchi)
    {
        const auto patch = static_cast<sizeType>(patchi);
        ranks.push_back(static_cast<int>(bMesh.neighbourRank(patchi - (nPatches - nProcPatches))));
        offsets.push_back(offset[patch + 1] - nBoundaryFaces);
    }

    const auto ownersH = bMesh.faceOwners().copyToHost();
    std::vector<localIdx> sendIdx(static_cast<sizeType>(nProcFaces));
    for (localIdx i = 0; i < nProcFaces; ++i)
    {
        sendIdx[static_cast<sizeType>(i)] =
            sendCells ? static_cast<localIdx>(ownersH.view()[nBoundaryFaces + i]) : i;
    }
    return {ranks, offsets, Vector<localIdx>(mesh.exec(), sendIdx), offsets};
}

namespace
{
const HaloMap& cachedHaloMap(const UnstructuredMesh& mesh, const bool sendCells)
{
    auto& db = mesh.stencilDB();
    const std::string key = sendCells ? "cellHaloMap" : "faceHaloMap";
    if (!db.contains(key))
    {
        db.insert(key, std::make_shared<HaloMap>(procFaceHaloMap(mesh, sendCells)));
    }
    return *db.get<std::shared_ptr<HaloMap>>(key);
}
}

const HaloMap& cellHaloMap(const UnstructuredMesh& mesh) { return cachedHaloMap(mesh, true); }

const HaloMap& faceHaloMap(const UnstructuredMesh& mesh) { return cachedHaloMap(mesh, false); }

} // namespace NeoN
