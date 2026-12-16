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
    const auto& procPatches = mesh.procPatches();
    const auto nInternalFaces = static_cast<localIdx>(mesh.nInternalFaces());
    const auto nProcFaces = procPatches.nFaces();
    const std::vector<int> ranks(procPatches.neighbourRank.begin(), procPatches.neighbourRank.end());

    const auto ownersH = mesh.faceOwners().copyToHost();
    std::vector<localIdx> sendIdx(static_cast<sizeType>(nProcFaces));
    for (localIdx i = 0; i < nProcFaces; ++i)
    {
        sendIdx[static_cast<sizeType>(i)] =
            sendCells ? static_cast<localIdx>(ownersH.view()[nInternalFaces + i]) : i;
    }
    return {
        ranks, procPatches.offset, Vector<localIdx>(mesh.exec(), sendIdx), procPatches.offset
    };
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
