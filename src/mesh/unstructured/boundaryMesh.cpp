// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <utility>
#include <vector>

#include "NeoN/core/error.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorTypeDefs.hpp"
#include "NeoN/core/view.hpp"


namespace NeoN
{

void BoundaryMesh::validate() const
{
    const auto nFaces = faceOwners_.size();
    NF_ASSERT_THROW(
        faceCenters_.size() == nFaces && ownerCellCenters_.size() == nFaces
            && faceNormals_.size() == nFaces && faceAreas_.size() == nFaces
            && faceUnitNormals_.size() == nFaces && delta_.size() == nFaces
            && weights_.size() == nFaces && deltaCoeffs_.size() == nFaces,
        "BoundaryMesh: all per-face fields need " << nFaces << " entries"
    );
    NF_ASSERT_THROW(
        !offset_.empty() && offset_.front() == 0 && std::cmp_equal(offset_.back(), nFaces)
            && std::is_sorted(offset_.begin(), offset_.end()),
        "BoundaryMesh: offset has to rise from 0 to the number of faces " << nFaces
    );
}

BoundaryMesh::BoundaryMesh(
    const Executor& exec,
    labelVector faceOwners,
    vectorVector faceCenters,
    vectorVector ownerCellCenters,
    vectorVector faceNormals,
    scalarVector faceAreas,
    vectorVector faceUnitNormals,
    vectorVector delta,
    scalarVector weights,
    scalarVector deltaCoeffs,
    std::vector<localIdx> offset
)
    : exec_(exec), faceOwners_(faceOwners), faceCenters_(faceCenters),
      ownerCellCenters_(ownerCellCenters), faceNormals_(faceNormals), faceAreas_(faceAreas),
      faceUnitNormals_(faceUnitNormals), delta_(delta), weights_(weights),
      deltaCoeffs_(deltaCoeffs), offset_(offset)
{
    validate();
};

// Accessor methods
const labelVector& BoundaryMesh::faceOwners() const { return faceOwners_; }


template<typename ValueType>
View<const ValueType>
extractSubView(const Vector<ValueType>& vec, const std::vector<localIdx>& offs, localIdx i)
{
    // TODO make offset a Vector<localIdx> instead of std::vector
    auto j = static_cast<sizeType>(i);
    return vec.view({offs[j], offs[j + 1]});
}


View<const label> BoundaryMesh::faceOwners(const localIdx i) const
{
    return extractSubView(faceOwners_, offset_, i);
}

const vectorVector& BoundaryMesh::faceCenters() const { return faceCenters_; }

View<const Vec3> BoundaryMesh::faceCenters(const localIdx i) const
{
    return extractSubView(faceCenters_, offset_, i);
}

const vectorVector& BoundaryMesh::ownerCellCenters() const { return ownerCellCenters_; }

View<const Vec3> BoundaryMesh::ownerCellCenters(const localIdx i) const
{
    return extractSubView(ownerCellCenters_, offset_, i);
}

const vectorVector& BoundaryMesh::faceNormals() const { return faceNormals_; }

View<const Vec3> BoundaryMesh::faceNormals(const localIdx i) const
{
    return extractSubView(faceNormals_, offset_, i);
}

const scalarVector& BoundaryMesh::faceAreas() const { return faceAreas_; }

View<const scalar> BoundaryMesh::faceAreas(const localIdx i) const
{
    return extractSubView(faceAreas_, offset_, i);
}

const vectorVector& BoundaryMesh::faceUnitNormals() const { return faceUnitNormals_; }

View<const Vec3> BoundaryMesh::faceUnitNormals(const localIdx i) const
{
    return extractSubView(faceUnitNormals_, offset_, i);
}

const vectorVector& BoundaryMesh::delta() const { return delta_; }

View<const Vec3> BoundaryMesh::delta(const localIdx i) const
{
    return extractSubView(delta_, offset_, i);
}

const scalarVector& BoundaryMesh::weights() const { return weights_; }

View<const scalar> BoundaryMesh::weights(const localIdx i) const
{
    return extractSubView(weights_, offset_, i);
}

const scalarVector& BoundaryMesh::deltaCoeffs() const { return deltaCoeffs_; }

View<const scalar> BoundaryMesh::deltaCoeffs(const localIdx i) const
{
    return extractSubView(deltaCoeffs_, offset_, i);
}

const std::vector<localIdx>& BoundaryMesh::offset() const { return offset_; }


} // namespace NeoN
