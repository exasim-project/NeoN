// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/core/macros.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/database/fieldDatabase.hpp"
#include "NeoN/core/primitives/symmTensor.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/fields/field.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/domain.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/haloMap.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{
class Database;
namespace finiteVolume
{
namespace cellCentred
{
class BoundaryContext;
} // namespace cellCentred
} // namespace finiteVolume
template<typename ValueType>
class Vector;
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{


template<typename ValueType>
VolumeField<ValueType>::VolumeField(
    const Executor& exec,
    std::string nameIn,
    const UnstructuredMesh& mesh,
    const std::vector<VolumeBoundary<ValueType>>& boundaryConditions
)
    : DomainMixin<ValueType>(
        exec, nameIn, mesh, Field<ValueType>(exec, mesh.nCells(), mesh.boundaryMesh().offset())
    ),
      FieldDatabaseMixin(), boundaryConditions_(boundaryConditions)
{
    addGhosts();
}

template<typename ValueType>
VolumeField<ValueType>::VolumeField(
    const Executor& exec,
    std::string nameIn,
    const UnstructuredMesh& mesh,
    const Vector<ValueType>& internalVector,
    const std::vector<VolumeBoundary<ValueType>>& boundaryConditions
)
    : DomainMixin<ValueType>(
        exec, nameIn, mesh, Field<ValueType>(exec, internalVector, mesh.boundaryMesh().offset())
    ),
      FieldDatabaseMixin(), boundaryConditions_(boundaryConditions)
{
    addGhosts();
}

template<typename ValueType>
VolumeField<ValueType>::VolumeField(
    const Executor& exec,
    std::string nameIn,
    const UnstructuredMesh& mesh,
    const Vector<ValueType>& internalVector,
    const BoundaryData<ValueType>& boundaryVectors,
    const std::vector<VolumeBoundary<ValueType>>& boundaryConditions
)
    : DomainMixin<ValueType>(exec, nameIn, mesh, internalVector, boundaryVectors),
      FieldDatabaseMixin(), boundaryConditions_(boundaryConditions)
{
    addGhosts();
}


template<typename ValueType>
VolumeField<ValueType>::VolumeField(
    const Executor& exec,
    std::string fieldName,
    const UnstructuredMesh& mesh,
    Field<ValueType> domainVector,
    const std::vector<VolumeBoundary<ValueType>>& boundaryConditions,
    Database& db,
    std::string dbKey,
    std::string collectionName
)
    : DomainMixin<ValueType>(exec, fieldName, mesh, std::move(domainVector)),
      FieldDatabaseMixin(db, std::move(dbKey), std::move(collectionName)),
      boundaryConditions_(boundaryConditions)
{
    addGhosts();
}

template<typename ValueType>
VolumeField<ValueType>::VolumeField(const VolumeField& other)
    : DomainMixin<ValueType>(other), FieldDatabaseMixin(other),
      boundaryConditions_(other.boundaryConditions_)
{}

template<typename ValueType>
VolumeField<ValueType>::VolumeField(VolumeField&& other)
    : DomainMixin<ValueType>(std::move(other)), FieldDatabaseMixin(std::move(other)),
      boundaryConditions_(std::move(other.boundaryConditions_))
{}

template<typename ValueType>
VolumeField<ValueType>& VolumeField<ValueType>::operator+=(const ValueType rhs)
{
    add(this->internalVector(), rhs);
    correctBoundaryConditions();
    return *this;
}

template<typename ValueType>
VolumeField<ValueType>& VolumeField<ValueType>::operator-=(const ValueType rhs)
{
    sub(this->internalVector(), rhs);
    correctBoundaryConditions();
    return *this;
}

template<typename ValueType>
void VolumeField<ValueType>::startHaloExchange()
{
#ifdef NF_WITH_MPI_SUPPORT
    if (!this->mesh_.isDistributed()) return;
    NF_ASSERT(
        this->field_.nOwned() == static_cast<localIdx>(this->mesh_.nCells())
            && this->field_.nGhost() == static_cast<localIdx>(this->mesh_.nGhostCells()),
        "the field does not hold the owned and ghost cells of its mesh"
    );
    this->field_.boundaryData().startHaloExchange(
        cellHaloMap(this->mesh_), this->field_.internalVector().view(), this->field_.ghostView()
    );
#endif
}

template<typename ValueType>
void VolumeField<ValueType>::correctBoundaryConditions()
{
    // One-time set() pass: initialise patch data that is constant for the lifetime of the field.
    // Runs once per field instance.
    if (!boundaryConditionsSet_)
    {
        for (auto& boundaryCondition : boundaryConditions_)
        {
            boundaryCondition.set(this->field_);
        }
        boundaryConditionsSet_ = true;
    }

    // Per-iteration update(): the halo exchange of the ghost cells overlaps with the physical
    // boundary conditions, which read the owned cells only.
    startHaloExchange();
    for (auto& boundaryCondition : boundaryConditions_)
    {
        boundaryCondition.update(this->field_);
    }
    this->field_.boundaryData().waitAll();
}

template<typename ValueType>
void VolumeField<ValueType>::exchangeGhostCells()
{
    startHaloExchange();
    this->field_.boundaryData().waitAll();
}

template<typename ValueType>
void VolumeField<ValueType>::correctBoundaryConditions(const BoundaryContext& ctx)
{
    startHaloExchange();
    for (auto& boundaryCondition : boundaryConditions_)
    {
        boundaryCondition.correctBoundaryCondition(this->field_, ctx);
    }
    this->field_.boundaryData().waitAll();
}

#define NN_DECLARE_FIELD(TYPENAME) template class VolumeField<TYPENAME>

NN_FOR_ALL_VALUE_TYPES(NN_DECLARE_FIELD);

}

namespace NeoN::finiteVolume::cellCentred::volumeFieldDetail
{

// crossInto lives in a source file rather than the header because NEON_LAMBDA must not be used in
// headers, see the note at its definition in parallelAlgorithms.hpp.

void crossInto(const Executor& exec, Vector<Vec3>& target, const Vector<Vec3>& other)
{
    auto out = target.view();
    auto rhs = other.view();
    parallelFor(
        exec,
        {0, out.size()},
        NEON_LAMBDA(const localIdx i) { out[i] = out[i] ^ rhs[i]; },
        "vec3FieldCross"
    );
}

} // namespace NeoN::finiteVolume::cellCentred::volumeFieldDetail
