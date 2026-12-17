// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/database/database.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/domain.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/boundaryContext.hpp"
#include "NeoN/core/database/fieldDatabase.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

#include <vector>

namespace NeoN::finiteVolume::cellCentred
{

/**
 * @class VolumeField
 * @brief Represents a volume field in a finite volume method.
 *
 * The VolumeField class is a template class that represents a cell-centered field in a finite
 * volume method. It inherits from the DomainMixin class and provides methods for correcting
 * boundary conditions.
 *
 * Its internal vector holds the mesh's owned cells followed by its ghost cells,
 * nCells() + nGhostCells() entries; correctBoundaryConditions() fills the ghost cells. A
 * constructor given an internal vector of nCells() entries appends the ghost cells.
 *
 * @tparam ValueType The value type of the field.
 */
template<typename ValueType>
class VolumeField : public DomainMixin<ValueType>, public FieldDatabaseMixin
{

public:

    using VectorValueType = ValueType;


    /**
     * @brief Constructor for a uninitialized VolumeField
     *
     * @param exec The executor
     * @param fieldName The name of the field
     * @param mesh The underlying mesh
     * @param boundaryConditions a vector of boundary conditions
     */
    VolumeField(
        const Executor& exec,
        std::string fieldName,
        const UnstructuredMesh& mesh,
        const std::vector<VolumeBoundary<ValueType>>& boundaryConditions
    );


    /**
     * @brief Constructor for a VolumeField with a given internal field
     *
     * @param exec The executor
     * @param name The name of the field
     * @param mesh The underlying mesh
     * @param internalVector the underlying internal field
     * @param boundaryConditions a vector of boundary conditions
     */
    VolumeField(
        const Executor& exec,
        std::string name,
        const UnstructuredMesh& mesh,
        const Vector<ValueType>& internalVector,
        const std::vector<VolumeBoundary<ValueType>>& boundaryConditions
    );

    /**
     * @brief Constructor for a VolumeField with a given internal and boundary field
     *
     * @param name The name of the field
     * @param mesh The underlying mesh
     * @param internalVector the underlying internal field
     * @param boundaryVectors the underlying boundary data fields
     * @param boundaryConditions a vector of boundary conditions
     */
    VolumeField(
        const Executor& exec,
        std::string name,
        const UnstructuredMesh& mesh,
        const Vector<ValueType>& internalVector,
        const BoundaryData<ValueType>& boundaryVectors,
        const std::vector<VolumeBoundary<ValueType>>& boundaryConditions
    );

    /**
     * @brief Constructor for a VolumeField with a given internal field and database
     *
     * @param exec The executor
     * @param fieldName The name of the field
     * @param mesh The underlying mesh
     * @param internalVector the underlying internal field
     * @param boundaryConditions a vector of boundary conditions
     * @param db The database
     * @param dbKey The key of the field in the database
     * @param collectionName The name of the field collection in the database
     */
    VolumeField(
        const Executor& exec,
        std::string fieldName,
        const UnstructuredMesh& mesh,
        Field<ValueType> domainVector,
        const std::vector<VolumeBoundary<ValueType>>& boundaryConditions,
        Database& db,
        std::string dbKey,
        std::string collectionName
    );

    VolumeField(const VolumeField& other);

    /**
     * @brief Move constructor. Without it, moving a VolumeField would copy its data, since the
     * user-declared copy constructor suppresses the implicit move constructor.
     */
    VolumeField(VolumeField&& other);

    VolumeField<ValueType>& operator-=(const ValueType rhs);

    VolumeField<ValueType>& operator+=(const ValueType rhs);

    /**
     * @brief Corrects the boundary conditions of the volume field and fills its ghost cells.
     *
     * This function applies the correctBoundaryConditions() method to each boundary condition in
     * the field and exchanges the ghost cells with the neighbour ranks.
     */
    void correctBoundaryConditions();

    void correctBoundaryConditions(const BoundaryContext& ctx);

    /**
     * @brief Fills the ghost cells with the owned values of the neighbour ranks, leaving the
     * physical boundary values as they are.
     *
     * For a field whose owned values changed but whose patch values must not be re-evaluated,
     * e.g. a bounded field keeps its clipped patch values.
     */
    void exchangeGhostCells();

    std::vector<VolumeBoundary<ValueType>> boundaryConditions() const
    {
        return boundaryConditions_;
    }

private:

    /** @brief start the exchange of the ghost cells, waitAll() of the boundary data completes it */
    void startHaloExchange();

    /** @brief size the internal vector to the owned plus the ghost cells of the mesh */
    void addGhosts()
    {
        this->field_.setGhosts(
            static_cast<localIdx>(this->mesh_.nCells()),
            static_cast<localIdx>(this->mesh_.nGhostCells())
        );
    }

    std::vector<VolumeBoundary<ValueType>> boundaryConditions_; // The vector of boundary conditions
    std::optional<Database*> db_; // The optional pointer to the database

    // Whether the one-time boundary set() pass has run for this field instance. Reset to false
    // for copies (default member init below) so a copied field re-runs set() on its first
    // correctBoundaryConditions() call.
    bool boundaryConditionsSet_ {false};
};

// Deliberately not called ``detail``: an inner ``detail`` here would shadow
// ``NeoN::detail`` for every unqualified lookup inside this namespace, which
// breaks divOperator/laplacianOperator's ``detail::RefHolder``.
namespace volumeFieldDetail
{

/** @brief in-place element-wise cross product, target = target ^ other */
void crossInto(const Executor& exec, Vector<Vec3>& target, const Vector<Vec3>& other);

} // namespace volumeFieldDetail

/**
 * @brief Element-wise cross product of two Vec3 volume fields.
 *
 * Applied to the internal vector and to the boundary values alike, so the result
 * is usable wherever the operands were — matching the scalar SurfaceField
 * operators. Right-handed: ``cross(a, b)[i] == a[i] ^ b[i]``.
 */
inline VolumeField<Vec3> cross(const VolumeField<Vec3>& lhs, const VolumeField<Vec3>& rhs)
{
    VolumeField<Vec3> result(lhs);
    volumeFieldDetail::crossInto(result.exec(), result.internalVector(), rhs.internalVector());
    volumeFieldDetail::crossInto(
        result.exec(), result.boundaryData().value(), rhs.boundaryData().value()
    );
    result.boundaryData().markGhostsExchanged(
        lhs.boundaryData().ghostsExchanged() && rhs.boundaryData().ghostsExchanged()
    );
    return result;
}

} // namespace NeoN
