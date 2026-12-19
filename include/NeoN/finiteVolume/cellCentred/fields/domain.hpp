// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/fields/field.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/fields/boundaryData.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/**
 * @class DomainMixin
 * @brief This class represents a mixin for a geometric field.
 *
 * The DomainMixin class provides a set of common operations and accessors for a geometric
 * field. It is designed to be used as a mixin in other classes that require geometric field
 * functionality.
 *
 * @tparam ValueType The value type of the field.
 */
template<typename ValueType>
class DomainMixin
{
public:


    typedef ValueType ElementType;

    /**
     * @brief Constructor for DomainMixin.
     *
     * @param exec The executor object.
     * @param fieldName The name of the field.
     * @param mesh The unstructured mesh object.
     * @param field The domain field object. Taken by value and moved in, so a temporary
     * (e.g. a freshly allocated Field) is not deep-copied.
     */
    DomainMixin(
        const Executor& exec,
        std::string fieldName,
        const UnstructuredMesh& mesh,
        Field<ValueType> field
    )
        : name(std::move(fieldName)), exec_(exec), mesh_(mesh), field_(std::move(field))
    {}

    /**
     * @brief Constructor for DomainMixin.
     *
     * @param exec The executor object.
     * @param fieldName The name of the corresponding field.
     * @param mesh The unstructured mesh object.
     * @param internalVector The internal field object.
     * @param boundaryVectors The boundary field object.
     */
    DomainMixin(
        const Executor& exec,
        std::string fieldName,
        const UnstructuredMesh& mesh,
        const Vector<ValueType>& internalVector,
        const BoundaryData<ValueType>& boundaryVectors
    )
        : name(fieldName), exec_(exec), mesh_(mesh), field_({exec, internalVector, boundaryVectors})
    {
        if (mesh.nCells() != internalVector.size()
            && mesh.nCells() + mesh.nGhostCells() != internalVector.size())
        {
            NF_ERROR_EXIT("Inconsistent size of mesh and internal field detected");
        }
    }

    /**
     * @brief Returns a const reference to the internal field.
     *
     * @return The const reference to the internal field.
     */
    const Vector<ValueType>& internalVector() const { return field_.internalVector(); }

    /**
     * @brief Returns a reference to the internal field.
     *
     * @return The reference to the internal field.
     * @note whoever writes the owned cells through it, or through ownedView(), calls
     * markGhostsStale(); a read does not, so this function cannot do it
     */
    Vector<ValueType>& internalVector() { return field_.internalVector(); }

    /** @brief the owned cells changed: clear ghostsExchanged() until the next halo exchange */
    void markGhostsStale() { field_.boundaryData().markGhostsExchanged(false); }

    /**
     * @brief Returns the size of the internal field, including the ghost cells
     *
     * @return The size of the internal field
     */
    sizeType size() const { return field_.internalVector().size(); }

    /** @copydoc Field::nGhost() */
    localIdx nGhost() const { return field_.nGhost(); }

    /** @copydoc Field::nOwned() */
    localIdx nOwned() const { return field_.nOwned(); }

    /** @copydoc Field::ownedView() */
    View<const ValueType> ownedView() const { return field_.ownedView(); }

    /** @copydoc Field::ownedView() */
    View<ValueType> ownedView() { return field_.ownedView(); }

    /** @copydoc Field::ghostView() */
    View<const ValueType> ghostView() const { return field_.ghostView(); }

    /** @copydoc Field::ghostView() */
    View<ValueType> ghostView() { return field_.ghostView(); }

    /**
     * @brief Returns a const reference to the boundary field.
     *
     * @return The const reference to the boundary field.
     */
    const BoundaryData<ValueType>& boundaryData() const { return field_.boundaryData(); }

    /**
     * @brief Returns a reference to the boundary field.
     *
     * @return The reference to the boundary field.
     */
    BoundaryData<ValueType>& boundaryData() { return field_.boundaryData(); }

    /**
     * @brief Returns a const reference to the executor object.
     *
     * @return The const reference to the executor object.
     */
    const Executor& exec() const { return exec_; }

    /**
     * @brief Returns a const reference to the unstructured mesh object.
     *
     * @return The const reference to the unstructured mesh object.
     */
    const UnstructuredMesh& mesh() const { return mesh_; }

    std::string name; // The name of the field

protected:

    Executor exec_;                // The executor object
    const UnstructuredMesh& mesh_; // The unstructured mesh object
    Field<ValueType> field_;       // The domain field object
};

} // namespace NeoN
