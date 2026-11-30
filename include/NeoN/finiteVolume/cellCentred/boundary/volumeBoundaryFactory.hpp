// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <stdexcept>

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/runtimeSelectionFactory.hpp"
#include "NeoN/fields/field.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/boundaryPatchMixin.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
class VolumeField;

class BoundaryContext;

/* collects attributes of a boundary for simple queries
 *
 */
struct BoundaryAttributes
{
    bool assignable; ///< whether values can be assigned to the boundary patch
    bool fixesValue; ///< whether the bc enforces a fixed field value (Dirichlet), not a
                     ///< gradient/Neumann condition NOTE this is somewhat redundant to
                     ///< valueFraction of boundaryData
    bool transformImplicit = false; ///< whether this is a direction-dependent (transform) BC
                                    ///< — e.g. slip/symmetry in implicit mode — whose normal
                                    ///< damping must be applied as a per-component diagonal
                                    ///< correction at solve time rather than via the RHS.
                                    ///< Defaults to false so all existing BCs are unaffected.
};

template<typename ValueType>
class VolumeBoundaryFactory :
    public NeoN::RuntimeSelectionFactory<
        VolumeBoundaryFactory<ValueType>,
        Parameters<const UnstructuredMesh&, const Dictionary&, localIdx>>,
    public BoundaryPatchMixin
{
public:

    static std::string name() { return "VolumeBoundaryFactory"; }

    VolumeBoundaryFactory(
        const UnstructuredMesh& mesh,
        [[maybe_unused]] const Dictionary& dict,
        localIdx patchID,
        BoundaryAttributes attributes
    )
        : BoundaryPatchMixin(mesh, patchID), attributes_(attributes) {};

    virtual ~VolumeBoundaryFactory() = default;

    virtual void correctBoundaryCondition(Field<ValueType>& domainVector) = 0;

    virtual void correctBoundaryCondition(Field<ValueType>& domainVector, const BoundaryContext&)
    {
        correctBoundaryCondition(domainVector);
    }

    /**
     * @brief One-time patch initialisation, applied once per field before the first update().
     *
     * For patch data that is fixed for the lifetime of the field (e.g. constant mixed-BC
     * coefficients). The default is a no-op; BCs that have nothing constant to set leave it
     * untouched and do all their work in update().
     */
    virtual void set([[maybe_unused]] Field<ValueType>& domainVector) {}

    /**
     * @brief Per-iteration boundary update, applied on every correctBoundaryConditions() call.
     *
     * The default forwards to correctBoundaryCondition(), so a BC that does not implement the
     * set()/update() split keeps its previous behaviour (full correction every iteration).
     * BCs that split move only the per-iteration work here and the one-time work into set().
     */
    virtual void update(Field<ValueType>& domainVector) { correctBoundaryCondition(domainVector); }

    /**
     * @brief Replace the per-face values of a boundary condition that prescribes the value
     * (a time-dependent inflow profile evaluated outside NeoN). The values take effect at the
     * next correctBoundaryConditions(). Only boundary conditions that hold per-face values
     * implement it.
     */
    virtual void setPatchValues([[maybe_unused]] const Vector<ValueType>& values)
    {
        throw std::runtime_error(
            "setPatchValues: the boundary condition " + getName() + " holds no per-face values"
        );
    }

    virtual std::unique_ptr<VolumeBoundaryFactory> clone() const = 0;

    virtual std::string getName() const = 0;

    BoundaryAttributes attributes() const { return attributes_; }

protected:

    BoundaryAttributes attributes_; ///< The attributes of the patch
};


/**
 * @brief Represents a volume boundary field for a cell-centered finite volume method.
 *
 * @tparam ValueType The data type of the field.
 */
template<typename ValueType>
class VolumeBoundary : public BoundaryPatchMixin
{
public:

    VolumeBoundary(const UnstructuredMesh& mesh, const Dictionary& dict, localIdx patchID)
        : BoundaryPatchMixin(mesh, checkedPatchID(mesh, patchID)),
          boundaryCorrectionStrategy_(VolumeBoundaryFactory<ValueType>::create(
              boundaryType<VolumeBoundaryFactory<ValueType>>(dict, patchID), mesh, dict, patchID
          ))
    {}

    VolumeBoundary(const VolumeBoundary& other)
        : BoundaryPatchMixin(other),
          boundaryCorrectionStrategy_(other.boundaryCorrectionStrategy_->clone())
    {}

    virtual void correctBoundaryCondition(Field<ValueType>& domainVector)
    {
        boundaryCorrectionStrategy_->correctBoundaryCondition(domainVector);
    }

    virtual void
    correctBoundaryCondition(Field<ValueType>& domainVector, const BoundaryContext& ctx)
    {
        boundaryCorrectionStrategy_->correctBoundaryCondition(domainVector, ctx);
    }

    virtual void set(Field<ValueType>& domainVector)
    {
        boundaryCorrectionStrategy_->set(domainVector);
    }

    virtual void update(Field<ValueType>& domainVector)
    {
        boundaryCorrectionStrategy_->update(domainVector);
    }

    void setPatchValues(const Vector<ValueType>& values)
    {
        boundaryCorrectionStrategy_->setPatchValues(values);
    }

    const BoundaryAttributes attributes() const
    {
        return boundaryCorrectionStrategy_->attributes();
    }

    const std::string name() const { return boundaryCorrectionStrategy_->getName(); }

private:

    // NOTE needs full namespace to be not ambiguous
    std::unique_ptr<NeoN::finiteVolume::cellCentred::VolumeBoundaryFactory<ValueType>>
        boundaryCorrectionStrategy_;
};

}
