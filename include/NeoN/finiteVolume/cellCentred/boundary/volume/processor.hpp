// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/mesh/unstructured/haloMap.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred::volumeBoundary
{

namespace detail
{
// One-time (set): zero the unused mixed-BC coefficients (refGrad / valueFraction / refValue) on
// the processor patch. These are constant for the lifetime of the field, so this runs once.
template<typename ValueType>
void setProcBoundaryCoefficients(
    Field<ValueType>& domainVector, std::pair<localIdx, localIdx> range
);

extern template void
setProcBoundaryCoefficients<scalar>(Field<scalar>&, std::pair<localIdx, localIdx>);
extern template void setProcBoundaryCoefficients<Vec3>(Field<Vec3>&, std::pair<localIdx, localIdx>);
extern template void
setProcBoundaryCoefficients<Tensor>(Field<Tensor>&, std::pair<localIdx, localIdx>);
}

template<typename ValueType>
class Processor : public VolumeBoundaryFactory<ValueType>::template Register<Processor<ValueType>>
{
    using Base = VolumeBoundaryFactory<ValueType>::template Register<Processor<ValueType>>;

public:

    using ProcessorType = Processor<ValueType>;

    Processor(const UnstructuredMesh& mesh, const Dictionary& dict, localIdx patchID)
        : Base(mesh, dict, patchID, {.assignable = true, .fixesValue = false}), mesh_(mesh)
    {}

    // One-time initialisation: the unused mixed-BC coefficients never change after construction.
    virtual void set(Field<ValueType>& domainVector) final
    {
        detail::setProcBoundaryCoefficients(domainVector, this->range());
    }

    // Per iteration: post the halo exchange of the owner-cell values into the field's ghost
    // cells. One exchange covers all processor patches of the field, so the first of them starts
    // it; it completes, and copies the ghost cells into the processor-face slots, when the field
    // next reads its boundary values.
    virtual void update([[maybe_unused]] Field<ValueType>& domainVector) final
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (this->range().first != static_cast<localIdx>(mesh_.nBoundaryFaces())) return;
        NF_ASSERT(
            domainVector.nOwned() == static_cast<localIdx>(mesh_.nCells())
                && domainVector.nGhost() == static_cast<localIdx>(mesh_.nGhostCells()),
            "the field does not hold the owned and ghost cells of its mesh"
        );
        const auto& internal = domainVector.internalVector();
        domainVector.boundaryData().startHaloExchange(
            cellHaloMap(mesh_),
            internal.view(),
            domainVector.ghostView(),
            static_cast<localIdx>(mesh_.nProcBoundaryFaces())
        );
#endif
    }

    // Full correction = one-time set() + per-iteration update(). Kept for the BoundaryContext
    // path and any direct caller; the field's correctBoundaryConditions() calls set()/update()
    // separately so the coefficient kernel runs only once.
    virtual void correctBoundaryCondition([[maybe_unused]] Field<ValueType>& domainVector) final
    {
        set(domainVector);
        update(domainVector);
    }

    static std::string name() { return "processor"; }

    static std::string doc()
    {
        return "Set processor boundary values from the corresponding processor-neighbour data.";
    }

    static std::string schema() { return "none"; }

    virtual std::unique_ptr<VolumeBoundaryFactory<ValueType>> clone() const final
    {
        return std::make_unique<Processor>(*this);
    }

    std::string getName() const override { return name(); }


private:

    const UnstructuredMesh& mesh_;
};
}
