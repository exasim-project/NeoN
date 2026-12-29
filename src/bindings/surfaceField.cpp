// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/database/oldTimeCollection.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "bindings.hpp"
#include "fieldOperators.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{

namespace
{
using ScalarSurf = NeoN::finiteVolume::cellCentred::SurfaceField<NeoN::scalar>;
using VectorSurf = NeoN::finiteVolume::cellCentred::SurfaceField<NeoN::Vec3>;

// Scale a Vec3 field by a constant.
VectorSurf mulVectorFieldScalar(const VectorSurf& a, NeoN::scalar s)
{
    return NeoN::bindings::scaledField<
        NeoN::finiteVolume::cellCentred::SurfaceBoundary<NeoN::Vec3>>(a, s);
}

// The face areas as a field. Two sources: mesh.faceAreas() starts with the internal faces, but what
// follows depends on the mesh (an OpenFOAM mesh also lists the faces of empty patches there).
// Only the boundary mesh has the order of the boundary values, processor faces last.
ScalarSurf magSf(const NeoN::UnstructuredMesh& mesh)
{
    namespace fvcc = NeoN::finiteVolume::cellCentred;
    auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);
    ScalarSurf r(mesh.exec(), "magSf", mesh, bcs);
    NeoN::setContainer(r.internalVector(), mesh.faceAreas().view());
    r.boundaryData().value() = mesh.boundaryMesh().faceAreas();
    return r;
}
}

void registerSurfaceField(nb::module_& m)
{
    namespace fvcc = NeoN::finiteVolume::cellCentred;

    nb::class_<fvcc::SurfaceBoundary<NeoN::scalar>>(
        m, "ScalarSurfaceBoundary", "Surface boundary for scalar fields"
    )
        .def(
            nb::init<const NeoN::UnstructuredMesh&, const NeoN::Dictionary&, NeoN::localIdx>(),
            // the boundary condition can keep a reference to the mesh
            nb::keep_alive<1, 2>(),
            "mesh"_a,
            "dict"_a,
            "patch_id"_a,
            "Create the boundary condition selected by dict[\"type\"], e.g. \"fixedValue\", "
            "for the patch"
        )
        .def("patch_id", &fvcc::SurfaceBoundary<NeoN::scalar>::patchID)
        .def("patch_size", &fvcc::SurfaceBoundary<NeoN::scalar>::patchSize);

    nb::class_<fvcc::SurfaceBoundary<NeoN::Vec3>>(
        m, "VectorSurfaceBoundary", "Surface boundary for Vec3 fields"
    )
        .def(
            nb::init<const NeoN::UnstructuredMesh&, const NeoN::Dictionary&, NeoN::localIdx>(),
            nb::keep_alive<1, 2>(),
            "mesh"_a,
            "dict"_a,
            "patch_id"_a,
            "Create the boundary condition selected by dict[\"type\"], e.g. \"fixedValue\", "
            "for the patch"
        )
        .def("patch_id", &fvcc::SurfaceBoundary<NeoN::Vec3>::patchID)
        .def("patch_size", &fvcc::SurfaceBoundary<NeoN::Vec3>::patchSize);

    nb::class_<fvcc::SurfaceField<NeoN::scalar>>(
        m, "ScalarSurfaceField", "Surface field for scalar values"
    )
        .def(
            "__init__",
            [](fvcc::SurfaceField<NeoN::scalar>& field,
               const NeoN::SerialExecutor& exec,
               std::string name,
               const NeoN::UnstructuredMesh& mesh)
            {
                auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);
                new (&field) fvcc::SurfaceField<NeoN::scalar>(
                    NeoN::Executor {exec}, std::move(name), mesh, bcs
                );
            },
            // the field keeps a reference to the mesh
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "Create a scalar SurfaceField with calculated boundary conditions"
        )
        .def(
            "__init__",
            [](fvcc::SurfaceField<NeoN::scalar>& field,
               const NeoN::CPUExecutor& exec,
               std::string name,
               const NeoN::UnstructuredMesh& mesh)
            {
                auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);
                new (&field) fvcc::SurfaceField<NeoN::scalar>(
                    NeoN::Executor {exec}, std::move(name), mesh, bcs
                );
            },
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "Create a scalar SurfaceField with calculated boundary conditions"
        )
        .def(
            "__init__",
            [](fvcc::SurfaceField<NeoN::scalar>& field,
               const NeoN::GPUExecutor& exec,
               std::string name,
               const NeoN::UnstructuredMesh& mesh)
            {
                auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);
                new (&field) fvcc::SurfaceField<NeoN::scalar>(
                    NeoN::Executor {exec}, std::move(name), mesh, bcs
                );
            },
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "Create a scalar SurfaceField with calculated boundary conditions"
        )
        .def(
            nb::init<
                const NeoN::Executor&,
                std::string,
                const NeoN::UnstructuredMesh&,
                const std::vector<fvcc::SurfaceBoundary<NeoN::scalar>>&>(),
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "boundary_conditions"_a,
            "Create a scalar SurfaceField with custom boundary conditions"
        )
        .def(
            "internal_vector",
            static_cast<NeoN::Vector<NeoN::scalar>& (fvcc::SurfaceField<NeoN::scalar>::*)()>(
                &fvcc::SurfaceField<NeoN::scalar>::internalVector
            ),
            nb::rv_policy::reference_internal,
            "Get the internal vector"
        )
        .def(
            "mesh",
            &fvcc::SurfaceField<NeoN::scalar>::mesh,
            nb::rv_policy::reference_internal,
            "Get the mesh"
        )
        .def(
            "exec",
            &fvcc::SurfaceField<NeoN::scalar>::exec,
            nb::rv_policy::reference_internal,
            "Get the executor"
        )
        .def(
            "boundary_data_value",
            [](fvcc::SurfaceField<NeoN::scalar>& field) -> NeoN::Vector<NeoN::scalar>&
            { return field.boundaryData().value(); },
            nb::rv_policy::reference_internal,
            "Get the boundary data value vector"
        )
        .def("size", &fvcc::SurfaceField<NeoN::scalar>::size, "Get the field size")
        .def(
            "correct_boundary_conditions",
            &fvcc::SurfaceField<NeoN::scalar>::correctBoundaryConditions,
            "Apply boundary conditions"
        )
        .def_rw("name", &fvcc::SurfaceField<NeoN::scalar>::name)
        .def(
            "assign",
            [](fvcc::SurfaceField<NeoN::scalar>& self,
               const fvcc::SurfaceField<NeoN::scalar>& other)
            {
                requireCompatible(self, other, "assign");
                self.internalVector() = other.internalVector();
                self.boundaryData().value() = other.boundaryData().value();
            },
            "other"_a,
            "Deep-copy internal + boundary from another scalar surface field"
        )
        .def(
            "__add__",
            [](const fvcc::SurfaceField<NeoN::scalar>& a, const fvcc::SurfaceField<NeoN::scalar>& b)
            {
                requireCompatible(a, b, "field + field");
                return a + b;
            },
            "other"_a,
            "Element-wise addition of two scalar surface fields"
        )
        .def(
            "__mul__",
            [](const fvcc::SurfaceField<NeoN::scalar>& a, const fvcc::SurfaceField<NeoN::scalar>& b)
            {
                requireCompatible(a, b, "field * field");
                return a * b;
            },
            "other"_a,
            "Element-wise multiplication of two scalar surface fields"
        )
        .def(
            "__sub__",
            [](const fvcc::SurfaceField<NeoN::scalar>& a, const fvcc::SurfaceField<NeoN::scalar>& b)
            {
                requireCompatible(a, b, "field - field");
                return a - b;
            },
            "other"_a,
            "Element-wise subtraction of two scalar surface fields"
        )
        .def(
            "__mul__",
            [](const fvcc::SurfaceField<NeoN::scalar>& a, NeoN::scalar s) { return s * a; },
            "scalar"_a,
            "Scale a scalar surface field by a constant"
        )
        .def(
            "__rmul__",
            [](const fvcc::SurfaceField<NeoN::scalar>& a, NeoN::scalar s) { return s * a; },
            "scalar"_a,
            "Scale a scalar surface field by a constant"
        )
        .def(
            "__mul__",
            [](const fvcc::SurfaceField<NeoN::scalar>& s, const fvcc::SurfaceField<NeoN::Vec3>& v)
            {
                requireCompatible(s, v, "scalar field * Vec3 field");
                return s * v;
            },
            "other"_a,
            "Scale a Vec3 surface field face-by-face by this scalar surface field"
        )
        .def(
            "__neg__",
            [](const ScalarSurf& a)
            { return NeoN::bindings::scaledField<fvcc::SurfaceBoundary<NeoN::scalar>>(a, -1.0); },
            nb::keep_alive<0, 1>(),
            "Change the sign of a scalar surface field"
        );
    bindUniformConstructor<ScalarSurf, fvcc::SurfaceBoundary<NeoN::scalar>, NeoN::scalar>();
    bindRepr<ScalarSurf>("internal faces");
    bindCopy<ScalarSurf>(m);
    bindInPlaceOperators<ScalarSurf, ScalarSurf, NeoN::scalar>();

    nb::class_<fvcc::SurfaceField<NeoN::Vec3>>(
        m, "VectorSurfaceField", "Surface field for Vec3 values"
    )
        .def(
            "__init__",
            [](fvcc::SurfaceField<NeoN::Vec3>& field,
               const NeoN::SerialExecutor& exec,
               std::string name,
               const NeoN::UnstructuredMesh& mesh)
            {
                auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::Vec3>>(mesh);
                new (&field
                ) fvcc::SurfaceField<NeoN::Vec3>(NeoN::Executor {exec}, std::move(name), mesh, bcs);
            },
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "Create a Vec3 SurfaceField with calculated boundary conditions"
        )
        .def(
            "__init__",
            [](fvcc::SurfaceField<NeoN::Vec3>& field,
               const NeoN::CPUExecutor& exec,
               std::string name,
               const NeoN::UnstructuredMesh& mesh)
            {
                auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::Vec3>>(mesh);
                new (&field
                ) fvcc::SurfaceField<NeoN::Vec3>(NeoN::Executor {exec}, std::move(name), mesh, bcs);
            },
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "Create a Vec3 SurfaceField with calculated boundary conditions"
        )
        .def(
            "__init__",
            [](fvcc::SurfaceField<NeoN::Vec3>& field,
               const NeoN::GPUExecutor& exec,
               std::string name,
               const NeoN::UnstructuredMesh& mesh)
            {
                auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::Vec3>>(mesh);
                new (&field
                ) fvcc::SurfaceField<NeoN::Vec3>(NeoN::Executor {exec}, std::move(name), mesh, bcs);
            },
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "Create a Vec3 SurfaceField with calculated boundary conditions"
        )
        .def(
            nb::init<
                const NeoN::Executor&,
                std::string,
                const NeoN::UnstructuredMesh&,
                const std::vector<fvcc::SurfaceBoundary<NeoN::Vec3>>&>(),
            nb::keep_alive<1, 4>(),
            "exec"_a,
            "name"_a,
            "mesh"_a,
            "boundary_conditions"_a
        )
        .def(
            "internal_vector",
            static_cast<NeoN::Vector<NeoN::Vec3>& (fvcc::SurfaceField<NeoN::Vec3>::*)()>(
                &fvcc::SurfaceField<NeoN::Vec3>::internalVector
            ),
            nb::rv_policy::reference_internal
        )
        .def("mesh", &fvcc::SurfaceField<NeoN::Vec3>::mesh, nb::rv_policy::reference_internal)
        .def("exec", &fvcc::SurfaceField<NeoN::Vec3>::exec, nb::rv_policy::reference_internal)
        .def("size", &fvcc::SurfaceField<NeoN::Vec3>::size)
        .def(
            "boundary_data_value",
            [](fvcc::SurfaceField<NeoN::Vec3>& field) -> NeoN::Vector<NeoN::Vec3>&
            { return field.boundaryData().value(); },
            nb::rv_policy::reference_internal,
            "Get the boundary data value vector"
        )
        .def(
            "correct_boundary_conditions",
            &fvcc::SurfaceField<NeoN::Vec3>::correctBoundaryConditions
        )
        .def_rw("name", &fvcc::SurfaceField<NeoN::Vec3>::name)
        .def(
            "__mul__",
            [](const fvcc::SurfaceField<NeoN::Vec3>& v, const fvcc::SurfaceField<NeoN::scalar>& s)
            {
                requireCompatible(v, s, "Vec3 field * scalar field");
                return v * s;
            },
            "other"_a,
            "Scale this Vec3 surface field face-by-face by a scalar surface field"
        )
        .def(
            "__rmul__",
            [](const fvcc::SurfaceField<NeoN::Vec3>& v, const fvcc::SurfaceField<NeoN::scalar>& s)
            {
                requireCompatible(v, s, "scalar field * Vec3 field");
                return s * v;
            },
            "other"_a,
            "Scale this Vec3 surface field face-by-face by a scalar surface field"
        )
        .def(
            "__add__",
            [](const fvcc::SurfaceField<NeoN::Vec3>& a, const fvcc::SurfaceField<NeoN::Vec3>& b)
            {
                requireCompatible(a, b, "Vec3 field + Vec3 field");
                return a + b;
            },
            "other"_a,
            "Element-wise addition of two Vec3 surface fields"
        )
        .def(
            "__sub__",
            [](const fvcc::SurfaceField<NeoN::Vec3>& a, const fvcc::SurfaceField<NeoN::Vec3>& b)
            {
                requireCompatible(a, b, "Vec3 field - Vec3 field");
                return a - b;
            },
            "other"_a,
            "Element-wise subtraction of two Vec3 surface fields"
        )
        .def(
            "__mul__",
            &mulVectorFieldScalar,
            nb::keep_alive<0, 1>(),
            "scalar"_a,
            "Scale a Vec3 surface field by a constant"
        )
        .def(
            "__rmul__",
            &mulVectorFieldScalar,
            nb::keep_alive<0, 1>(),
            "scalar"_a,
            "Scale a Vec3 surface field by a constant"
        )
        .def(
            "__truediv__",
            [](const VectorSurf& a, NeoN::scalar s) { return mulVectorFieldScalar(a, 1.0 / s); },
            nb::keep_alive<0, 1>(),
            "scalar"_a,
            "Divide a Vec3 surface field by a constant"
        )
        .def(
            "__neg__",
            [](const VectorSurf& a) { return mulVectorFieldScalar(a, -1.0); },
            nb::keep_alive<0, 1>(),
            "Change the sign of a Vec3 surface field"
        );
    bindUniformConstructor<VectorSurf, fvcc::SurfaceBoundary<NeoN::Vec3>, NeoN::Vec3>();
    bindRepr<VectorSurf>("internal faces");
    bindCopy<VectorSurf>(m);
    bindInPlaceOperators<VectorSurf, ScalarSurf, NeoN::Vec3>();

    m.def(
        "mag_sf",
        &magSf,
        // the field keeps a reference to the mesh
        nb::keep_alive<0, 1>(),
        "mesh"_a,
        "The face areas as a scalar surface field magSf, with the internal and the boundary faces"
    );

    m.def(
        "create_calculated_surface_bcs_scalar",
        [](const NeoN::UnstructuredMesh& mesh)
        { return fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh); },
        "mesh"_a,
        "Create calculated scalar surface boundary conditions"
    );

    m.def(
        "create_calculated_surface_bcs_vec3",
        [](const NeoN::UnstructuredMesh& mesh)
        { return fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::Vec3>>(mesh); },
        "mesh"_a,
        "Create calculated Vec3 surface boundary conditions"
    );

    // old-time and rotate for scalar SurfaceField (field must be registered in VectorCollection)
    m.def(
        "old_time",
        [](fvcc::SurfaceField<NeoN::scalar>& field) -> fvcc::SurfaceField<NeoN::scalar>&
        { return fvcc::oldTime(field); },
        "field"_a,
        nb::rv_policy::reference,
        "Get or create the old-time scalar surface field"
    );

    m.def(
        "rotate_old_times",
        [](fvcc::SurfaceField<NeoN::scalar>& field) { fvcc::rotateOldTimes(field); },
        "field"_a,
        "Rotate old-time scalar surface field (φ^n → φ^{n-1}) — field must be registered in "
        "VectorCollection"
    );
}

} // namespace NeoN::bindings
