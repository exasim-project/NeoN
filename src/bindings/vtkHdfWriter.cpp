// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

// _neon._VtkHdfWriter: NeoN::io::VtkHdfWriter over numpy arrays. Its public face, which validates
// all input on every rank first, is the Python class neon.vtkhdf.VtkHdfWriter.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "NeoN/io/vtkHdfWriter.hpp"
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{

namespace
{

template<class Scalar>
using Array = nb::ndarray<const Scalar, nb::c_contig, nb::device::cpu>;

// name, rows, the shape after the rows that every rank agreed on
using Field = std::tuple<std::string, Array<double>, std::vector<std::size_t>>;
// face connectivity, face offsets, polyhedron-to-faces, polyhedron offsets
using Faces =
    std::tuple<Array<std::int64_t>, Array<std::int64_t>, Array<std::int64_t>, Array<std::int64_t>>;

template<class Scalar>
std::span<const Scalar> span(const Array<Scalar>& values)
{
    return {values.data(), values.size()};
}

std::vector<io::VtkHdfField> fields(const std::vector<Field>& given)
{
    std::vector<io::VtkHdfField> result;
    for (const auto& [name, values, components] : given)
    {
        result.push_back({name, span(values), components});
    }
    return result;
}

io::VtkHdfOptions options(
    std::optional<double> restartTime,
    int compression,
    int precisionBits,
    [[maybe_unused]] std::optional<int> fortranComm
)
{
    io::VtkHdfOptions result {restartTime, compression, precisionBits};
    if (fortranComm)
    {
#ifdef NF_WITH_MPI_SUPPORT
        result.comm = MPI_Comm_f2c(*fortranComm);
#else
        throw std::invalid_argument(
            "VtkHdfWriter got a communicator, but NeoN was built without MPI (NeoN_WITH_MPI=OFF)"
        );
#endif
    }
    return result;
}

void construct(
    io::VtkHdfWriter* self,
    std::string path,
    const Array<double>& points,
    const Array<std::int64_t>& connectivity,
    const Array<std::int64_t>& offsets,
    const Array<std::uint8_t>& cellTypes,
    const std::optional<Faces>& faces,
    std::optional<double> restartTime,
    int compression,
    int precisionBits,
    std::optional<int> fortranComm
)
{
    io::VtkMesh mesh {span(points), span(connectivity), span(offsets), span(cellTypes), {}};
    if (faces)
    {
        const auto& [faceIds, faceOffsets, cellFaces, cellOffsets] = *faces;
        mesh.faces = io::VtkPolyhedronFaces {
            span(faceIds), span(faceOffsets), span(cellFaces), span(cellOffsets)
        };
    }
    new (self) io::VtkHdfWriter(
        std::move(path), mesh, options(restartTime, compression, precisionBits, fortranComm)
    );
}

} // namespace

void registerVtkHdfWriter(nb::module_& m)
{
    nb::class_<io::VtkHdfWriter>(m, "_VtkHdfWriter")
        .def(
            "__init__",
            &construct,
            "path"_a,
            "points"_a,
            "connectivity"_a,
            "offsets"_a,
            "cell_types"_a,
            "faces"_a.none(),
            "restart_time"_a.none(),
            "compression"_a,
            "precision_bits"_a,
            "comm"_a.none()
        )
        .def(
            "write",
            [](io::VtkHdfWriter& self,
               double time,
               const std::vector<Field>& pointData,
               const std::vector<Field>& cellData)
            { self.write(time, fields(pointData), fields(cellData)); },
            "time"_a,
            "point_data"_a,
            "cell_data"_a
        )
        .def_prop_ro("times", &io::VtkHdfWriter::times);
}

} // namespace NeoN::bindings
