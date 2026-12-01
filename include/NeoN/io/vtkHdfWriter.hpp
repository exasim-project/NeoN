// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#if NF_WITH_HDF5

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#ifdef NF_WITH_MPI_SUPPORT
#include <mpi.h>
#endif

namespace NeoN::io
{

/** @brief The faces of a mesh's VTK_POLYHEDRON (42) cells, as VTKHDF stores them.
 *
 * Face f is the point ids connectivity[offsets[f]:offsets[f + 1]]; cell c has the faces
 * cellFaces[cellOffsets[c]:cellOffsets[c + 1]], none for a cell of a primitive type, so
 * cellOffsets has one entry per cell plus one.
 */
struct VtkPolyhedronFaces
{
    std::span<const std::int64_t> connectivity;
    std::span<const std::int64_t> offsets;
    std::span<const std::int64_t> cellFaces;
    std::span<const std::int64_t> cellOffsets;
};

/** @brief A mesh (under MPI: this rank's piece) as VTK unstructured-grid arrays.
 *
 * Cell c is the point ids connectivity[offsets[c]:offsets[c + 1]] of the VTK cell type
 * cellTypes[c]; the point ids are local to the piece. Under MPI every rank passes faces or
 * none: a piece without polyhedra passes empty face arrays (offsets {0}, cellOffsets zeros).
 */
struct VtkMesh
{
    std::span<const double> points; // x, y, z of every point
    std::span<const std::int64_t> connectivity;
    std::span<const std::int64_t> offsets; // one per cell plus one, starting at 0
    std::span<const std::uint8_t> cellTypes;
    std::optional<VtkPolyhedronFaces> faces;
};

/** @brief One point or cell field of a step: its rows (one per point or cell), row major.
 *
 * components is the shape after the rows: {} a scalar, {3} a vector. Every rank passes the
 * same fields in the same order with the same components.
 */
struct VtkHdfField
{
    std::string name;
    std::span<const double> values;
    std::vector<std::size_t> components;
};

/** @brief How VtkHdfWriter writes.
 *
 * restartTime continues an existing file: its steps after that time are dropped. compression
 * is the deflate level after shuffle (0: none, up to 9). precisionBits stores the fields as
 * IEEE half (16), single (32) or double (64) precision; the mesh stays double. comm (MPI) lets
 * every rank write its piece as one part of the one file; without it the writer is serial.
 */
struct VtkHdfOptions
{
    std::optional<double> restartTime;
    int compression = 1;
    int precisionBits = 64;
#ifdef NF_WITH_MPI_SUPPORT
    std::optional<MPI_Comm> comm;
#endif
};

/** @brief Writes one static mesh and its point and cell data over time as a transient VTKHDF
 * UnstructuredGrid file (version 2.1; 2.8 with polyhedra, which ParaView 6.2 / VTK 9.7 read).
 *
 * The constructor writes the mesh, one part per rank; every write() opens the file, appends a
 * step and closes it, so a run that stops leaves a complete file. With a communicator the
 * constructor and write() are collective. Errors throw std::invalid_argument (bad input or a
 * restart onto another mesh's file) or std::runtime_error (HDF5).
 *
 * @code
 * NeoN::io::VtkHdfWriter out("run.vtkhdf", mesh, {.compression = 1, .precisionBits = 32});
 * out.write(0.1, {}, {{"p", pValues, {}}, {"U", uValues, {3}}});
 * @endcode
 */
class VtkHdfWriter
{
public:

    VtkHdfWriter(std::string path, const VtkMesh& mesh, const VtkHdfOptions& options = {});

    ~VtkHdfWriter();

    VtkHdfWriter(VtkHdfWriter&&) noexcept;

    VtkHdfWriter& operator=(VtkHdfWriter&&) noexcept;

    /** @brief Append the step at time; fields in the same order on every rank. */
    void write(
        double time,
        const std::vector<VtkHdfField>& pointData,
        const std::vector<VtkHdfField>& cellData
    );

    /** @brief The times of the file's steps, in order. */
    const std::vector<double>& times() const;

private:

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace NeoN::io

#endif
