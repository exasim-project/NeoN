// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

// The serial VTKHDF writer, its files read back with HDF5. The mesh mixes cell types: a unit-cube
// hexahedron (points 0-7) and a tetrahedron on its top face (points 4, 5, 6 and the apex 8). Each
// step writes T = 10 * step + point id and a cell vector U = (step, cell, 0), so every value names
// its step and a wrong offset shows. The comparisons are exact: the values are stored and read
// back without arithmetic, or rounded once to the stored type.

#include "catch2_common.hpp"

#include <hdf5.h>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "NeoN/io/vtkHdfWriter.hpp"

namespace
{

namespace fs = std::filesystem;
using NeoN::io::VtkHdfField;
using NeoN::io::VtkHdfOptions;
using NeoN::io::VtkHdfWriter;
using NeoN::io::VtkMesh;

const std::vector<double> points {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1,   0,   0, 0,
                                  1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0.5, 0.5, 2};
const std::vector<std::int64_t> connectivity {0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 8};
const std::vector<std::int64_t> offsets {0, 8, 12};
const std::vector<std::uint8_t> cellTypes {12, 10}; // hexahedron, tetrahedron

VtkMesh hexAndTet() { return {points, connectivity, offsets, cellTypes, {}}; }

std::vector<double> pointT(int step)
{
    std::vector<double> values;
    for (int point = 0; point < 9; ++point)
    {
        values.push_back(10.0 * step + point);
    }
    return values;
}

std::vector<double> cellU(int step) { return {double(step), 0, 0, double(step), 1, 0}; }

// Write the steps at `times` with T and U; T and U must outlive the writes.
void writeSteps(VtkHdfWriter& out, const std::vector<double>& times)
{
    for (std::size_t step = 0; step < times.size(); ++step)
    {
        const auto T = pointT(int(step));
        const auto U = cellU(int(step));
        out.write(times[step], {{"T", T, {}}}, {{"U", U, {3}}});
    }
}

fs::path freshFile(const std::string& name)
{
    const fs::path directory = fs::current_path() / "vtkHdfWriter";
    fs::create_directories(directory);
    fs::remove(directory / name);
    return directory / name;
}

class File
{
public:

    explicit File(const fs::path& path) : id_(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT))
    {
        REQUIRE(id_ >= 0);
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { H5Fclose(id_); }

    bool has(const std::string& name) const
    {
        return H5Lexists(id_, name.c_str(), H5P_DEFAULT) > 0;
    }

    template<class Scalar>
    std::vector<Scalar> read(const std::string& name, hid_t memoryType) const
    {
        const hid_t dataset = H5Dopen2(id_, name.c_str(), H5P_DEFAULT);
        REQUIRE(dataset >= 0);
        const hid_t space = H5Dget_space(dataset);
        std::vector<Scalar> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
        if (!values.empty())
        {
            REQUIRE(
                H5Dread(dataset, memoryType, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0
            );
        }
        H5Sclose(space);
        H5Dclose(dataset);
        return values;
    }

    std::vector<double> reals(const std::string& name) const
    {
        return read<double>(name, H5T_NATIVE_DOUBLE);
    }

    std::vector<std::int64_t> ints(const std::string& name) const
    {
        return read<std::int64_t>(name, H5T_NATIVE_INT64);
    }

    std::vector<std::int64_t> attribute(const std::string& object, const std::string& name) const
    {
        const hid_t attribute =
            H5Aopen_by_name(id_, object.c_str(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT);
        REQUIRE(attribute >= 0);
        const hid_t space = H5Aget_space(attribute);
        std::vector<std::int64_t> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space
        )));
        REQUIRE(H5Aread(attribute, H5T_NATIVE_INT64, values.data()) >= 0);
        H5Sclose(space);
        H5Aclose(attribute);
        return values;
    }

    std::size_t typeSize(const std::string& name) const
    {
        const hid_t dataset = H5Dopen2(id_, name.c_str(), H5P_DEFAULT);
        const hid_t type = H5Dget_type(dataset);
        const std::size_t size = H5Tget_size(type);
        H5Tclose(type);
        H5Dclose(dataset);
        return size;
    }

    // The ids of the dataset's filters, in order.
    std::vector<H5Z_filter_t> filters(const std::string& name) const
    {
        const hid_t dataset = H5Dopen2(id_, name.c_str(), H5P_DEFAULT);
        const hid_t creation = H5Dget_create_plist(dataset);
        std::vector<H5Z_filter_t> ids;
        for (int i = 0; i < H5Pget_nfilters(creation); ++i)
        {
            unsigned flags = 0;
            std::size_t nValues = 0;
            unsigned config = 0;
            ids.push_back(H5Pget_filter2(
                creation, unsigned(i), &flags, &nValues, nullptr, 0, nullptr, &config
            ));
        }
        H5Pclose(creation);
        H5Dclose(dataset);
        return ids;
    }

private:

    hid_t id_;
};

} // namespace

TEST_CASE("VtkHdfWriter", "[io]")
{
    SECTION("writes the mesh as one part")
    {
        const auto path = freshFile("mesh.vtkhdf");

        VtkHdfWriter out(path, hexAndTet());

        File f(path);
        REQUIRE(f.attribute("VTKHDF", "Version") == std::vector<std::int64_t> {2, 1});
        REQUIRE(f.ints("VTKHDF/NumberOfPoints") == std::vector<std::int64_t> {9});
        REQUIRE(f.ints("VTKHDF/NumberOfCells") == std::vector<std::int64_t> {2});
        REQUIRE(f.ints("VTKHDF/NumberOfConnectivityIds") == std::vector<std::int64_t> {12});
        REQUIRE(f.ints("VTKHDF/Connectivity") == connectivity);
        REQUIRE(f.ints("VTKHDF/Offsets") == offsets);
        REQUIRE(f.ints("VTKHDF/Types") == std::vector<std::int64_t> {12, 10});
        REQUIRE(f.reals("VTKHDF/Points") == points);
        REQUIRE(f.attribute("VTKHDF/Steps", "NSteps") == std::vector<std::int64_t> {0});
        REQUIRE_FALSE(f.has("VTKHDF/FaceConnectivity"));
    }

    SECTION("appends a time step after the first")
    {
        const auto path = freshFile("steps.vtkhdf");
        VtkHdfWriter out(path, hexAndTet());

        writeSteps(out, {0.1, 0.2});

        File f(path);
        REQUIRE(f.attribute("VTKHDF/Steps", "NSteps") == std::vector<std::int64_t> {2});
        REQUIRE(f.reals("VTKHDF/Steps/Values") == std::vector<double> {0.1, 0.2});
        REQUIRE(f.ints("VTKHDF/Steps/NumberOfParts") == std::vector<std::int64_t> {1, 1});
        REQUIRE(f.ints("VTKHDF/Steps/PointDataOffsets/T") == std::vector<std::int64_t> {0, 9});
        REQUIRE(f.ints("VTKHDF/Steps/CellDataOffsets/U") == std::vector<std::int64_t> {0, 2});
        auto expectedT = pointT(0);
        const auto secondT = pointT(1);
        expectedT.insert(expectedT.end(), secondT.begin(), secondT.end());
        REQUIRE(f.reals("VTKHDF/PointData/T") == expectedT);
        auto expectedU = cellU(0);
        const auto secondU = cellU(1);
        expectedU.insert(expectedU.end(), secondU.begin(), secondU.end());
        REQUIRE(f.reals("VTKHDF/CellData/U") == expectedU);
        REQUIRE(out.times() == std::vector<double> {0.1, 0.2});
    }

    SECTION("a restart drops the steps after the restart time and appends after the rest")
    {
        const auto path = freshFile("restart.vtkhdf");
        {
            VtkHdfWriter first(path, hexAndTet());
            writeSteps(first, {0.1, 0.2, 0.3});
        }

        VtkHdfWriter out(path, hexAndTet(), {.restartTime = 0.2});
        REQUIRE(out.times() == std::vector<double> {0.1, 0.2});
        const std::vector<double> T(9, 70.0);
        out.write(0.25, {{"T", T, {}}}, {});

        File f(path);
        REQUIRE(f.attribute("VTKHDF/Steps", "NSteps") == std::vector<std::int64_t> {3});
        REQUIRE(f.reals("VTKHDF/Steps/Values") == std::vector<double> {0.1, 0.2, 0.25});
        REQUIRE(f.ints("VTKHDF/Steps/PointDataOffsets/T") == std::vector<std::int64_t> {0, 9, 18});
        const auto written = f.reals("VTKHDF/PointData/T");
        REQUIRE(written.size() == 27);
        REQUIRE(std::vector<double>(written.begin() + 9, written.begin() + 18) == pointT(1));
        REQUIRE(std::vector<double>(written.begin() + 18, written.end()) == T);
        // the dropped step's U is gone too: two kept steps of two cells
        REQUIRE(f.reals("VTKHDF/CellData/U").size() == 12);
    }

    SECTION("a restart refuses the file of another mesh")
    {
        const auto path = freshFile("otherMesh.vtkhdf");
        {
            VtkHdfWriter first(path, hexAndTet());
        }
        const std::vector<std::uint8_t> oneHex {12};
        const std::vector<std::int64_t> oneOffsets {0, 8};
        const VtkMesh hex {points, connectivity, oneOffsets, oneHex, {}};

        REQUIRE_THROWS_AS(VtkHdfWriter(path, hex, {.restartTime = 0.1}), std::invalid_argument);
    }

    SECTION("compresses with shuffle and deflate, level 1 by default")
    {
        const auto path = freshFile("compressed.vtkhdf");
        VtkHdfWriter out(path, hexAndTet());

        writeSteps(out, {0.1});

        File f(path);
        const std::vector<H5Z_filter_t> shuffleDeflate {H5Z_FILTER_SHUFFLE, H5Z_FILTER_DEFLATE};
        REQUIRE(f.filters("VTKHDF/Points") == shuffleDeflate);
        REQUIRE(f.filters("VTKHDF/Connectivity") == shuffleDeflate);
        REQUIRE(f.filters("VTKHDF/PointData/T") == shuffleDeflate);
        REQUIRE(f.reals("VTKHDF/PointData/T") == pointT(0));
    }

    SECTION("compression 0 stores the arrays unfiltered")
    {
        const auto path = freshFile("uncompressed.vtkhdf");
        VtkHdfWriter out(path, hexAndTet(), {.compression = 0});

        writeSteps(out, {0.1});

        File f(path);
        REQUIRE(f.filters("VTKHDF/Points").empty());
        REQUIRE(f.filters("VTKHDF/PointData/T").empty());
    }

    SECTION("stores the fields as float32 and the mesh as float64")
    {
        const auto path = freshFile("f32.vtkhdf");
        VtkHdfWriter out(path, hexAndTet(), {.precisionBits = 32});
        const std::vector<double> T(9, 300.1);

        out.write(0.1, {{"T", T, {}}}, {});

        File f(path);
        REQUIRE(f.typeSize("VTKHDF/PointData/T") == 4);
        REQUIRE(f.typeSize("VTKHDF/Points") == 8);
        REQUIRE(f.reals("VTKHDF/PointData/T") == std::vector<double>(9, double(float(300.1))));
    }

    SECTION("stores the fields as float16")
    {
        const auto path = freshFile("f16.vtkhdf");
        VtkHdfWriter out(path, hexAndTet(), {.precisionBits = 16});
        const std::vector<double> T(9, 300.1);

        out.write(0.1, {{"T", T, {}}}, {});

        File f(path);
        REQUIRE(f.typeSize("VTKHDF/PointData/T") == 2);
        // 300.1 in half precision: 300 + 2^-2 * round(0.1 * 4) = 300.0
        REQUIRE(f.reals("VTKHDF/PointData/T") == std::vector<double>(9, 300.0));
    }

    SECTION("a continued file keeps its fields' type")
    {
        const auto path = freshFile("keepType.vtkhdf");
        {
            VtkHdfWriter first(path, hexAndTet(), {.precisionBits = 32});
            writeSteps(first, {0.1});
        }
        VtkHdfWriter out(path, hexAndTet(), {.restartTime = 0.1, .precisionBits = 64});

        writeSteps(out, {0.2});

        REQUIRE(File(path).typeSize("VTKHDF/PointData/T") == 4);
    }

    SECTION("writes polyhedra's faces as version 2.8")
    {
        // one unit cube as a polyhedron, its faces outward
        const std::vector<std::int64_t> faceIds {0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                                                 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7};
        const std::vector<std::int64_t> faceOffsets {0, 4, 8, 12, 16, 20, 24};
        const std::vector<std::int64_t> cellFaces {0, 1, 2, 3, 4, 5};
        const std::vector<std::int64_t> cellOffsets {0, 6};
        const std::vector<std::int64_t> cubeIds {0, 1, 2, 3, 4, 5, 6, 7};
        const std::vector<std::int64_t> cubeOffsets {0, 8};
        const std::vector<std::uint8_t> polyhedron {42};
        const VtkMesh cube {
            std::span(points).first(24),
            cubeIds,
            cubeOffsets,
            polyhedron,
            NeoN::io::VtkPolyhedronFaces {faceIds, faceOffsets, cellFaces, cellOffsets}
        };
        const auto path = freshFile("polyhedron.vtkhdf");

        VtkHdfWriter out(path, cube);
        out.write(0.1, {}, {{"p", std::vector<double> {1.0}, {}}});

        File f(path);
        REQUIRE(f.attribute("VTKHDF", "Version") == std::vector<std::int64_t> {2, 8});
        REQUIRE(f.ints("VTKHDF/FaceConnectivity") == faceIds);
        REQUIRE(f.ints("VTKHDF/NumberOfFaces") == std::vector<std::int64_t> {6});
        REQUIRE(f.ints("VTKHDF/Steps/FaceOffsetsOffsets") == std::vector<std::int64_t> {0});
    }

    SECTION("rejects a field without a row per point")
    {
        const auto path = freshFile("wrongRows.vtkhdf");
        VtkHdfWriter out(path, hexAndTet());
        const std::vector<double> T(8, 0.0);

        REQUIRE_THROWS_AS(out.write(0.1, {{"T", T, {}}}, {}), std::invalid_argument);
    }

    SECTION("rejects an unknown precision and a compression level above 9")
    {
        const auto path = freshFile("options.vtkhdf");

        REQUIRE_THROWS_AS(
            VtkHdfWriter(path, hexAndTet(), {.precisionBits = 8}), std::invalid_argument
        );
        REQUIRE_THROWS_AS(
            VtkHdfWriter(path, hexAndTet(), {.compression = 10}), std::invalid_argument
        );
    }
}
