// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

// VTKHDF files of two regions, as a coupled case runs them on three ranks: rank 0 alone runs
// region "solid", ranks 1 and 2 region "fluid". Each region writes its own file over its own
// communicator, one part per rank, and the regions write a different number of steps, so a
// collective over all three ranks would hang. Every rank's piece is a unit-cube hexahedron with a
// cell field T = 100 * world rank + step. Rank 0 reads both files back with HDF5; the values are
// stored and read back without arithmetic, so the comparisons are exact.

#include "catch2_common.hpp"

#include <hdf5.h>
#include <mpi.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "NeoN/io/vtkHdfWriter.hpp"

namespace
{

namespace fs = std::filesystem;
using NeoN::io::VtkHdfWriter;
using NeoN::io::VtkMesh;

const std::vector<double> points {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
                                  0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
const std::vector<std::int64_t> connectivity {0, 1, 2, 3, 4, 5, 6, 7};
const std::vector<std::int64_t> offsets {0, 8};
const std::vector<std::uint8_t> cellTypes {12}; // hexahedron

template<class Scalar>
std::vector<Scalar> read(const fs::path& path, const std::string& name, hid_t memoryType)
{
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name.c_str(), H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    std::vector<Scalar> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
    REQUIRE(H5Dread(dataset, memoryType, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
    H5Sclose(space);
    H5Dclose(dataset);
    H5Fclose(file);
    return values;
}

std::vector<std::int64_t> ints(const fs::path& path, const std::string& name)
{
    return read<std::int64_t>(path, name, H5T_NATIVE_INT64);
}

std::vector<double> reals(const fs::path& path, const std::string& name)
{
    return read<double>(path, name, H5T_NATIVE_DOUBLE);
}

} // namespace

TEST_CASE("VtkHdfWriter of regions on sub-communicators", "[io][mpi]")
{
    int worldRank;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    const bool solid = worldRank == 0;
    MPI_Comm region;
    MPI_Comm_split(MPI_COMM_WORLD, solid ? 0 : 1, worldRank, &region);
    const fs::path directory = fs::current_path() / "vtkHdfWriterRegions";
    const fs::path solidPath = directory / "solid.vtkhdf";
    const fs::path fluidPath = directory / "fluid.vtkhdf";
    if (solid)
    {
        fs::create_directories(directory);
        fs::remove(solidPath);
        fs::remove(fluidPath);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    {
        VtkHdfWriter out(
            solid ? solidPath : fluidPath,
            {points, connectivity, offsets, cellTypes, {}},
            {.comm = region}
        );
        const std::vector<double> times =
            solid ? std::vector<double> {0.1, 0.2} : std::vector<double> {0.1, 0.2, 0.3};
        for (std::size_t step = 0; step < times.size(); ++step)
        {
            const std::vector<double> T {100.0 * worldRank + double(step)};
            out.write(times[step], {}, {{"T", T, {}}});
        }
    }
    MPI_Comm_free(&region);
    MPI_Barrier(MPI_COMM_WORLD);

    if (solid)
    {
        REQUIRE(ints(solidPath, "VTKHDF/NumberOfCells") == std::vector<std::int64_t> {1});
        REQUIRE(ints(solidPath, "VTKHDF/Steps/NumberOfParts") == std::vector<std::int64_t> {1, 1});
        REQUIRE(reals(solidPath, "VTKHDF/Steps/Values") == std::vector<double> {0.1, 0.2});
        REQUIRE(reals(solidPath, "VTKHDF/CellData/T") == std::vector<double> {0, 1});

        REQUIRE(ints(fluidPath, "VTKHDF/NumberOfCells") == std::vector<std::int64_t> {1, 1});
        REQUIRE(ints(fluidPath, "VTKHDF/NumberOfPoints") == std::vector<std::int64_t> {8, 8});
        REQUIRE(
            ints(fluidPath, "VTKHDF/Steps/NumberOfParts") == std::vector<std::int64_t> {2, 2, 2}
        );
        REQUIRE(reals(fluidPath, "VTKHDF/Steps/Values") == std::vector<double> {0.1, 0.2, 0.3});
        // step by step, the parts in rank order
        REQUIRE(
            reals(fluidPath, "VTKHDF/CellData/T")
            == std::vector<double> {100, 200, 101, 201, 102, 202}
        );
    }
}
