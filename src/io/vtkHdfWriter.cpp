// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

// One transient VTKHDF UnstructuredGrid file (2.1, 2.8 with polyhedra), written by every MPI rank
// directly with collective HDF5 transfers. The Python module neon.vtkhdf validates its input on
// every rank first and documents the file layout.

#include "NeoN/io/vtkHdfWriter.hpp"

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace NeoN::io
{

namespace
{

using Dims = std::vector<hsize_t>;
// points, cells, connectivity ids, offsets; then the polyhedra's: face connectivity ids, face
// offsets, polyhedron-to-face ids, polyhedron offsets
using Counts = std::array<std::int64_t, 8>;

// The Steps datasets of a static mesh: one row per step, each the same for every step.
constexpr std::array<const char*, 9> stepRows {
    "Values",
    "NumberOfParts",
    "PartOffsets",
    "PointOffsets",
    "CellOffsets",
    "ConnectivityIdOffsets",
    "FaceConnectivityOffsets",
    "FaceOffsetsOffsets",
    "PolyhedronToFaceIdOffsets"
};

constexpr std::array<const char*, 2> dataGroups {"PointData", "CellData"};
constexpr std::array<const char*, 2> offsetGroups {"PointDataOffsets", "CellDataOffsets"};

herr_t keepInnermostError(unsigned depth, const H5E_error2_t* error, void* message)
{
    if (depth == 0 && error->desc != nullptr)
    {
        *static_cast<std::string*>(message) = error->desc;
    }
    return 0;
}

template<class Result>
Result checked(Result result, const std::string& operation)
{
    if (result < 0)
    {
        std::string detail = "unknown HDF5 error";
        H5Ewalk2(H5E_DEFAULT, H5E_WALK_UPWARD, keepInnermostError, &detail);
        throw std::runtime_error("VTKHDF: " + operation + " failed: " + detail);
    }
    return result;
}

class Handle
{
public:

    Handle(hid_t id, herr_t (*closer)(hid_t), const std::string& operation)
        : id_(checked(id, operation)), closer_(closer)
    {}
    Handle(Handle&& other) noexcept
        : id_(std::exchange(other.id_, H5I_INVALID_HID)), closer_(other.closer_)
    {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle()
    {
        if (id_ >= 0)
        {
            closer_(id_);
        }
    }

    hid_t get() const { return id_; }

    // Unlike the destructor it reports a failure: closing a file is what flushes it.
    void close(const std::string& operation)
    {
        const hid_t id = std::exchange(id_, H5I_INVALID_HID);
        checked(closer_(id), operation);
    }

private:

    hid_t id_;
    herr_t (*closer_)(hid_t);
};

Handle createGroup(hid_t parent, const char* name)
{
    return Handle(
        H5Gcreate2(parent, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        H5Gclose,
        std::string("create group ") + name
    );
}

Handle openGroup(hid_t parent, const char* name)
{
    return Handle(H5Gopen2(parent, name, H5P_DEFAULT), H5Gclose, std::string("open group ") + name);
}

// The ranks of the writer; without a communicator, one rank and no MPI call at all.
class Ranks
{
public:

    explicit Ranks([[maybe_unused]] const VtkHdfOptions& options)
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (options.comm)
        {
#ifndef H5_HAVE_PARALLEL
            throw std::invalid_argument(
                "VtkHdfWriter got a communicator, but NeoN's HDF5 is not parallel"
            );
#endif
            comm_ = options.comm;
            MPI_Comm_rank(*comm_, &rank_);
            MPI_Comm_size(*comm_, &size_);
        }
#endif
    }

    int rank() const { return rank_; }
    int size() const { return size_; }

    // What the lower ranks hold in total, and what all ranks hold in total.
    std::pair<Counts, Counts> beforeAndTotal(const Counts& local) const
    {
        Counts before {};
        Counts total = local;
#ifdef NF_WITH_MPI_SUPPORT
        if (comm_)
        {
            const int n = static_cast<int>(local.size());
            MPI_Exscan(local.data(), before.data(), n, MPI_INT64_T, MPI_SUM, *comm_);
            if (rank_ == 0)
            {
                before.fill(0); // MPI leaves rank 0's receive buffer undefined
            }
            MPI_Allreduce(local.data(), total.data(), n, MPI_INT64_T, MPI_SUM, *comm_);
        }
#endif
        return {before, total};
    }

    // Whether `local` holds on any rank: a decision every rank takes alike.
    bool anyRank(bool local) const
    {
        int any = local ? 1 : 0;
#ifdef NF_WITH_MPI_SUPPORT
        if (comm_)
        {
            MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_LOR, *comm_);
        }
#endif
        return any != 0;
    }

    Handle fileAccess() const
    {
        Handle access(H5Pcreate(H5P_FILE_ACCESS), H5Pclose, "file access properties");
#if defined(NF_WITH_MPI_SUPPORT) && defined(H5_HAVE_PARALLEL)
        if (comm_)
        {
            checked(H5Pset_fapl_mpio(access.get(), *comm_, MPI_INFO_NULL), "MPI file access");
            checked(H5Pset_all_coll_metadata_ops(access.get(), true), "collective metadata reads");
            checked(H5Pset_coll_metadata_write(access.get(), true), "collective metadata writes");
        }
#endif
        return access;
    }

    Handle transfer() const
    {
        Handle properties(H5Pcreate(H5P_DATASET_XFER), H5Pclose, "transfer properties");
#if defined(NF_WITH_MPI_SUPPORT) && defined(H5_HAVE_PARALLEL)
        if (comm_)
        {
            checked(H5Pset_dxpl_mpio(properties.get(), H5FD_MPIO_COLLECTIVE), "collective mode");
        }
#endif
        return properties;
    }

private:

#ifdef NF_WITH_MPI_SUPPORT
    std::optional<MPI_Comm> comm_;
#endif
    int rank_ = 0;
    int size_ = 1;
};

struct DataType
{
    hid_t file;
    hid_t memory;
};

DataType realType() { return {H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE}; }

// The fields' type in the file, `bits` 16, 32 or 64; the values are converted to it before
// the write (see `Narrowed`), so memory and file type are the same.
DataType fieldType(int bits)
{
    switch (bits)
    {
    case 16:
        return {H5T_IEEE_F16LE, H5T_IEEE_F16LE};
    case 32:
        return {H5T_IEEE_F32LE, H5T_IEEE_F32LE};
    case 64:
        return realType();
    default:
        throw std::invalid_argument("VTKHDF: precision must be 16, 32 or 64 bits");
    }
}

// `bits` if the fields can be stored with that many, else std::invalid_argument.
int validBits(int bits)
{
    fieldType(bits);
    return bits;
}

int validCompression(int level)
{
    if (level < 0 || level > 9)
    {
        throw std::invalid_argument("VTKHDF: compression must be a level from 0 (off) to 9");
    }
    if (level > 0 && checked(H5Zfilter_avail(H5Z_FILTER_DEFLATE), "deflate") == 0)
    {
        throw std::invalid_argument("VTKHDF: this HDF5 has no deflate (zlib) to compress with");
    }
    return level;
}

// Values of a field rounded to `bits` before the write, not by it: a conversion inside
// H5Dwrite turns a collective MPI write independent, which a compressed dataset refuses.
class Narrowed
{
public:

    Narrowed(std::span<const double> values, int bits)
        : type_(fieldType(bits)), data_(values.data())
    {
        if (bits < 64)
        {
            // H5Tconvert, not a C++ cast: half precision has no portable C++ type (nvcc rejects
            // _Float16). It converts in place, the doubles' buffer holds the narrower values.
            bytes_.resize(values.size_bytes());
            std::memcpy(bytes_.data(), values.data(), values.size_bytes());
            checked(
                H5Tconvert(
                    H5T_NATIVE_DOUBLE,
                    type_.memory,
                    values.size(),
                    bytes_.data(),
                    nullptr,
                    H5P_DEFAULT
                ),
                "convert the field to " + std::to_string(bits) + " bits"
            );
            data_ = bytes_.data();
        }
    }

    DataType type() const { return type_; }

    const void* data() const { return data_; }

private:

    DataType type_;
    const void* data_;
    std::vector<std::byte> bytes_;
};

DataType integerType() { return {H5T_STD_I64LE, H5T_NATIVE_INT64}; }
DataType byteType() { return {H5T_STD_U8LE, H5T_NATIVE_UINT8}; }

// A block of rows of one dataset: this rank's `count` rows go to row `first` of the `total` rows.
struct Rows
{
    DataType type;
    Dims trailing;
    hsize_t total;
    hsize_t first;
    hsize_t count;
    const void* data;
};

Dims withRows(hsize_t rows, const Dims& trailing)
{
    Dims shape {rows};
    shape.insert(shape.end(), trailing.begin(), trailing.end());
    return shape;
}

Handle simpleSpace(const Dims& shape, const hsize_t* maxShape = nullptr)
{
    return Handle(
        H5Screate_simple(static_cast<int>(shape.size()), shape.data(), maxShape),
        H5Sclose,
        "dataspace"
    );
}

// Every rank calls it, also one without rows: the transfer is collective.
void writeRows(hid_t dataset, hid_t transfer, hsize_t fileRow, const Rows& rows)
{
    static const char nothing = 0;
    const Dims shape = withRows(std::max<hsize_t>(rows.count, 1), rows.trailing);
    Handle memorySpace = simpleSpace(shape);
    Handle fileSpace(H5Dget_space(dataset), H5Sclose, "dataset space");
    if (rows.count == 0)
    {
        checked(H5Sselect_none(memorySpace.get()), "empty memory selection");
        checked(H5Sselect_none(fileSpace.get()), "empty file selection");
    }
    else
    {
        Dims start(shape.size(), 0);
        start[0] = fileRow;
        checked(
            H5Sselect_hyperslab(
                fileSpace.get(), H5S_SELECT_SET, start.data(), nullptr, shape.data(), nullptr
            ),
            "file selection"
        );
    }
    const void* data = rows.count == 0 ? &nothing : rows.data;
    checked(
        H5Dwrite(dataset, rows.type.memory, memorySpace.get(), fileSpace.get(), transfer, data),
        "collective write"
    );
}

// Chunks of `chunkRows` rows but at most 1 MiB, shuffled and deflated at `compression` (0: as is).
Handle chunkedCreation(const Rows& rows, hsize_t chunkRows, int compression)
{
    constexpr hsize_t maxChunkBytes = 1024 * 1024;
    hsize_t rowBytes = H5Tget_size(rows.type.file);
    for (const hsize_t components : rows.trailing)
    {
        rowBytes *= components; // never 0: VtkHdfWriter::write rejects such a field
    }
    const hsize_t chunkRowLimit = std::max<hsize_t>(maxChunkBytes / rowBytes, 1);
    const Dims chunk = withRows(std::min(chunkRows, chunkRowLimit), rows.trailing);
    Handle creation(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, "dataset properties");
    checked(H5Pset_chunk(creation.get(), static_cast<int>(chunk.size()), chunk.data()), "chunking");
    // Every row is written right away: filling it first would write it twice.
    checked(H5Pset_fill_time(creation.get(), H5D_FILL_TIME_NEVER), "fill time");
    if (compression > 0)
    {
        // shuffle first: the bytes of like significance side by side deflate far better
        checked(H5Pset_shuffle(creation.get()), "shuffle");
        checked(H5Pset_deflate(creation.get(), static_cast<unsigned>(compression)), "deflate");
    }
    return creation;
}

void writeFixed(hid_t group, const char* name, hid_t transfer, const Rows& rows, int compression)
{
    Handle space = simpleSpace(withRows(rows.total, rows.trailing));
    // a chunk may not exceed a fixed dataset: an empty one stays contiguous, unfiltered
    Handle creation = rows.total > 0 && compression > 0
                        ? chunkedCreation(rows, rows.total, compression)
                        : Handle(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, "dataset properties");
    Handle dataset(
        H5Dcreate2(
            group, name, rows.type.file, space.get(), H5P_DEFAULT, creation.get(), H5P_DEFAULT
        ),
        H5Dclose,
        std::string("create dataset ") + name
    );
    writeRows(dataset.get(), transfer, rows.first, rows);
}

Handle createAppendable(hid_t group, const std::string& name, const Rows& rows, int compression)
{
    constexpr hsize_t minChunkRows = 64;
    const Dims maxShape = withRows(H5S_UNLIMITED, rows.trailing);
    Handle space = simpleSpace(withRows(rows.total, rows.trailing), maxShape.data());
    Handle creation = chunkedCreation(rows, std::max(rows.total, minChunkRows), compression);
    return Handle(
        H5Dcreate2(
            group,
            name.c_str(),
            rows.type.file,
            space.get(),
            H5P_DEFAULT,
            creation.get(),
            H5P_DEFAULT
        ),
        H5Dclose,
        "create dataset " + name
    );
}

hsize_t rowsIn(hid_t dataset)
{
    Handle space(H5Dget_space(dataset), H5Sclose, "dataset space");
    const int rank = checked(H5Sget_simple_extent_ndims(space.get()), "dataset rank");
    Dims shape(static_cast<std::size_t>(rank));
    checked(H5Sget_simple_extent_dims(space.get(), shape.data(), nullptr), "dataset shape");
    return shape[0];
}

bool exists(hid_t group, const std::string& name)
{
    return checked(H5Lexists(group, name.c_str(), H5P_DEFAULT), "look up " + name) > 0;
}

// Every row of group/name, read by every rank (small datasets: steps, part sizes).
template<class Scalar>
std::vector<Scalar> readAll(hid_t group, const std::string& name, hid_t memoryType, hid_t transfer)
{
    Handle dataset(H5Dopen2(group, name.c_str(), H5P_DEFAULT), H5Dclose, "open dataset " + name);
    Handle space(H5Dget_space(dataset.get()), H5Sclose, "dataset space");
    const auto n = checked(H5Sget_simple_extent_npoints(space.get()), "dataset size");
    std::vector<Scalar> values(static_cast<std::size_t>(n));
    if (n > 0)
    {
        checked(
            H5Dread(dataset.get(), memoryType, H5S_ALL, H5S_ALL, transfer, values.data()),
            "read " + name
        );
    }
    return values;
}

// Cut the resizable dataset group/name to its first `rows` rows.
void shrink(hid_t group, const std::string& name, hsize_t rows)
{
    Handle dataset(H5Dopen2(group, name.c_str(), H5P_DEFAULT), H5Dclose, "open dataset " + name);
    Handle space(H5Dget_space(dataset.get()), H5Sclose, "dataset space");
    const int rank = checked(H5Sget_simple_extent_ndims(space.get()), "dataset rank");
    Dims shape(static_cast<std::size_t>(rank));
    checked(H5Sget_simple_extent_dims(space.get(), shape.data(), nullptr), "dataset shape");
    shape[0] = std::min(shape[0], rows);
    checked(H5Dset_extent(dataset.get(), shape.data()), "shrink dataset " + name);
}

std::vector<std::string> memberNames(hid_t group)
{
    H5G_info_t info;
    checked(H5Gget_info(group, &info), "group info");
    std::vector<std::string> names;
    for (hsize_t i = 0; i < info.nlinks; ++i)
    {
        const auto size = checked(
            H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT),
            "member name"
        );
        std::string name(static_cast<std::size_t>(size) + 1, '\0');
        H5Lget_name_by_idx(
            group, ".", H5_INDEX_NAME, H5_ITER_INC, i, name.data(), name.size(), H5P_DEFAULT
        );
        name.resize(static_cast<std::size_t>(size));
        names.push_back(name);
    }
    return names;
}

// Append `rows` to the resizable dataset group/name, created on first use (deflated at
// `compression`); its earlier row count. An existing dataset keeps its type and filters.
hsize_t
appendRows(hid_t group, const std::string& name, hid_t transfer, const Rows& rows, int compression)
{
    if (!exists(group, name))
    {
        Handle dataset = createAppendable(group, name, rows, compression);
        writeRows(dataset.get(), transfer, rows.first, rows);
        return 0;
    }
    Handle dataset(H5Dopen2(group, name.c_str(), H5P_DEFAULT), H5Dclose, "open dataset " + name);
    const hsize_t start = rowsIn(dataset.get());
    const Dims extended = withRows(start + rows.total, rows.trailing);
    checked(H5Dset_extent(dataset.get(), extended.data()), "extend dataset " + name);
    writeRows(dataset.get(), transfer, start + rows.first, rows);
    return start;
}

// One value is a scalar attribute, several a 1-D one; an existing attribute is overwritten.
void setIntAttribute(hid_t object, const char* name, const std::vector<std::int64_t>& values)
{
    const std::string label = std::string("attribute ") + name;
    if (checked(H5Aexists(object, name), label) == 0)
    {
        const hsize_t size = values.size();
        Handle space(
            values.size() == 1 ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &size, nullptr),
            H5Sclose,
            label
        );
        Handle created(
            H5Acreate2(object, name, H5T_STD_I64LE, space.get(), H5P_DEFAULT, H5P_DEFAULT),
            H5Aclose,
            label
        );
    }
    Handle attribute(H5Aopen(object, name, H5P_DEFAULT), H5Aclose, label);
    checked(H5Awrite(attribute.get(), H5T_NATIVE_INT64, values.data()), label);
}

void writeType(hid_t root)
{
    const std::string kind = "UnstructuredGrid";
    Handle type(H5Tcopy(H5T_C_S1), H5Tclose, "string type");
    checked(H5Tset_size(type.get(), kind.size()), "string size");
    checked(H5Tset_strpad(type.get(), H5T_STR_NULLPAD), "string padding");
    Handle space(H5Screate(H5S_SCALAR), H5Sclose, "attribute space");
    Handle attribute(
        H5Acreate2(root, "Type", type.get(), space.get(), H5P_DEFAULT, H5P_DEFAULT),
        H5Aclose,
        "create attribute Type"
    );
    checked(H5Awrite(attribute.get(), type.get(), kind.data()), "write Type");
}

// The rows of a field of `rowSize` values per row; std::invalid_argument for a zero component.
std::size_t rowSize(const std::vector<std::size_t>& components, const std::string& name)
{
    const std::size_t size =
        std::accumulate(components.begin(), components.end(), std::size_t {1}, std::multiplies<>());
    if (size == 0)
    {
        throw std::invalid_argument("VTKHDF: field " + name + " has a zero component dimension");
    }
    return size;
}

} // namespace

struct VtkHdfWriter::Impl
{
    Impl(std::string path, const VtkMesh& mesh, const VtkHdfOptions& options)
        : path_(std::move(path)), ranks_(options), polyhedra_(mesh.faces.has_value()),
          compression_(validCompression(options.compression)),
          precisionBits_(validBits(options.precisionBits))
    {
        local_ = {
            static_cast<std::int64_t>(mesh.points.size() / 3),
            static_cast<std::int64_t>(mesh.cellTypes.size()),
            static_cast<std::int64_t>(mesh.connectivity.size()),
            static_cast<std::int64_t>(mesh.offsets.size())
        };
        if (mesh.faces)
        {
            local_[4] = static_cast<std::int64_t>(mesh.faces->connectivity.size());
            local_[5] = static_cast<std::int64_t>(mesh.faces->offsets.size());
            local_[6] = static_cast<std::int64_t>(mesh.faces->cellFaces.size());
            local_[7] = static_cast<std::int64_t>(mesh.faces->cellOffsets.size());
        }
        const bool bad = mesh.points.size() % 3 != 0 || local_[3] != local_[1] + 1
                      || (mesh.faces && (local_[5] < 1 || local_[7] != local_[1] + 1));
        if (ranks_.anyRank(bad))
        {
            throw std::invalid_argument(
                "VTKHDF: a mesh needs 3 coordinates per point, an offset per cell plus one "
                "and, with polyhedra, a face offset more than faces and a cell offset per cell "
                "plus one (on every rank)"
            );
        }
        std::tie(before_, total_) = ranks_.beforeAndTotal(local_);
        // every rank must take the same branch: the file operations are collective
        const bool found = ranks_.rank() == 0 && std::filesystem::exists(path_);
        if (options.restartTime && ranks_.anyRank(found))
        {
            keepUntil(*options.restartTime);
            return;
        }
        create(mesh);
    }

    void write(
        double time,
        const std::vector<VtkHdfField>& pointData,
        const std::vector<VtkHdfField>& cellData
    )
    {
        checkRows(pointData, 0);
        checkRows(cellData, 1);
        Handle access = ranks_.fileAccess();
        Handle transfer = ranks_.transfer();
        Handle file(H5Fopen(path_.c_str(), H5F_ACC_RDWR, access.get()), H5Fclose, "open " + path_);
        {
            Handle root = openGroup(file.get(), "VTKHDF");
            Handle steps = openGroup(root.get(), "Steps");
            const std::int64_t parts = ranks_.size();
            const std::int64_t zero = 0; // one static mesh: every step reads the same parts
            appendShared(steps.get(), "Values", transfer.get(), realType(), time);
            appendShared(steps.get(), "NumberOfParts", transfer.get(), integerType(), parts);
            for (const char* name : {"PartOffsets", "PointOffsets", "CellOffsets"})
            {
                appendShared(steps.get(), name, transfer.get(), integerType(), zero);
            }
            if (polyhedra_)
            {
                for (const char* name :
                     {"FaceConnectivityOffsets", "FaceOffsetsOffsets", "PolyhedronToFaceIdOffsets"})
                {
                    appendShared(steps.get(), name, transfer.get(), integerType(), zero);
                }
            }
            appendShared(
                steps.get(), "ConnectivityIdOffsets", transfer.get(), integerType(), zero, Dims {1}
            );
            for (const VtkHdfField& field : pointData)
            {
                appendField(root.get(), steps.get(), transfer.get(), 0, field);
            }
            for (const VtkHdfField& field : cellData)
            {
                appendField(root.get(), steps.get(), transfer.get(), 1, field);
            }
            Handle values(H5Dopen2(steps.get(), "Values", H5P_DEFAULT), H5Dclose, "open Values");
            const auto nSteps = static_cast<std::int64_t>(rowsIn(values.get()));
            setIntAttribute(steps.get(), "NSteps", {nSteps});
        }
        file.close("close " + path_);
        times_.push_back(time);
    }

    void create(const VtkMesh& mesh)
    {
        Handle access = ranks_.fileAccess();
        Handle transfer = ranks_.transfer();
        Handle file(
            H5Fcreate(path_.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, access.get()),
            H5Fclose,
            "create " + path_
        );
        {
            Handle root = createGroup(file.get(), "VTKHDF");
            // 2.8: the version VTK 9.7's own writer gives a file with polyhedra
            setIntAttribute(root.get(), "Version", {2, polyhedra_ ? 8 : 1});
            writeType(root.get());
            writePartSizes(root.get(), transfer.get());
            const hid_t group = root.get();
            const hid_t rows = transfer.get();
            const int level = compression_;
            writeFixed(group, "Points", rows, meshRows(mesh.points, 0, realType(), {3}), level);
            writeFixed(
                group, "Connectivity", rows, meshRows(mesh.connectivity, 2, integerType()), level
            );
            writeFixed(group, "Offsets", rows, meshRows(mesh.offsets, 3, integerType()), level);
            writeFixed(group, "Types", rows, meshRows(mesh.cellTypes, 1, byteType()), level);
            if (mesh.faces)
            {
                const VtkPolyhedronFaces& faces = *mesh.faces;
                writeFixed(
                    group,
                    "FaceConnectivity",
                    rows,
                    meshRows(faces.connectivity, 4, integerType()),
                    level
                );
                writeFixed(
                    group, "FaceOffsets", rows, meshRows(faces.offsets, 5, integerType()), level
                );
                writeFixed(
                    group,
                    "PolyhedronToFaces",
                    rows,
                    meshRows(faces.cellFaces, 6, integerType()),
                    level
                );
                writeFixed(
                    group,
                    "PolyhedronOffsets",
                    rows,
                    meshRows(faces.cellOffsets, 7, integerType()),
                    level
                );
            }
            createGroup(root.get(), "PointData");
            createGroup(root.get(), "CellData");
            Handle steps = createGroup(root.get(), "Steps");
            setIntAttribute(steps.get(), "NSteps", {0});
            createGroup(steps.get(), "PointDataOffsets");
            createGroup(steps.get(), "CellDataOffsets");
        }
        file.close("close " + path_);
    }

    // Continue the existing file: drop its steps after `time`, keep the rest.
    void keepUntil(double time)
    {
        Handle access = ranks_.fileAccess();
        Handle transfer = ranks_.transfer();
        Handle file(H5Fopen(path_.c_str(), H5F_ACC_RDWR, access.get()), H5Fclose, "open " + path_);
        {
            Handle root = openGroup(file.get(), "VTKHDF");
            checkSameMesh(root.get(), transfer.get());
            Handle steps = openGroup(root.get(), "Steps");
            std::vector<double> values;
            if (exists(steps.get(), "Values"))
            {
                values = readAll<double>(steps.get(), "Values", H5T_NATIVE_DOUBLE, transfer.get());
            }
            // a step at the restart time, as its time directory names it, is kept
            const double last = time + 1e-12 * std::max(1.0, std::abs(time));
            const auto kept = static_cast<std::size_t>(
                std::find_if(values.begin(), values.end(), [last](double t) { return t > last; })
                - values.begin()
            );
            for (const char* name : stepRows)
            {
                if (exists(steps.get(), name))
                {
                    shrink(steps.get(), name, kept);
                }
            }
            for (std::size_t kind = 0; kind < dataGroups.size(); ++kind)
            {
                keepData(root.get(), steps.get(), kind, kept, transfer.get());
            }
            setIntAttribute(steps.get(), "NSteps", {static_cast<std::int64_t>(kept)});
            times_.assign(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(kept));
        }
        file.close("close " + path_);
    }

    // Each field's data up to the start of the first dropped step.
    void keepData(hid_t root, hid_t steps, std::size_t kind, std::size_t kept, hid_t transfer) const
    {
        Handle data = openGroup(root, dataGroups[kind]);
        Handle offsets = openGroup(steps, offsetGroups[kind]);
        for (const std::string& name : memberNames(offsets.get()))
        {
            const auto starts =
                readAll<std::int64_t>(offsets.get(), name, H5T_NATIVE_INT64, transfer);
            if (kept < starts.size())
            {
                shrink(data.get(), name, static_cast<hsize_t>(starts[kept]));
                shrink(offsets.get(), name, kept);
            }
        }
    }

    // std::invalid_argument on every rank unless the file has this mesh's parts.
    void checkSameMesh(hid_t root, hid_t transfer) const
    {
        const auto points =
            readAll<std::int64_t>(root, "NumberOfPoints", H5T_NATIVE_INT64, transfer);
        const auto cells = readAll<std::int64_t>(root, "NumberOfCells", H5T_NATIVE_INT64, transfer);
        const auto rank = static_cast<std::size_t>(ranks_.rank());
        const bool same = points.size() == static_cast<std::size_t>(ranks_.size())
                       && points[rank] == local_[0] && cells[rank] == local_[1]
                       && exists(root, "FaceConnectivity") == polyhedra_;
        if (ranks_.anyRank(!same))
        {
            throw std::invalid_argument(
                "VTKHDF: " + path_
                + " holds another mesh (other parts, points, cells or polyhedra); remove it to "
                  "start the file anew"
            );
        }
    }

    // std::invalid_argument on every rank unless each field has a row per point (cell).
    void checkRows(const std::vector<VtkHdfField>& fields, std::size_t kind) const
    {
        bool bad = false;
        for (const VtkHdfField& field : fields)
        {
            const std::size_t size = rowSize(field.components, field.name);
            bad = bad || field.values.size() != size * static_cast<std::size_t>(local_[kind]);
        }
        if (ranks_.anyRank(bad))
        {
            throw std::invalid_argument(
                std::string("VTKHDF: a field of the ") + (kind == 0 ? "point" : "cell")
                + " data has not a row per " + (kind == 0 ? "point" : "cell") + " on every rank"
            );
        }
    }

    template<class Scalar>
    Rows meshRows(
        std::span<const Scalar> values, std::size_t column, DataType type, Dims trailing = {}
    ) const
    {
        return {
            type,
            std::move(trailing),
            static_cast<hsize_t>(total_[column]),
            static_cast<hsize_t>(before_[column]),
            static_cast<hsize_t>(local_[column]),
            values.data()
        };
    }

    void writePartSizes(hid_t root, hid_t transfer)
    {
        const auto nParts = static_cast<hsize_t>(ranks_.size());
        const auto rank = static_cast<hsize_t>(ranks_.rank());
        const std::array<const char*, 3> names {
            "NumberOfPoints", "NumberOfCells", "NumberOfConnectivityIds"
        };
        for (std::size_t i = 0; i < names.size(); ++i)
        {
            const Rows sizes {integerType(), {}, nParts, rank, 1, &local_[i]};
            writeFixed(root, names[i], transfer, sizes, 0);
        }
        if (!polyhedra_)
        {
            return;
        }
        // the faces of the part, its face connectivity ids and its polyhedron-to-face ids
        faceSizes_ = {local_[5] - 1, local_[4], local_[6]};
        const std::array<const char*, 3> faceNames {
            "NumberOfFaces", "NumberOfFaceConnectivityIds", "NumberOfPolyhedronToFaceIds"
        };
        for (std::size_t i = 0; i < faceNames.size(); ++i)
        {
            const Rows sizes {integerType(), {}, nParts, rank, 1, &faceSizes_[i]};
            writeFixed(root, faceNames[i], transfer, sizes, 0);
        }
    }

    // One row every rank agrees on, written by rank 0.
    template<class Scalar>
    void appendShared(
        hid_t group,
        const std::string& name,
        hid_t transfer,
        DataType type,
        const Scalar& value,
        const Dims& trailing = {}
    ) const
    {
        const hsize_t mine = ranks_.rank() == 0 ? 1 : 0;
        appendRows(group, name, transfer, {type, trailing, 1, 0, mine, &value}, 0);
    }

    // The bits of group/name's values: an existing (continued) field keeps its own.
    int storedBits(hid_t group, const std::string& name) const
    {
        if (!exists(group, name))
        {
            return precisionBits_;
        }
        Handle dataset(
            H5Dopen2(group, name.c_str(), H5P_DEFAULT), H5Dclose, "open dataset " + name
        );
        Handle type(H5Dget_type(dataset.get()), H5Tclose, "type of " + name);
        return static_cast<int>(8 * H5Tget_size(type.get()));
    }

    void appendField(
        hid_t root, hid_t steps, hid_t transfer, std::size_t kind, const VtkHdfField& field
    ) const
    {
        Handle data = openGroup(root, dataGroups[kind]);
        Handle offsets = openGroup(steps, offsetGroups[kind]);
        const Narrowed stored(field.values, storedBits(data.get(), field.name));
        const Rows rows {
            stored.type(),
            Dims(field.components.begin(), field.components.end()),
            static_cast<hsize_t>(total_[kind]),
            static_cast<hsize_t>(before_[kind]),
            static_cast<hsize_t>(local_[kind]),
            stored.data()
        };
        const auto start = static_cast<std::int64_t>(
            appendRows(data.get(), field.name, transfer, rows, compression_)
        );
        appendShared(offsets.get(), field.name, transfer, integerType(), start);
    }

    std::string path_;
    Ranks ranks_;
    bool polyhedra_;
    int compression_;
    int precisionBits_;
    Counts local_ {};
    Counts before_ {};
    Counts total_ {};
    std::array<std::int64_t, 3> faceSizes_ {};
    std::vector<double> times_;
};

VtkHdfWriter::VtkHdfWriter(std::string path, const VtkMesh& mesh, const VtkHdfOptions& options)
{
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr); // errors become exceptions, not stderr
    impl_ = std::make_unique<Impl>(std::move(path), mesh, options);
}

VtkHdfWriter::~VtkHdfWriter() = default;

VtkHdfWriter::VtkHdfWriter(VtkHdfWriter&&) noexcept = default;

VtkHdfWriter& VtkHdfWriter::operator=(VtkHdfWriter&&) noexcept = default;

void VtkHdfWriter::write(
    double time, const std::vector<VtkHdfField>& pointData, const std::vector<VtkHdfField>& cellData
)
{
    impl_->write(time, pointData, cellData);
}

const std::vector<double>& VtkHdfWriter::times() const { return impl_->times_; }

} // namespace NeoN::io
