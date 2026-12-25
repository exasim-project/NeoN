// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <vector>

#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/vector/vectorTypeDefs.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/scalar.hpp"

namespace NeoN
{

/**
 * @brief The processor faces of a rank-local mesh, one patch per neighbour rank.
 *
 * A processor face is an internal face of the global mesh cut by the partitioning. The rank-local
 * mesh stores it as an internal face whose neighbour is a ghost cell: processor face g is the face
 * nInternalFaces + g, its owner the local cell and its neighbour the ghost cell nCells + g. The
 * face normal points out of the owner, so a face flux on it is oriented from the owner to the
 * ghost cell like on any internal face.
 */
struct ProcessorPatches
{
    /** @brief patch p holds the processor faces [offset[p], offset[p + 1]) */
    std::vector<localIdx> offset {0};

    /** @brief the MPI rank of the neighbour of each patch */
    std::vector<localIdx> neighbourRank {};

    /**
     * @brief whether the mesh is one part of a mesh decomposed over the ranks of the communicator
     *
     * Every part takes part in the collective calls, also one without processor faces or cells,
     * so this is set where the decomposition is known, not derived from the local faces.
     */
    bool distributed {false};

    localIdx nProcFaces() const { return offset.back(); }

    localIdx nPatches() const { return static_cast<localIdx>(neighbourRank.size()); }
};

/**
 * @brief Interpolation and snGrad geometry of the processor faces, nProcFaces() entries each.
 *
 * Optional: given, the geometry scheme takes these values for the processor faces, e.g. the
 * values of OpenFOAM's processorFvPatch; otherwise it computes them from the ghost cell centres
 * like on the internal faces.
 */
struct ProcessorFaceGeometry
{
    scalarVector weights;
    scalarVector nonOrthDeltaCoeffs;
    vectorVector nonOrthCorrectionVectors;
};

/**
 * @class UnstructuredMesh
 * @brief Represents an unstructured mesh in NeoN.
 *
 * The UnstructuredMesh class stores the data and provides access to the
 * properties of an unstructured mesh. It contains information such as mesh
 * points, cell volumes, cell centers, face areas, face centers, face owner
 * cells, face neighbour cells, and boundary information. It also provides
 * methods to retrieve the number of cells, internal faces, boundary faces,
 * boundaries, and faces in the mesh. Additionally, it includes a boundary mesh
 * and a stencil data base. The executor is used to run parallel operations on
 * the mesh.
 *
 * Faces are ordered [internal | processor | physical boundary]: the face arrays (owners, normals,
 * centres, areas) start with the nInternalFaces() rank-internal faces, followed by the
 * nProcFaces() processor faces, see ProcessorPatches; they may end with the physical boundary
 * faces, whose data the boundary mesh holds. The neighbour list covers the internal and the
 * processor faces, the neighbour of processor face g is the ghost cell nCells() + g.
 */
class UnstructuredMesh
{
public:

    /**
     * @brief Constructor for the UnstructuredMesh class.
     *
     * @param exec
     * @param points The field of mesh points.
     * @param cellVolumes The field of cell volumes in the mesh.
     * @param cellCenters The field of cell centers in the mesh.
     * @param faceNormals The field of face normal vectors.
     * @param faceCenters The field of face centers.
     * @param faceAreas The field of face areas.
     * @param faceOwners The list of labels of face owner cells.
     * @param faceNeighbors The list of labels of face neighbor cells.
     * @param boundaryMesh The boundary mesh.
     * @param procPatches The processor faces, see ProcessorPatches.
     * @param procGeometry The optional geometry of the processor faces.
     */
    UnstructuredMesh(
        Executor exec,
        vectorVector points,
        scalarVector cellVolumes,
        vectorVector cellCenters,
        vectorVector faceNormals,
        vectorVector faceCenters,
        scalarVector faceAreas,
        labelVector faceOwners,
        labelVector faceNeighbors,
        BoundaryMesh boundaryMesh,
        ProcessorPatches procPatches = {},
        std::optional<ProcessorFaceGeometry> procGeometry = std::nullopt
    );

    /**
     * @brief Constructor for the UnstructuredMesh class.
     * @note executor is determined from faceOwners
     *
     * @param points The field of mesh points.
     * @param cellVolumes The field of cell volumes in the mesh.
     * @param cellCenters The field of cell centers in the mesh.
     * @param faceNormals The field of face normal vectors.
     * @param faceCenters The field of face centers.
     * @param faceAreas The field of face areas.
     * @param faceOwners The list of labels of face owner cells.
     * @param faceNeighbors The list of labels of face neighbor cells.
     * @param boundaryMesh The boundary mesh.
     */
    UnstructuredMesh(
        vectorVector points,
        scalarVector cellVolumes,
        vectorVector cellCenters,
        vectorVector faceNormals,
        vectorVector faceCenters,
        scalarVector faceAreas,
        labelVector faceOwners,
        labelVector faceNeighbors,
        BoundaryMesh boundaryMesh,
        ProcessorPatches procPatches = {},
        std::optional<ProcessorFaceGeometry> procGeometry = std::nullopt
    );

    /**
     * @brief Get the field of mesh points.
     *
     * @return The field of mesh points.
     */
    const vectorVector& points() const { return points_; }
    vectorVector& points() { return points_; }

    /**
     * @brief Get the field of cell volumes in the mesh.
     *
     * @return The field of cell volumes in the mesh.
     */
    const scalarVector& cellVolumes() const { return cellVolumes_; }
    scalarVector& cellVolumes() { return cellVolumes_; }

    /**
     * @brief Get the field of cell centers in the mesh.
     *
     * @return The field of cell centers in the mesh.
     */
    const vectorVector& cellCenters() const { return cellCenters_; }
    vectorVector& cellCenters() { return cellCenters_; }

    /**
     * @brief Get the field of face centers.
     *
     * @return The field of face centers.
     */
    const vectorVector& faceCenters() const { return faceCenters_; }
    vectorVector& faceCenters() { return faceCenters_; }

    /**
     * @brief Get the field of face normal vectors.
     *
     * @return The field of face normal vectors.
     */
    const vectorVector& faceNormals() const { return faceNormals_; }
    vectorVector& faceNormals() { return faceNormals_; }

    /**
     * @brief Get the field of face areas.
     *
     * @return The field of face areas.
     */
    const scalarVector& faceAreas() const { return faceAreas_; }
    scalarVector& faceAreas() { return faceAreas_; }

    /**
     * @brief Get the list of labels of face owner cells.
     *
     * @return The list of labels of face owner cells.
     */
    const labelVector& faceOwners() const { return faceOwners_; }
    labelVector& faceOwners() { return faceOwners_; }

    /**
     * @brief Get the list of labels of face neighbor cells.
     *
     * @return The list of labels of face neighbor cells.
     */
    const labelVector& faceNeighbors() const { return faceNeighbors_; }
    labelVector& faceNeighbors() { return faceNeighbors_; }

    /**
     * @brief Get the number of cells in the mesh.
     *
     * @return The number of cells in the mesh.
     */
    sizeType nCells() const { return nCells_; }

    /**
     * @brief Get the number of rank-internal faces in the mesh, without the processor faces.
     *
     * @return The number of internal faces in the mesh.
     */
    sizeType nInternalFaces() const { return nInternalFaces_; }

    /**
     * @brief Get the number of processor faces, the faces after the internal faces whose
     * neighbour is a ghost cell. Returns 0 for single-process runs.
     */
    sizeType nProcFaces() const { return static_cast<sizeType>(procPatches_.nProcFaces()); }

    /**
     * @brief Get the number of internal plus processor faces: the faces with a neighbour, and the
     * size of a surface field's internal vector.
     */
    sizeType nInternalAndProcFaces() const { return nInternalFaces() + nProcFaces(); }

    /** @brief Get the processor patches, see ProcessorPatches */
    const ProcessorPatches& procPatches() const { return procPatches_; }

    /** @brief Get the geometry of the processor faces, if given at construction */
    const std::optional<ProcessorFaceGeometry>& procGeometry() const { return procGeometry_; }

    /**
     * @brief Whether the mesh is one part of a decomposed mesh, see ProcessorPatches::distributed.
     * Decides the collective calls: the same on all ranks, unlike nProcFaces() > 0.
     */
    bool isDistributed() const { return procPatches_.distributed; }

    /**
     * @brief Get the number of boundary faces in the mesh.
     *
     * @return The number of boundary faces in the mesh.
     */
    sizeType nBoundaryFaces() const { return boundaryMesh_.nBoundaryFaces(); }

    /**
     * @brief Get the total number of faces including boundary and processor faces in the mesh.
     *
     * @return The  total number of faces in the mesh.
     */
    sizeType nTotalFaces() const { return nInternalAndProcFaces() + nBoundaryFaces(); }

    /**
     * @brief Get the number of boundaries patches in the mesh.
     *
     * @return The number of boundaries in the mesh.
     */
    sizeType nBoundaries() const { return boundaryMesh_.nBoundaries(); }

    /**
     * @brief Get the number of ghost cells, the cells of other ranks a volume field stores behind
     * its owned cells.
     *
     * One ghost per processor face: ghost g is the neighbour of processor face g, the cell
     * nCells() + g. Returns 0 for single-process runs.
     */
    sizeType nGhostCells() const { return nProcFaces(); }

    /**
     * @brief the offset local cellIds for the global mesh.
     *
     * @return the global offset
     */
    localIdx globalOffset() const { return globalOffset_; }

    /**
     * @brief Get the boundary mesh.
     *
     * @return The boundary mesh.
     */
    const BoundaryMesh& boundaryMesh() const { return boundaryMesh_; }
    BoundaryMesh& boundaryMesh() { return boundaryMesh_; }

    /**
     * @brief Get the stencil data base.
     *
     * @return The stencil data base.
     */
    Dictionary& stencilDB() const { return stencilDataBase_; }

    /**
     * @brief Get the executor.
     *
     * @return The executor.
     */
    const Executor& exec() const { return exec_; }

private:

    /**
     * @brief Executor
     *
     * The executor is used to run parallel operations on the mesh.
     */
    const Executor exec_;

    /**
     * @brief Vector of mesh points.
     */
    vectorVector points_;

    /**
     * @brief Vector of cell volumes in the mesh.
     */
    scalarVector cellVolumes_;

    /**
     * @brief Vector of cell centers in the mesh.
     */
    vectorVector cellCenters_;

    /**
     * @brief Vector of face normal vectors.
     *
     * The face normal vectors are defined as the normal vector to the face
     * with magnitude equal to the face area.
     */
    vectorVector faceNormals_;

    /**
     * @brief Vector of face centers.
     */
    vectorVector faceCenters_;

    /**
     * @brief Vector of face areas.
     */
    scalarVector faceAreas_;

    /**
     * @brief Vector of labels of face owner cells.
     */
    labelVector faceOwners_;

    /**
     * @brief Vector of labels of face neighbor cells.
     */
    labelVector faceNeighbors_;

    /**
     * @brief Number of cells in the mesh.
     */
    sizeType nCells_;

    /**
     * @brief Number of internal faces in the mesh.
     */
    sizeType nInternalFaces_;

    /**
     * @brief Boundary mesh.
     *
     * The boundary mesh is a collection of boundary patches
     * that are used to define boundary conditions in the mesh.
     */
    BoundaryMesh boundaryMesh_;

    /** @brief The processor faces, the faces after the internal faces */
    ProcessorPatches procPatches_;

    std::optional<ProcessorFaceGeometry> procGeometry_;

    //
    localIdx globalOffset_;

    /**
     * @brief Stencil data base.
     *
     * The stencil data base is used to register stencils.
     */
    mutable Dictionary stencilDataBase_;
};

/** @brief creates a mesh containing only a single cell
 * @warn currently this is only a 2D mesh
 *
 * a 2D mesh in 3D space with left, right, top, bottom boundary faces
 * with the centre at (0.5, 0.5, 0.0)
 * left, top, right, bottom faces
 * and four boundaries one left, right, top, bottom
 */
UnstructuredMesh createSingleCellMesh(const Executor exec);

/** @brief A factory function for a 1D uniform mesh
 *
 * A 1D mesh in 3D space in which each cell has a left and a right boundary face.
 * The 1D mesh is aligned with the x coordinate of Cartesian coordinate system.
 */
UnstructuredMesh create1DUniformMesh(const Executor exec, const localIdx nCells, scalar lx = 1.0);

/** @brief A factory function for a 2D uniform mesh (single-layer hex slab)
 *
 * Creates an nx × ny × 1 structured hex mesh on [0,Lx] × [0,Ly] × [0,1].
 * One cell thick in z, the standard quasi-2D finite-volume convention.
 * Four boundary patches: left (x=0), right (x=Lx), bottom (y=0), top (y=Ly)
 */
UnstructuredMesh create2DUniformMesh(
    const Executor exec, localIdx nx, localIdx ny, scalar lx = 1.0, scalar ly = 1.0
);

/** @brief A factory function for a uniform 3D hex mesh
 *
 * Creates an nx × ny × nz structured hex mesh on [0,Lx] × [0,Ly] × [0,Lz].
 * Six boundary patches: left (x=0), right (x=Lx), bottom (y=0), top (y=Ly),
 * front (z=0), back (z=Lz).
 */
UnstructuredMesh create3DUniformMesh(
    const Executor exec,
    localIdx nx,
    localIdx ny,
    localIdx nz,
    scalar lx = 1.0,
    scalar ly = 1.0,
    scalar lz = 1.0
);


#ifdef NF_WITH_MPI_SUPPORT
/** @brief Factory function that builds the local 1D mesh partition for this MPI rank.
 *
 *  Creates a nCells-cell 1D mesh with regular boundary patches on the domain
 *  boundary and processor faces where the partition abuts another rank.
 *  Reads the current rank from the MPI environment.
 */
UnstructuredMesh create1DUniformMeshPart(const Executor exec, const localIdx nCells);

/** @brief Factory function that builds the local 2D mesh partition for a given rank.
 *
 *  Builds the rank-local part of a 2D uniform mesh that is partitioned into a
 *  @p ranksXPart × @p ranksYPart grid of square subdomains, where
 *  @p totalRanks == ranksXPart * ranksXPart and ranksXPart == ranksYPart.
 *  Each part is an nCells × nCells (one cell thick in z) hex slab.  Patches on
 *  the global domain boundary stay regular; patches shared with a neighbouring
 *  partition become processor faces.
 *
 *  Unlike create1DUniformMeshPart the rank is passed explicitly so that a part
 *  can be built for any rank of the @p ranksXPart × @p ranksYPart grid.
 */
UnstructuredMesh create2DUniformMeshPart(
    const Executor exec, const localIdx nCells, const localIdx totalRanks, const localIdx rank
);

/** @brief Factory function that builds the local 2D mesh partition for a given rank,
 *  decomposing only along the x-axis.
 *
 *  Partitions the unit square into @p totalRanks × 1 strips along x.  Each rank
 *  owns an @p nCells × @p nCells (one cell thick in z) hex slab of width
 *  1/@p totalRanks.  The ymin and ymax patches are always regular; xmin is
 *  regular only on rank 0 and xmax only on the last rank — all other x-facing
 *  patches become processor faces.
 *
 *  Unlike create2DUniformMeshPart this variant accepts any @p totalRanks value,
 *  not just perfect squares.
 */
UnstructuredMesh create2DUniformMeshPartX(
    const Executor exec, const localIdx nCells, const localIdx totalRanks, const localIdx rank
);
#endif

} // namespace NeoN
