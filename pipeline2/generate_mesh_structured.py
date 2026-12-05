"""Build a structured mesh of the MOBY phantom (DOLFINx port).

Port of ``pipeline2/generate_mesh_structured.py``.

Legacy -> DOLFINx mapping:

* ``dolfin.BoxMesh.create``          -> :func:`dolfinx.mesh.create_box`
* ``dolfin.SubMesh``                 -> :func:`dolfinx.mesh.create_submesh`
* ``hippylib.numpy2MeshFunction``    -> :func:`mobyx.numpy2MeshTags`
* ``MeshFunction`` written to XDMF   -> ``MeshTags`` via ``write_meshtags``

Cell type
---------
``--cell-type tetrahedron`` (the default) splits every voxel into six
tetrahedra, which is what the rest of the pipeline has always been given.
``--cell-type hexahedron`` keeps one cell per voxel instead.

The two meshes have the *same vertices*; only the connectivity differs.  So the
hexahedral mesh carries the same number of P1/Q1 degrees of freedom while
holding about six times fewer cells, which makes cell-wise data (the labels, the
DG0 optical properties) six times smaller and assembly correspondingly cheaper.
It is also the honest shape for this geometry: the phantom is a voxel grid, and
a hexahedron is a voxel.

What it costs: Q1 on a hexahedron is trilinear rather than linear, so it is not
the same discretisation, and a mesh that is deformed by the motion model is no
longer guaranteed to have planar faces.  Treat a switch of cell type as a change
of forward model, not a free optimisation -- it needs the same re-validation any
other such change would.

.. note::

   The box spans only the cropped slab ``[zmin*hz, zmax*hz]``, so z is divided
   into ``zmax - zmin`` cells, keeping them the same size as in x and y.
"""

import argparse
import sys
import os

import h5py
import numpy as np
import scipy.ndimage
from mpi4py import MPI

from dolfinx import mesh as dmesh
from dolfinx.io import XDMFFile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.environ.get("MOBYX_BASE_DIR", os.path.join(_HERE, "..")))
import mobyx  # noqa: E402


CELL_TYPES = {
    "tetrahedron": dmesh.CellType.tetrahedron,
    "hexahedron": dmesh.CellType.hexahedron,
}


def generate_structured_mesh(input_fname, output_fname, z_bnds,
                             cell_type="tetrahedron", comm=MPI.COMM_WORLD):
    try:
        cell = CELL_TYPES[cell_type]
    except KeyError:
        raise ValueError(
            f"cell_type must be one of {sorted(CELL_TYPES)}, got {cell_type!r}"
        ) from None

    with h5py.File(input_fname, "r") as fid:
        data_set = fid["/phantom"]
        h = np.asarray(data_set.attrs["spacing"], dtype=np.float64)
        data = data_set[:, :, :].astype(np.int32)

    geo_dim = len(data.shape)
    assert geo_dim == 3
    if comm.rank == 0:
        print("(nx, ny, nz) = ({0}, {1}, {2})".format(*data.shape))

    z_bnds_mm = [z_bnds[0] * h[2], z_bnds[1] * h[2]]

    # z is divided over the cropped slab only, so that cells stay isotropic.
    divisions = [data.shape[0], data.shape[1], int(z_bnds[1] - z_bnds[0])]

    outer_mesh = dmesh.create_box(
        comm,
        [
            np.array([0.0, 0.0, z_bnds_mm[0]]),
            np.array(
                [data.shape[0] * h[0], data.shape[1] * h[1], z_bnds_mm[1]]
            ),
        ],
        divisions,
        cell_type=cell,
    )

    np_mask = data > 0

    eroded_mask = scipy.ndimage.binary_erosion(np_mask, iterations=1)
    data[np.logical_xor(np_mask, eroded_mask)] = 2  # Skin label

    # Keep the cells whose midpoint falls inside the phantom.
    tdim = outer_mesh.topology.dim
    n_local = outer_mesh.topology.index_map(tdim).size_local
    cells = np.arange(n_local, dtype=np.int32)
    midpoints = dmesh.compute_midpoints(outer_mesh, tdim, cells)

    idx = np.floor(midpoints[:, :3] / h[:3]).astype(np.int64)
    for d in range(3):
        np.clip(idx[:, d], 0, np_mask.shape[d] - 1, out=idx[:, d])
    inside = np_mask[idx[:, 0], idx[:, 1], idx[:, 2]]

    msh = dmesh.create_submesh(outer_mesh, tdim, cells[inside])[0]

    c_labels = mobyx.numpy2MeshTags(msh, h, data, name="c_labels")

    n_cells = msh.comm.allreduce(msh.topology.index_map(tdim).size_local, op=MPI.SUM)
    n_verts = msh.comm.allreduce(msh.topology.index_map(0).size_local, op=MPI.SUM)
    if comm.rank == 0:
        print("Cell type: ", cell_type)
        print("Number of elements: ", n_cells)
        print("Number of vertices: ", n_verts)

    msh.topology.create_connectivity(tdim, tdim)
    with XDMFFile(msh.comm, output_fname, "w") as fid:
        fid.write_mesh(msh)
        fid.write_meshtags(c_labels, msh.geometry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate structured mesh", fromfile_prefix_chars="@"
    )
    parser.add_argument("-f", "--fname", default="phantom_anatomy_0.h5")
    parser.add_argument("-o", "--output", default="moby_mesh.xdmf")
    parser.add_argument("--zmin", default=140, type=int)
    parser.add_argument("--zmax", default=410, type=int)
    parser.add_argument("--cell-type", default="tetrahedron",
                        choices=sorted(CELL_TYPES),
                        help="six tets per voxel, or one hexahedron per voxel")

    cl_args = parser.parse_args()
    generate_structured_mesh(
        cl_args.fname, cl_args.output, [cl_args.zmin, cl_args.zmax],
        cell_type=cl_args.cell_type,
    )
