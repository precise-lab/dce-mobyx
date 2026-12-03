"""Build a structured tetrahedral mesh of the MOBY phantom (DOLFINx port).

Port of ``pipeline2/generate_mesh_structured.py``.

Legacy -> DOLFINx mapping:

* ``dolfin.BoxMesh.create``          -> :func:`dolfinx.mesh.create_box`
* ``dolfin.SubMesh``                 -> :func:`dolfinx.mesh.create_submesh`
* ``hippylib.numpy2MeshFunction``    -> :func:`mobyx.numpy2MeshTags`
* ``MeshFunction`` written to XDMF   -> ``MeshTags`` via ``write_meshtags``

.. note::

   The z-division count is carried over from the legacy script unchanged, and
   it is worth a look.  The box spans only the cropped slab
   ``[zmin*hz, zmax*hz]`` but is still divided into ``data.shape[2]`` cells, so
   the cells are much finer in z than in x/y (the earlier ``pipeline/`` version
   meshed the *full* z extent, where ``data.shape`` was the consistent choice).
   For isotropic cells the division count should be
   ``(nx, ny, zmax - zmin)``.  Changing it alters the discretisation of every
   downstream result, so it is left as-is here; pass ``--isotropic-z`` to opt in.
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


def generate_structured_mesh(
    input_fname, output_fname, z_bnds, isotropic_z=False, comm=MPI.COMM_WORLD
):
    with h5py.File(input_fname, "r") as fid:
        data_set = fid["/phantom"]
        h = np.asarray(data_set.attrs["spacing"], dtype=np.float64)
        data = data_set[:, :, :].astype(np.int32)

    geo_dim = len(data.shape)
    assert geo_dim == 3
    if comm.rank == 0:
        print("(nx, ny, nz) = ({0}, {1}, {2})".format(*data.shape))

    z_bnds_mm = [z_bnds[0] * h[2], z_bnds[1] * h[2]]

    if isotropic_z:
        divisions = [data.shape[0], data.shape[1], int(z_bnds[1] - z_bnds[0])]
    else:
        divisions = list(data.shape)

    outer_mesh = dmesh.create_box(
        comm,
        [
            np.array([0.0, 0.0, z_bnds_mm[0]]),
            np.array(
                [data.shape[0] * h[0], data.shape[1] * h[1], z_bnds_mm[1]]
            ),
        ],
        divisions,
        cell_type=dmesh.CellType.tetrahedron,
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
    parser.add_argument(
        "--isotropic-z",
        action="store_true",
        help="Divide z by (zmax - zmin) instead of data.shape[2]; see module docstring.",
    )

    cl_args = parser.parse_args()
    generate_structured_mesh(
        cl_args.fname,
        cl_args.output,
        [cl_args.zmin, cl_args.zmax],
        isotropic_z=cl_args.isotropic_z,
    )
