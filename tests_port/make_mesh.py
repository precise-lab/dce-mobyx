"""Build a tetrahedral mesh of the synthetic phantom as plain points/cells arrays.

Both conda environments load the *same* npz so that legacy-vs-port comparisons
cannot be confounded by dolfin and DOLFINx choosing different diagonals when
they tetrahedralise a box.  Pure numpy -- no FEM library needed.

Each voxel is split into 6 tetrahedra by the Freudenthal/Kuhn subdivision,
which is conforming across neighbouring voxels, and voxels outside the phantom
body are dropped.
"""

import argparse
import os

import h5py
import numpy as np

# The 6 Kuhn tetrahedra of a unit cube, as offsets in (i, j, k).
_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def _kuhn_tets():
    """Vertex-offset tuples (as 0..7 corner ids) for the 6 tets of a cube."""
    tets = []
    for p, q, r in _PERMS:
        path = [np.zeros(3, dtype=int)]
        for axis in (p, q, r):
            nxt = path[-1].copy()
            nxt[axis] = 1
            path.append(nxt)
        tets.append([int(v[0] * 4 + v[1] * 2 + v[2]) for v in path])
    return np.array(tets, dtype=np.int64)


def build(phantom_file, zmin=None, zmax=None):
    with h5py.File(phantom_file, "r") as fid:
        dset = fid["/phantom"]
        h = np.asarray(dset.attrs["spacing"], dtype=np.float64)
        data = dset[:, :, :].astype(np.int32)

    nx, ny, nz = data.shape
    zmin = 0 if zmin is None else zmin
    zmax = nz if zmax is None else zmax

    # Grid nodes of the voxel lattice
    gx = np.arange(nx + 1) * h[0]
    gy = np.arange(ny + 1) * h[1]
    gz = np.arange(zmin, zmax + 1) * h[2]
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    points = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()])

    nyp, nzp = ny + 1, (zmax - zmin) + 1

    def node_id(i, j, k):
        return (i * nyp + j) * nzp + k

    # Corner offsets, matching the 0..7 = 4i + 2j + k encoding in _kuhn_tets
    corners = np.array(
        [(c >> 2 & 1, c >> 1 & 1, c & 1) for c in range(8)], dtype=np.int64
    )

    ii, jj, kk = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(zmin, zmax), indexing="ij"
    )
    ii, jj, kk = ii.ravel(), jj.ravel(), kk.ravel()

    corner_ids = np.empty((ii.size, 8), dtype=np.int64)
    for c in range(8):
        di, dj, dk = corners[c]
        corner_ids[:, c] = node_id(ii + di, jj + dj, kk - zmin + dk)

    tets = _kuhn_tets()
    cells = np.concatenate([corner_ids[:, t] for t in tets], axis=0)

    # Keep tets whose centroid lies inside the phantom body
    centroids = points[cells].mean(axis=1)
    idx = np.floor(centroids / h).astype(np.int64)
    for d in range(3):
        np.clip(idx[:, d], 0, data.shape[d] - 1, out=idx[:, d])
    inside = data[idx[:, 0], idx[:, 1], idx[:, 2]] > 0
    cells = cells[inside]

    # Drop unused points and renumber
    used = np.unique(cells)
    remap = np.full(points.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    cells = remap[cells]
    points = points[used]

    return points, cells, h, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--phantom", default="fixtures/phantom_anatomy_0.h5")
    ap.add_argument("-o", "--output", default="fixtures/mesh.npz")
    args = ap.parse_args()

    points, cells, h, _ = build(args.phantom)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(args.output, points=points, cells=cells, spacing=h)
    print(
        f"wrote {args.output}: {points.shape[0]} vertices, {cells.shape[0]} cells"
    )


if __name__ == "__main__":
    main()
