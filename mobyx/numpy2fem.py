"""Transfer of Cartesian-grid numpy data onto DOLFINx meshes and function spaces.

This module replaces the compiled ``hippylib`` helpers used by the legacy
``moby`` package, which have no counterpart in ``hippylibX``:

===========================================  ==================================
legacy ``hippylib``                          ``mobyx``
===========================================  ==================================
``hp.NumpyScalarExpression3D``               :func:`trilinear_sampler`
``hp.NumpyVectorExpression3D``               :func:`trilinear_sampler`
``hp.numpy2MeshFunction``                    :func:`numpy2MeshTags`
===========================================  ==================================

The legacy versions were ``dolfin::Expression`` subclasses evaluated one point
at a time from C++.  DOLFINx interpolates from a *vectorised* Python callable
that receives all points at once, so the implementations here are plain NumPy
and need no compiler.

The sampling arithmetic deliberately reproduces ``hippylib``'s
``numpy2Expression.cpp`` bit for bit, including its asymmetric out-of-bounds
test (see :func:`trilinear_sampler`), so that results stay comparable with the
legacy pipeline.
"""

import numpy as np
from dolfinx import mesh as dmesh
from dolfinx.mesh import meshtags

__all__ = ["trilinear_sampler", "numpy2MeshTags"]


def trilinear_sampler(data, h, offset=(0.0, 0.0, 0.0), ncomp=None):
    """Build a vectorised callable that trilinearly samples a 3D numpy array.

    The returned function has the signature DOLFINx's
    :meth:`dolfinx.fem.Function.interpolate` expects: it takes ``x`` of shape
    ``(3, npoints)`` and returns ``(npoints,)`` for scalar data or
    ``(ncomp, npoints)`` for vector data.

    Parameters
    ----------
    data
        ``(nx, ny, nz)`` array for scalar data, or ``(nx, ny, nz, ncomp)`` for
        vector data.
    h
        Grid spacing ``(hx, hy, hz)``.
    offset
        Physical coordinate of the ``(0, 0, 0)`` grid node.
    ncomp
        Number of components.  ``None`` (default) means scalar data.

    Notes
    -----
    Points outside the grid evaluate to zero.  The out-of-bounds test is
    inherited verbatim from ``hippylib``, which treats the third axis more
    strictly than the first two: a point is zeroed as soon as its *z* stencil
    needs clamping, whereas in *x* and *y* it is zeroed only once the stencil
    falls entirely off the grid.  This asymmetry looks like an oversight
    upstream, but it is reproduced here so that the port does not silently
    change results near the grid boundary.
    """
    data = np.asarray(data, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64).reshape(3)
    offset = np.asarray(offset, dtype=np.float64).reshape(3)

    if ncomp is None:
        if data.ndim != 3:
            raise ValueError(f"scalar data must be 3D, got shape {data.shape}")
    else:
        if data.ndim != 4 or data.shape[3] != ncomp:
            raise ValueError(
                f"vector data must have shape (nx, ny, nz, {ncomp}), got {data.shape}"
            )

    i_max, j_max, k_max = data.shape[:3]
    n_max = np.array([i_max, j_max, k_max])

    def sampler(x):
        x = np.asarray(x, dtype=np.float64)
        # Normalised (fractional) grid coordinates, shape (3, npoints)
        t = (x[:3, :] - offset[:, None]) / h[:, None]

        idx_m = np.floor(t).astype(np.int64)
        idx_p = np.ceil(t).astype(np.int64)

        # hippylib's out-of-bounds test: permissive in x/y, strict in z.
        outside = (
            (idx_p[0] < 0)
            | (idx_m[0] >= i_max)
            | (idx_p[1] < 0)
            | (idx_m[1] >= j_max)
            | (idx_m[2] < 0)
            | (idx_p[2] >= k_max)
        )

        np.clip(idx_m, 0, (n_max - 1)[:, None], out=idx_m)
        np.clip(idx_p, 0, (n_max - 1)[:, None], out=idx_p)

        alpha = t - idx_m  # in [0, 1) away from the clamped region
        a0, a1, a2 = alpha[0], alpha[1], alpha[2]
        im, jm, km = idx_m[0], idx_m[1], idx_m[2]
        ip, jp, kp = idx_p[0], idx_p[1], idx_p[2]

        def blend(d):
            return (
                (1.0 - a0) * (1.0 - a1) * (1.0 - a2) * d[im, jm, km]
                + (1.0 - a0) * (1.0 - a1) * a2 * d[im, jm, kp]
                + (1.0 - a0) * a1 * (1.0 - a2) * d[im, jp, km]
                + (1.0 - a0) * a1 * a2 * d[im, jp, kp]
                + a0 * (1.0 - a1) * (1.0 - a2) * d[ip, jm, km]
                + a0 * (1.0 - a1) * a2 * d[ip, jm, kp]
                + a0 * a1 * (1.0 - a2) * d[ip, jp, km]
                + a0 * a1 * a2 * d[ip, jp, kp]
            )

        if ncomp is None:
            values = blend(data)
            values[outside] = 0.0
            return values

        values = np.empty((ncomp, t.shape[1]), dtype=np.float64)
        for c in range(ncomp):
            values[c, :] = blend(data[..., c])
        values[:, outside] = 0.0
        return values

    return sampler


def numpy2MeshTags(msh, h, data, offset=(0.0, 0.0, 0.0), dim=None, name="c_labels"):
    """Tag mesh cells by nearest-voxel lookup into an integer numpy array.

    DOLFINx replacement for ``hippylib.numpy2MeshFunction``.  Each cell is
    tagged with ``data[i, j, k]`` where ``(i, j, k)`` is the voxel containing
    the cell midpoint (``floor`` of the scaled coordinate, clamped to the grid).

    Returns
    -------
    dolfinx.mesh.MeshTags
        Tags over every cell owned by this rank.  Unlike the legacy
        ``MeshFunction`` this covers owned cells only; ghost values follow from
        the mesh partitioning and never need to be set explicitly.
    """
    if dim is None:
        dim = msh.topology.dim

    data = np.asarray(data)
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    offset = np.asarray(offset, dtype=np.float64).reshape(-1)
    gdim = msh.geometry.dim

    imap = msh.topology.index_map(dim)
    # Include ghosts so that integration over ghost cells sees the right tag.
    entities = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
    midpoints = dmesh.compute_midpoints(msh, dim, entities)

    idx = np.floor((midpoints[:, :gdim] - offset[:gdim]) / h[:gdim]).astype(np.int64)
    for d in range(gdim):
        np.clip(idx[:, d], 0, data.shape[d] - 1, out=idx[:, d])

    values = data[tuple(idx[:, d] for d in range(gdim))].astype(np.int32)

    tags = meshtags(msh, dim, entities, values)
    tags.name = name
    return tags
