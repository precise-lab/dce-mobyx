"""MPI unit tests for :class:`mobyx.CartesianGridResampler`.

Run on any number of ranks::

    conda activate dolfinx
    mpirun -n 4 python unit_test/test_cartesian_grid_resampler.py

or on 1 to 4 ranks with ``unit_test/run_tests.sh``.  Every test runs on all
ranks; rank 0 reports PASS/FAIL per test and the exit status is non-zero if
any test failed on any rank.

Two kinds of checks:

Analytic
    A linear function lies in every space tested -- P1, DG1 and vector P1 on
    tetrahedra, Q1 and DQ1 on hexahedra -- so it is interpolated exactly, and
    the resampled volume must equal the function at the sample points: at the
    voxel centres, or averaged over the eight 2-point Gauss points of each
    voxel, which for a linear function is again its value at the centre.
    Sample points outside the mesh must contribute zero, each point must be
    counted once across ranks, and ``n_missing`` must count the points outside.
    The meshes are boxes, regular and with interior nodes perturbed, so that
    inside and outside are known exactly.

Against the original implementation
    The original point location -- ``compute_colliding_cells`` and a Python
    loop picking the first owned cell -- is kept below, verbatim, as
    :func:`reference_first_owned_colliding_cell`.  The vectorised version must
    pick exactly the same cell for every point: random points, points on
    vertices, edges and facets shared by several cells and ranks, and points
    straddling dolfinx's 1e-6 collision tolerance.  Resampled volumes must be
    bitwise identical, for a discontinuous field, where the choice of cell
    changes the value.
"""

import os
import sys
import traceback

import numpy as np
from dolfinx import fem, geometry
from dolfinx import mesh as dmesh
from mpi4py import MPI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mobyx  # noqa: E402
from mobyx import cartesianGridResampler as cgr  # noqa: E402

comm = MPI.COMM_WORLD

#: Mesh domain [0, BOX].  With CELLS the spacing is 0.2 in every direction.
BOX = np.array([1.0, 1.2, 0.8])
CELLS = (5, 6, 4)

#: The resampler returns float32 and the test functions are O(1).
ATOL = 1e-6

#: Sample points within this distance outside the box count as inside it --
#: they sit on the boundary up to round-off -- and none may fall between it
#: and AMBIGUOUS, where dolfinx's 1e-6 tolerance would decide.
ON_BOUNDARY = 1e-9
AMBIGUOUS = 1e-3


# ----------------------------------------------------------------------------
# Reference: the original point location, verbatim
# ----------------------------------------------------------------------------
def reference_first_owned_colliding_cell(msh, points, candidates, n_owned_cells):
    colliding = geometry.compute_colliding_cells(msh, candidates, points)

    # First owned cell containing each point, or -1.
    npoints = points.shape[0]
    found_cell = np.full(npoints, -1, dtype=np.int32)
    for i in range(npoints):
        for cell in colliding.links(i):
            if cell < n_owned_cells:
                found_cell[i] = cell
                break
    return found_cell


# ----------------------------------------------------------------------------
# Meshes, functions and expected volumes
# ----------------------------------------------------------------------------
def f_scalar(x):
    """A linear function; ``x`` has shape (3, npoints)."""
    return 1.0 + 2.0 * x[0] - 3.0 * x[1] + 0.5 * x[2]


def f_vector(x):
    return np.stack([f_scalar(x), x[0] + x[1] - 0.25, 2.0 * x[2] - x[0]])


TET_SPACES = {
    "P1": (("Lagrange", 1), f_scalar, None),
    "DG1": (("DG", 1), f_scalar, None),
    "P1 vector": (("Lagrange", 1, (3,)), f_vector, 3),
}
HEX_SPACES = {
    "Q1": (("Lagrange", 1), f_scalar, None),
    "DQ1": (("DG", 1), f_scalar, None),
}


def _cell_volumes(msh):
    """Signed volumes (x6) of the local tetrahedra."""
    v = msh.geometry.x[msh.geometry.dofmap]
    return np.linalg.det(v[:, 1:, :] - v[:, :1, :])


def box_mesh(cell_type=dmesh.CellType.tetrahedron, perturb=False):
    """The box [0, BOX], optionally with its interior nodes moved.

    The displacement is a smooth function of the node position, so a node
    shared by several ranks moves the same way on all of them, and it vanishes
    on the boundary, so the domain is still exactly the box.
    """
    msh = dmesh.create_box(
        comm, [np.zeros(3), BOX], list(CELLS), cell_type,
        ghost_mode=dmesh.GhostMode.shared_facet,
    )
    if perturb:
        before = _cell_volumes(msh)
        x = msh.geometry.x
        X = x.copy()
        h = BOX / np.array(CELLS)
        bump = np.prod(4.0 * X * (BOX - X) / BOX**2, axis=1)
        for d in range(3):
            x[:, d] += 0.25 * h[d] * bump * np.sin(
                7.3 * X[:, 0] + 5.1 * (d + 1) * X[:, 1] + 3.7 * X[:, 2] + d
            )
        after = _cell_volumes(msh)
        valid = bool(np.all(np.sign(before) == np.sign(after)) and np.all(np.abs(after) > 1e-6))
        if not comm.allreduce(valid, op=MPI.LAND):
            raise RuntimeError("the perturbation inverted or flattened a cell")
    return msh


def outside_distance(p):
    """Distance from each point to the box, 0 inside."""
    return np.linalg.norm(np.maximum(0.0, np.maximum(-p, p - BOX)), axis=1)


def sample_points(fov, N, subsampling):
    """The resampler's sample points, one array per offset, built independently.

    Voxel centres in C order, ``x`` slowest; for ``subsampling=1`` shifted to
    the eight 2-point Gauss points, the ``(-, -, -)`` one first.
    """
    fov = np.asarray(fov, dtype=float)
    h = (fov[:, 1] - fov[:, 0]) / N
    axes = [fov[d, 0] + (np.arange(N[d]) + 0.5) * h[d] for d in range(3)]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if subsampling == 0:
        return [centres]
    g = 0.5 / np.sqrt(3.0)
    return [
        centres + np.array([sx, sy, sz]) * h
        for sx in (-g, g) for sy in (-g, g) for sz in (-g, g)
    ]


def expected_volume(fov, N, subsampling, func, ncomp):
    """Exact resampled volume of a linear ``func`` on the box mesh, and n_missing."""
    point_sets = sample_points(fov, N, subsampling)
    total = 0.0
    for p in point_sets:
        dist = outside_distance(p)
        if np.any((dist > ON_BOUNDARY) & (dist <= AMBIGUOUS)):
            raise ValueError("test grid has sample points too close to the mesh boundary")
        values = np.asarray(func(p.T)).reshape(-1 if ncomp is None else ncomp, p.shape[0]).T
        total = total + np.where((dist <= ON_BOUNDARY)[:, None], values, 0.0)
    volume = total / len(point_sets)
    shape = tuple(N) if ncomp is None else tuple(N) + (ncomp,)
    n_missing = int(np.count_nonzero(outside_distance(point_sets[0]) > ON_BOUNDARY))
    return volume.reshape(shape), n_missing


def resample(msh, element, func, fov, N, subsampling):
    V = fem.functionspace(msh, element)
    u = fem.Function(V)
    u.interpolate(func)
    resampler = mobyx.CartesianGridResampler(V, fov, N, subsampling)
    return resampler, resampler(u)


def check_linear(msh, spaces, fov, N, label):
    """Resample every space of ``spaces`` and compare with the exact volume."""
    failures = []
    for name, (element, func, ncomp) in spaces.items():
        for subsampling in (0, 1):
            resampler, out = resample(msh, element, func, fov, N, subsampling)
            if comm.rank != 0:
                continue
            expected, n_missing = expected_volume(fov, N, subsampling, func, ncomp)
            case = f"{label}, {name}, subsampling={subsampling}"
            if out.shape != expected.shape:
                failures.append(f"{case}: shape {out.shape}, expected {expected.shape}")
                continue
            err = np.max(np.abs(out - expected))
            if not err <= ATOL:
                failures.append(f"{case}: max |error| {err:.3e} > {ATOL}")
            if resampler.n_missing != n_missing:
                failures.append(f"{case}: n_missing {resampler.n_missing}, expected {n_missing}")
    return failures


def raise_failures(failures):
    if failures:
        raise AssertionError("\n".join(failures))


def say(*args):
    if comm.rank == 0:
        print("     ", *args, flush=True)


# ----------------------------------------------------------------------------
# Analytic tests
# ----------------------------------------------------------------------------
def test_linear_inside_mesh():
    """Grid strictly inside the mesh: every sample point is found."""
    fov = np.array([[0.05, 0.95], [0.1, 1.1], [0.07, 0.75]])
    N = np.array([9, 10, 7])
    failures = []
    for perturb in (False, True):
        msh = box_mesh(perturb=perturb)
        failures += check_linear(msh, TET_SPACES, fov, N, f"tets, perturb={perturb}")
    raise_failures(failures)


def test_linear_beyond_mesh():
    """Grid larger than the mesh: points outside give zero and are counted."""
    fov = np.array([[-0.28, 1.26], [-0.17, 1.45], [-0.29, 1.03]])
    N = np.array([11, 12, 9])
    failures = []
    for perturb in (False, True):
        msh = box_mesh(perturb=perturb)
        failures += check_linear(msh, TET_SPACES, fov, N, f"tets, perturb={perturb}")
    raise_failures(failures)


def test_points_on_shared_entities():
    """Sample points on mesh vertices, edges and facets, inside and on the boundary.

    Voxel centres on the 0.1 lattice hit every vertex of the 0.2 mesh, the
    midpoints of its edges, the centres of its faces and the centres of its
    cubes -- which lie on the diagonal shared by the six tetrahedra of each
    cube -- many of them shared by several ranks.  A point counted twice would
    double its value.
    """
    fov = np.array([[-0.05, 1.05], [-0.05, 1.25], [-0.05, 0.85]])
    N = np.array([11, 13, 9])
    msh = box_mesh()
    failures = []
    for name, (element, func, ncomp) in TET_SPACES.items():
        resampler, out = resample(msh, element, func, fov, N, 0)
        if comm.rank == 0:
            expected, _ = expected_volume(fov, N, 0, func, ncomp)
            err = np.max(np.abs(out - expected))
            if not err <= ATOL:
                failures.append(f"{name}: max |error| {err:.3e} > {ATOL}")
            if resampler.n_missing != 0:
                failures.append(f"{name}: n_missing {resampler.n_missing}, expected 0")
    raise_failures(failures)


def test_hexahedra_linear():
    """Hexahedral mesh: the path that leaves every pair to dolfinx."""
    fov = np.array([[-0.28, 1.26], [-0.17, 1.45], [-0.29, 1.03]])
    N = np.array([11, 12, 9])
    msh = box_mesh(cell_type=dmesh.CellType.hexahedron)
    raise_failures(check_linear(msh, HEX_SPACES, fov, N, "hexahedra"))


# ----------------------------------------------------------------------------
# Against the original implementation
# ----------------------------------------------------------------------------
def probe_points():
    """Points to locate; identical on every rank, as the resampler's are."""
    rng = np.random.default_rng(1234)
    lattice = sample_points([[-0.05, 1.05], [-0.05, 1.25], [-0.05, 0.85]], np.array([11, 13, 9]), 0)[0]
    random = -0.2 + rng.uniform(size=(4000, 3)) * (BOX + 0.4)
    # Around dolfinx's tolerance (distance 1e-6): lattice points pushed off in
    # random directions -- off vertices, edges and facets, inside and on the
    # boundary -- and points outside boundary faces, edges and corners.
    distances = np.array([0.0, 1e-12, 1e-9, 1e-7, 5e-7, 9.9e-7, 1e-6, 1.005e-6, 1.01e-6, 1.02e-6, 1.5e-6, 1e-5])
    sub = lattice[rng.choice(lattice.shape[0], 150, replace=False)]
    u = rng.standard_normal((sub.shape[0], 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pushed = (sub[None, :, :] + distances[:, None, None] * u[None, :, :]).reshape(-1, 3)
    face = rng.uniform(0.0, 1.0, size=(40, 3)) * BOX
    outside = []
    for d in distances:
        for axis in range(3):
            p = face.copy(); p[:, axis] = BOX[axis] + d; outside.append(p)
            p = face.copy(); p[:, axis] = -d; outside.append(p)
        outside.append(BOX + d / np.sqrt(3.0) * np.ones((1, 3)))                     # corner
        outside.append(np.array([[BOX[0] + d / np.sqrt(2.0), BOX[1] + d / np.sqrt(2.0), 0.3]]))  # edge
        outside.append(np.array([[-d / np.sqrt(2.0), 0.5, -d / np.sqrt(2.0)]]))
    return np.ascontiguousarray(np.vstack([lattice, random, pushed] + outside))


def test_matches_original_point_location():
    """Same cell as the original loop for every point, and the same per-pair decisions."""
    cases = [
        ("regular tets", box_mesh()),
        ("perturbed tets", box_mesh(perturb=True)),
        ("hexahedra", box_mesh(cell_type=dmesh.CellType.hexahedron)),
    ]
    failures = []
    for label, msh in cases:
        points = probe_points()
        tdim = msh.topology.dim
        n_owned = msh.topology.index_map(tdim).size_local
        candidates = geometry.compute_collisions_points(geometry.bb_tree(msh, tdim), points)

        # Count the pairs the fast path could not decide.
        sent = [0]
        original = cgr._dolfinx_collides

        def counting(msh_, pts, cells):
            sent[0] += cells.size
            return original(msh_, pts, cells)

        cgr._dolfinx_collides = counting
        try:
            new = cgr._first_owned_colliding_cell(msh, points, candidates, n_owned)
        finally:
            cgr._dolfinx_collides = original
        ref = reference_first_owned_colliding_cell(msh, points, candidates, n_owned)
        if not np.array_equal(new, ref):
            bad = np.flatnonzero(new != ref)
            failures.append(
                f"{label}: rank {comm.rank}: {bad.size} points differ, e.g. point "
                f"{points[bad[0]]}: cell {new[bad[0]]} vs original {ref[bad[0]]}"
            )

        # Per pair: the prefilter's decision against dolfinx's, on every owned pair.
        pair_cell = candidates.array
        pair_point = np.repeat(np.arange(points.shape[0]), np.diff(candidates.offsets))
        owned = pair_cell < n_owned
        pair_cell, pair_point = pair_cell[owned], pair_point[owned]
        decided = cgr._collides(msh, points, pair_point, pair_cell)
        exact = cgr._dolfinx_collides(msh, points[pair_point], pair_cell)
        if not np.array_equal(decided, exact):
            failures.append(f"{label}: rank {comm.rank}: {np.count_nonzero(decided != exact)} pair decisions differ")

        n_pairs = comm.allreduce(pair_cell.size, op=MPI.SUM)
        n_sent = comm.allreduce(sent[0], op=MPI.SUM)
        n_found = comm.allreduce(int(np.count_nonzero(new >= 0)), op=MPI.SUM)
        say(f"{label}: {points.shape[0]} points, {n_found} found by some rank; "
            f"{n_pairs} owned pairs, {n_sent} left to dolfinx")
        if label != "hexahedra" and not n_sent < 0.2 * n_pairs:
            failures.append(f"{label}: the fast path decided too few pairs ({n_sent} of {n_pairs} left)")
    raise_failures(failures)


def build_with(locate, V, fov, N, subsampling):
    """A resampler whose point location is ``locate``."""
    saved = cgr._first_owned_colliding_cell
    cgr._first_owned_colliding_cell = locate
    try:
        return mobyx.CartesianGridResampler(V, fov, N, subsampling)
    finally:
        cgr._first_owned_colliding_cell = saved


def test_bitwise_same_as_original():
    """Plans and volumes identical to the original, for a discontinuous field."""
    cases = [
        ("perturbed tets, grid beyond mesh", box_mesh(perturb=True),
         [[-0.28, 1.26], [-0.17, 1.45], [-0.29, 1.03]], [11, 12, 9]),
        ("regular tets, lattice grid", box_mesh(),
         [[-0.05, 1.05], [-0.05, 1.25], [-0.05, 0.85]], [11, 13, 9]),
        ("hexahedra, grid beyond mesh", box_mesh(cell_type=dmesh.CellType.hexahedron),
         [[-0.28, 1.26], [-0.17, 1.45], [-0.29, 1.03]], [11, 12, 9]),
    ]
    failures = []
    rng = np.random.default_rng(100 + comm.rank)
    for label, msh, fov, N in cases:
        V = fem.functionspace(msh, ("DG", 1))
        u = fem.Function(V)
        u.x.array[:] = rng.standard_normal(u.x.array.size)
        u.x.scatter_forward()
        for subsampling in (0, 1):
            case = f"{label}, subsampling={subsampling}"
            new = mobyx.CartesianGridResampler(V, fov, N, subsampling)
            ref = build_with(reference_first_owned_colliding_cell, V, fov, N, subsampling)
            for k, (a, b) in enumerate(zip(new._plans, ref._plans)):
                for key in ("points", "cells", "indices", "counts", "displs", "gathered_indices"):
                    if not (a[key] is None and b[key] is None) and not np.array_equal(a[key], b[key]):
                        failures.append(f"{case}: rank {comm.rank}: plan {k} '{key}' differs")
                if a["n_missing"] != b["n_missing"]:
                    failures.append(f"{case}: plan {k} n_missing differs")
            out_new, out_ref = new(u), ref(u)
            if comm.rank == 0 and not np.array_equal(out_new, out_ref):
                failures.append(
                    f"{case}: volumes differ, max |diff| {np.max(np.abs(out_new - out_ref)):.3e}"
                )
    raise_failures(failures)


TESTS = [
    test_linear_inside_mesh,
    test_linear_beyond_mesh,
    test_points_on_shared_entities,
    test_hexahedra_linear,
    test_matches_original_point_location,
    test_bitwise_same_as_original,
]


def main():
    n_failed = 0
    for test in TESTS:
        try:
            test()
            message = None
        except Exception:
            message = traceback.format_exc()
        messages = comm.gather(message, root=0)
        passed = comm.allreduce(message is None, op=MPI.LAND)
        n_failed += not passed
        if comm.rank == 0:
            print(f"{'PASS' if passed else 'FAIL'}  {test.__name__}", flush=True)
            for rank, m in enumerate(messages):
                if m is not None:
                    print(f"      rank {rank}:\n" + "\n".join("        " + s for s in m.splitlines()), flush=True)
    if comm.rank == 0:
        print(f"{len(TESTS) - n_failed}/{len(TESTS)} tests passed on {comm.size} rank(s)", flush=True)
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
