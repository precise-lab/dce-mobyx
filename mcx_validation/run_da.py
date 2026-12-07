"""Diffusion-approximation solution of the same problem MCX solves.

Solves, on the tetrahedral mouse mesh,

.. math::
   -\\nabla\\cdot(D\\nabla\\phi) + \\mu_a \\phi = 0,
   \\qquad D = \\frac{1}{3(\\mu_a + \\mu_s')},

with the partial-current (Robin) boundary condition corrected for the
refractive-index step between mouse tissue and the surrounding water,

.. math::
   D\\,\\partial_\\nu\\phi + \\frac{\\phi}{2A} = \\frac{2S}{1+R_{\\rm eff}},
   \\qquad A = \\frac{1+R_{\\rm eff}}{1-R_{\\rm eff}},

see :mod:`mobyx.boundary`.

Two source models are implemented, selected with ``--source``.

``robin`` (default) -- the beam enters as a diffuse influx at the surface,
``S = max(-n . S_vec, 0)`` with ``S_vec`` the flux of
:class:`mobyx.SlitDivergentBeam`, the same divergent slit MCX launches,
attenuated over the water standoff by ``exp(-mu_a^water L)`` along each ray.
This is what the pipeline does.  It is wrong by construction near the entry
face: the real beam is collimated, and an isotropic influx has a large fraction
of its flux pointing straight back out, so much of the light leaves again
instead of penetrating.

``internal`` -- the boundary is left source-free and the beam is deposited
*inside* the tissue as an isotropic source
``q(r) = mu_s'(r) phi_coll(r)``, with ``phi_coll`` the collimated beam
attenuated by the reduced ``mu_t' = mu_a + mu_s'``.  The deposition peaks about
one transport mean free path below the surface, which is where a collimated
beam actually becomes diffuse.  See :func:`common.ballistic_source`; the mean
depth achieved is measured and printed every run.

Neither model changes the operator, only the right-hand side, so the difference
between the two is purely how the light gets in.  A third model, δ-Eddington,
lives in ``run_dEdd.py`` and assembles the same operator through
:func:`diffusion_form`.

Other things worth being explicit about:

* The discretisation is the pipeline's: P1 elements, cell-wise constant optical
  properties, vertex-lumped absorption and Robin terms.
* ``max(-n . S_vec, 0)`` lights every front-facing facet, with no test for
  whether the body occludes it.  MCX's photons are blocked by whatever they hit
  first, so limbs and folds that shadow the trunk are lit here and dark there.
  The internal source has the same blind spot: the ray integral accumulates
  ``mu_t'`` through whatever it passes, so a limb in front of the trunk does
  shadow it, but only by its attenuation, and the beam is never occluded by
  geometry the ray does not traverse.

Usage
-----
    python run_da.py [--setup out/setup] [--source robin|internal]
"""

import argparse
import os
import sys

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

# the repo's mobyx package lives one directory up, next to this one
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mobyx  # noqa: E402

import common  # noqa: E402


def piecewise_constant(V, tags, media, key):
    """DG0 field holding ``media[label][key]`` on every cell tagged ``label``.

    DG0 carries exactly one dof per cell, so the cell -> dof map can be indexed
    directly; that avoids building cell-to-cell connectivity just to look dofs
    up topologically.
    """
    dofmap = V.dofmap.list
    if dofmap.shape[1] != 1:
        raise ValueError("piecewise_constant expects a DG0 space")

    f = fem.Function(V, name=key)
    f.x.array[:] = 0.0
    for label, props in media.items():
        cells = tags.find(label)
        if cells.size == 0:
            continue
        f.x.array[dofmap[cells, 0]] = props[key]
    f.x.scatter_forward()
    return f


def lumped_measures(msh):
    """Vertex-rule cell and boundary measures, i.e. mass lumping."""
    meta = {"quadrature_rule": "vertex", "quadrature_degree": 1}
    # The facets of an interval are points, where every rule is the vertex rule
    # but FFCx cannot construct one by that name (only the 1D tests hit this).
    meta_s = meta if msh.topology.dim > 1 else {}
    return (ufl.Measure("dx", domain=msh, metadata=meta),
            ufl.Measure("ds", domain=msh, metadata=meta_s))


def diffusion_form(V, tags, D, mua, A):
    """Bilinear form of the DA operator with the index-corrected Robin term.

    This is the pipeline's discretisation: cell-wise constant ``D`` (so a
    one-point rule is exact for the stiffness term), and vertex-lumped
    absorption and Robin terms.  Every source model in this directory assembles
    exactly this operator -- they differ only in the right-hand side -- so it is
    defined once, here.
    """
    msh = V.mesh
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx_diff = ufl.Measure(
        "dx", domain=msh, subdomain_data=tags, metadata={"quadrature_degree": 0}
    )
    dx_lump, ds_lump = lumped_measures(msh)
    robin = fem.Constant(msh, PETSc.ScalarType(1.0 / (2.0 * A)))
    return (
        D * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_diff
        + ufl.inner(mua * u, v) * dx_lump
        + ufl.inner(robin * u, v) * ds_lump
    )


def grid_to_dg0(V, grid, spacing, origin):
    """DG0 field holding ``grid`` sampled at each cell's midpoint.

    The mesh is built by splitting voxels, so every cell lies inside exactly one
    voxel and a nearest-voxel lookup is exact, not an interpolation.
    """
    msh = V.mesh
    tdim = msh.topology.dim
    imap = msh.topology.index_map(tdim)
    cells = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
    mids = dmesh.compute_midpoints(msh, tdim, cells)

    idx = np.floor((mids[:, :3] - np.asarray(origin)) / np.asarray(spacing))
    idx = idx.astype(np.int64)
    for d in range(3):
        np.clip(idx[:, d], 0, grid.shape[d] - 1, out=idx[:, d])

    f = fem.Function(V, name="q")
    f.x.array[V.dofmap.list[cells, 0]] = grid[idx[:, 0], idx[:, 1], idx[:, 2]]
    f.x.scatter_forward()
    return f


def main(args):
    comm = MPI.COMM_WORLD
    rank0 = comm.rank == 0

    labels, spacing, origin, cfg = common.load_setup(args.setup)
    media, water, source = cfg["media"], cfg["water"], cfg["source"]

    msh, tags = common.build_mesh(labels, spacing, origin, comm)
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    n_cells = comm.allreduce(msh.topology.index_map(tdim).size_local, op=MPI.SUM)

    Vh_m = fem.functionspace(msh, ("DG", 0))
    Vh_phi = fem.functionspace(msh, ("Lagrange", 1))
    n_dofs = Vh_phi.dofmap.index_map.size_global

    if rank0:
        print(f"mesh    : {n_cells/1e6:.2f} M tets, {n_dofs/1e6:.2f} M P1 dofs")

    mua = piecewise_constant(Vh_m, tags, media, "mua")
    musp = piecewise_constant(Vh_m, tags, media, "musp")
    D = 1.0 / (3.0 * (mua + musp))

    # ---- refractive-index-corrected Robin coefficient -------------------
    A, r_eff = mobyx.robin_coefficient(common.N_TISSUE, water["n"])
    if rank0:
        print(f"Robin   : n_tissue={common.N_TISSUE} n_water={water['n']} "
              f"-> R_eff={r_eff:.5f}, A={A:.5f}")
        A_matched, _ = mobyx.robin_coefficient(1.0, 1.0)
        print(f"          (index-matched would give A={A_matched:.3f}; "
              f"the correction changes the surface term by "
              f"{100*(1/A - 1):.1f}%)")

    # ---- source ---------------------------------------------------------
    # The slit is a zero-width line standing off from the mouse; its spot is
    # produced entirely by a Gaussian spread of the launch slope across the
    # slit.  mobyx.SlitDivergentBeam is the field of that beam, and is the same
    # closed form run_mcx.analytic_water checks the Monte Carlo against --
    # test_source.py asserts the two agree to round-off.
    if source.get("model") != "divergent_slit":
        raise SystemExit(
            f"unknown source model {source.get('model')!r}; re-run prepare.py"
        )

    beam = mobyx.SlitDivergentBeam(
        x=source["position"],
        d=source["direction"],
        height=source["height"],
        divergence=source["divergence"],
        power=source["power"],
        mua=water["mua"],
    )
    if rank0:
        print(f"source  : {args.source} model, power={beam.total_power():.4f} W, "
              f"divergence={beam.divergence:.6f} (slope), 1/e^2 half-angle "
              f"{np.degrees(beam.theta_1e2()):.2f} deg")
        print(f"          spot sigma {beam.spot_sigma(source['standoff']):.2f} mm "
              f"at the front face ({source['standoff']:.2f} mm away)")

    S = q_int = None
    if args.source == "robin":
        illumination = mobyx.BoundaryQ0Source(msh)
        illumination.append(beam)
        S = illumination()
    else:
        # Every rank builds the same grid from the same inputs; it is pure
        # numpy on data all ranks already hold, so this needs no communication
        # and the DG0 field it produces is identical everywhere.
        q_grid, q_info = common.ballistic_source(
            labels, spacing, origin, media, water, source
        )
        q_int = grid_to_dg0(Vh_m, q_grid, spacing, origin)
        del q_grid
        if rank0:
            print(f"          converted {q_info['converted_power']:.4f} W into a "
                  f"diffuse source inside the tissue "
                  f"({100*q_info['converted_power']/source['power']:.1f}% of "
                  f"launched)")
            print(f"          deposition depth: mean "
                  f"{q_info['mean_depth']:.3f} mm, median "
                  f"{q_info['median_depth']:.3f} mm, against a transport mfp of "
                  f"{q_info['transport_mfp']:.3f} mm")

    # ---- weak form -------------------------------------------------------
    v = ufl.TestFunction(Vh_phi)
    dx_lump, _ = lumped_measures(msh)
    ds = ufl.Measure("ds", domain=msh)
    src_gain = fem.Constant(msh, PETSc.ScalarType(2.0 / (1.0 + r_eff)))

    a = diffusion_form(Vh_phi, tags, D, mua, A)
    if args.source == "robin":
        L = src_gain * S * v * ds
    else:
        # Source-free boundary; the light is already inside.  The vertex rule is
        # exact here -- q is cell-wise constant and v is linear.
        L = q_int * v * dx_lump

    Amat = fem_petsc.assemble_matrix(fem.form(a))
    Amat.assemble()
    b = fem_petsc.assemble_vector(fem.form(L))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

    fluence = fem.Function(Vh_phi, name="Fluence")
    solver = mobyx.KrylovSolver(comm, "cg", "hypre_amg", rtol=1e-10, max_it=5000)
    solver.set_operator(Amat)
    its = solver.solve(fluence.x.petsc_vec, b)
    fluence.x.scatter_forward()

    if solver.converged_reason < 0:
        raise SystemExit(f"DA solve diverged: PETSc reason {solver.converged_reason}")

    # Power the model actually injected, as a sanity figure: through the
    # surface for the Robin model, into the volume for the internal one.
    if args.source == "robin":
        p_in = comm.allreduce(fem.assemble_scalar(fem.form(S * ds)), op=MPI.SUM)
        where = "onto the mouse surface"
    else:
        p_in = comm.allreduce(
            fem.assemble_scalar(fem.form(q_int * dx_lump)), op=MPI.SUM
        )
        where = "deposited inside the tissue"
    if rank0:
        print(f"solve   : {its} CG iterations")
        print(f"          power {where} = {p_in:.4f} W "
              f"({100*p_in/source['power']:.1f}% of launched)")

    # ---- resample onto the MCX voxel grid --------------------------------
    fov = np.stack(
        [origin, origin + np.asarray(spacing) * np.array(labels.shape)], axis=1
    )
    resampler = mobyx.CartesianGridResampler(
        Vh_phi, fov, list(labels.shape), subsampling=args.subsampling
    )
    grid = resampler(fluence)

    if rank0:
        body = labels > 0
        print(f"\nfluence in body: min={grid[body].min():.4g} "
              f"max={grid[body].max():.4g} mean={grid[body].mean():.4g} /mm^2")
        name = args.out or (
            "da_fluence.npz" if args.source == "robin"
            else "da_internal_fluence.npz"
        )
        out = os.path.join(os.path.dirname(args.setup) or ".", name)
        extra = {}
        if args.source == "internal":
            extra = dict(ballistic_absorbed=q_info["ballistic_absorbed"],
                         deposition_mean_depth=q_info["mean_depth"],
                         deposition_median_depth=q_info["median_depth"],
                         transport_mfp=q_info["transport_mfp"],
                         converted_power=q_info["converted_power"])
        np.savez_compressed(
            out, fluence=grid.astype(np.float32), spacing=spacing, origin=origin,
            A=A, r_eff=r_eff, divergence=beam.divergence, n_tet=n_cells,
            n_dofs=n_dofs, source_model=args.source,
            power_in=p_in, iterations=its, **extra,
        )
        print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="out/setup")
    ap.add_argument("--subsampling", type=int, default=1,
                    help="0 = voxel centres, 1 = average over 8 Gauss points")
    ap.add_argument("--source", choices=("robin", "internal"), default="robin",
                    help="diffuse influx at the surface, or an isotropic source "
                         "deposited one transport mfp inside")
    ap.add_argument("--out", default=None,
                    help="output file name (default depends on --source)")
    main(ap.parse_args())
