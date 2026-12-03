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

see :mod:`mobyx.boundary`.  ``S`` is the irradiance the slit delivers to the
surface, ``S = max(-n . S_vec, 0)``, with ``S_vec`` the flux of
:class:`mobyx.SlitDivergentBeam` -- the same divergent slit MCX launches,
attenuated over the water standoff by ``exp(-mu_a^water L)`` along each ray.

Two things are worth being explicit about, because they bound how well this can
possibly agree with MCX:

* The DA injects the beam as a *diffuse* influx at the surface.  The real beam
  is collimated and only becomes diffuse after roughly one transport mean free
  path, so disagreement is expected within ~1/mu_s' of the entry point.
* The discretisation is the pipeline's: P1 elements, cell-wise constant optical
  properties, vertex-lumped absorption and Robin terms.
* ``max(-n . S_vec, 0)`` lights every front-facing facet, with no test for
  whether the body occludes it.  MCX's photons are blocked by whatever they hit
  first, so limbs and folds that shadow the trunk are lit here and dark there.

Usage
-----
    python run_da.py [--setup out/setup] [--subsampling 1]
"""

import argparse
import os
import sys

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mobyx")
)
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
    illumination = mobyx.BoundaryQ0Source(msh)
    illumination.append(beam)
    S = illumination()

    if rank0:
        print(f"source  : power={beam.total_power():.4f} W, "
              f"divergence={beam.divergence:.6f} (slope), 1/e^2 half-angle "
              f"{np.degrees(beam.theta_1e2()):.2f} deg")
        print(f"          spot sigma {beam.spot_sigma(source['standoff']):.2f} mm "
              f"at the front face ({source['standoff']:.2f} mm away)")

    # ---- weak form -------------------------------------------------------
    u, v = ufl.TrialFunction(Vh_phi), ufl.TestFunction(Vh_phi)
    dx_diff = ufl.Measure(
        "dx", domain=msh, subdomain_data=tags, metadata={"quadrature_degree": 0}
    )
    dx_lump = ufl.Measure(
        "dx", domain=msh,
        metadata={"quadrature_rule": "vertex", "quadrature_degree": 1},
    )
    ds_lump = ufl.Measure(
        "ds", domain=msh,
        metadata={"quadrature_rule": "vertex", "quadrature_degree": 1},
    )
    ds = ufl.Measure("ds", domain=msh)

    robin = fem.Constant(msh, PETSc.ScalarType(1.0 / (2.0 * A)))
    src_gain = fem.Constant(msh, PETSc.ScalarType(2.0 / (1.0 + r_eff)))

    a = (
        D * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_diff
        + ufl.inner(mua * u, v) * dx_lump
        + ufl.inner(robin * u, v) * ds_lump
    )
    L = src_gain * S * v * ds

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

    # Power actually delivered to the surface, as a sanity figure
    p_in = comm.allreduce(fem.assemble_scalar(fem.form(S * ds)), op=MPI.SUM)
    if rank0:
        print(f"solve   : {its} CG iterations")
        print(f"          power onto the mouse surface = {p_in:.4f} W "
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
        out = os.path.join(os.path.dirname(args.setup) or ".", "da_fluence.npz")
        np.savez_compressed(
            out, fluence=grid.astype(np.float32), spacing=spacing, origin=origin,
            A=A, r_eff=r_eff, divergence=beam.divergence, n_tet=n_cells,
            n_dofs=n_dofs,
            power_in=p_in, iterations=its,
        )
        print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="out/setup")
    ap.add_argument("--subsampling", type=int, default=1,
                    help="0 = voxel centres, 1 = average over 8 Gauss points")
    main(ap.parse_args())
