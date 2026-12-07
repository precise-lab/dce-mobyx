r"""δ-Eddington diffusion approximation of the same problem MCX solves.

The two source models in ``run_da.py`` both treat scattering as if it were
isotropic once the light is diffuse.  The δ-Eddington approximation instead
keeps the strongly forward-peaked part of the phase function out of the
diffusion field altogether, and carries it with the collimated beam.

Phase function
--------------
The Henyey-Greenstein phase function of anisotropy ``g`` is replaced by a
forward δ-peak carrying a fraction ``f = g^2`` of the scattering, plus a
linearly anisotropic (Eddington) remainder:

.. math::
   p(\hat s\cdot\hat s') = \frac{1}{4\pi}\Big[2f\,\delta(1-\hat s\cdot\hat s')
       + (1-f)\,(1 + 3g^*\,\hat s\cdot\hat s')\Big],
   \qquad g^* = \frac{g}{1+g}.

``f = g^2`` makes the first two Legendre moments agree with Henyey-Greenstein.
Scattering into the δ-peak does not change a photon's direction, so it drops
out of the transport equation, leaving the δ-scaled coefficients

.. math::
   \mu_s^* = \mu_s(1-g^2) = \mu_s'(1+g), \qquad
   \mu_t^* = \mu_a + \mu_s^*, \qquad
   \mu_s^* g^* = g\,\mu_s'.

The transport coefficient ``mu_a + mu_s^*(1 - g^*) = mu_a + mu_s'`` is
unchanged, so ``D`` and the whole diffusion operator are exactly the ones
``run_da.py`` uses.  Only the right-hand side differs.

Equations
---------
The radiance splits into a collimated part, travelling along the ray direction
``ŝ`` of the slit, and a diffuse P1 part.  The collimated fluence rate obeys a
pure transport equation,

.. math::  \nabla\cdot(\hat s\,\phi_c) + \mu_t^*\phi_c = 0,
   \qquad \phi_c\,\hat s\cdot\nu = S\cdot\nu \ \text{on}\ \{S\cdot\nu<0\},

with ``S`` the flux of :class:`mobyx.SlitDivergentBeam`, attenuated over the
water standoff.  That is exactly the influx the ``robin`` model puts on the
surface, but here it is a *collimated* inflow, not a diffuse one.  The diffuse
fluence obeys

.. math::
   -\nabla\cdot(D\nabla\phi_d) + \mu_a\phi_d
       = \mu_s^*\phi_c - \nabla\cdot\big(3D\,\mu_s^* g^*\,\phi_c\,\hat s\big),

with the diffuse flux ``F_d = -D grad(phi_d) + 3 D mu_s^* g^* phi_c ŝ``.  The
second source term is a forward-directed dipole: the light scattered out of the
beam is not isotropic, it keeps a fraction ``~ g`` of the beam's direction.
The partial-current condition with the index mismatch is imposed on the
*diffuse* flux, ``F_d . nu = phi_d / (2A)``.  Written in terms of ``F_d``, it
is natural, and the weak form has no boundary source term at all:

.. math::
   a(\phi_d, v) = \int \mu_s^*\phi_c\,v
                + \int 3D\,\mu_s^* g^*\,\phi_c\,\hat s\cdot\nabla v ,

with ``a`` the bilinear form of ``run_da.diffusion_form``.  The fluence rate is
``phi = phi_d + phi_c``, and that is what is written out: MCX's voxel fluence
counts the light that has not scattered yet, so the collimated part is part of
the answer.  The collimated and diffuse parts are saved separately as well.

Discretisation
--------------
The collimated equation is solved with upwind DG1 in conservative form.  The
conservative form is what makes the discrete energy budget exact rather than
approximate: testing with ``v = 1`` gives ``P_in = P_scattered + P_absorbed +
P_out`` to solver tolerance, and the run prints the residual.  The same
operator with right-hand side ``phi_c`` gives ``psi = l phi_c``, with ``l`` the
path length travelled through tissue, since ``ŝ . grad(l) = 1``.  That yields
the mean deposition depth of the scattered light at the cost of one more
solve, which is the number to set against the internal-source model's.

The diffusion equation is the pipeline's P1 discretisation, unchanged.

Compared with ``run_da.py --source internal``, which also puts the source
inside the tissue:

* the collimated beam is extinguished by ``mu_t^* ~= 1.9 mu_s'``, not by
  ``mu_t' = mu_a + mu_s'``, so it is converted in about half the depth;
* the converted light is not isotropic: the dipole term carries it forward;
* the collimated fluence is part of the answer, not discarded and added back
  as an energy correction;
* it is computed on the mesh, not ray-traced on the voxel grid, so it does not
  rely on the phantom being voxels.  ``common.ballistic_source`` with the
  δ-scaled coefficients is an independent way to compute the same field, and is
  run as a cross-check (``--no-raytrace-check`` to skip it).

Things worth being explicit about:

* Upwind DG needs interior-facet integrals, and DOLFINx can only assemble those
  across a partition boundary on a ghosted mesh: see ``common.build_mesh``.
* The inflow condition is applied on every facet the beam enters through, so a
  ray that leaves the body and re-enters it is re-lit at full strength.  The
  ray trace has no such problem: it attenuates through whatever it crosses.  On
  this phantom 0.4% of the lines along the beam re-enter, and 0.1% of the
  illuminated slab lies behind a re-entry.  The ``robin`` model has the same
  blind spot.
* Refraction at the water/tissue interface (n = 1.33 -> 1.37) is ignored, as
  is the specular reflection of the collimated beam there, which is 0.02% at
  normal incidence.
* Upwind DG1 is not monotone across a jump, and the collimated field has
  genuine jumps.  The slit's ends are a top-hat in z cutting through a layer of
  cells.  More importantly, every voxel step of the surface starts a jump along
  the rays grazing its edge: there a column the beam has only just entered
  meets one it has already crossed.  ``phi_c`` undershoots to a few percent of
  its peak below zero along those lines.  The negative part's share of the
  scattered power is printed every run; on the phantom it is 0.003%.
* A diverging ray can cross the side face of a voxel step into the water before
  reaching the next step.  That light leaves the body still collimated (mostly
  through faces normal to y), as it would in MCX, which simulates the same
  staircase.  The step it re-enters is then lit at full strength, the same
  blind spot as a ray re-entering the body above.

Usage
-----
    mpirun -n 16 python run_dEdd.py [--setup out/setup]
"""

import argparse
import os
import sys
import time

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

# the repo's mobyx package lives one directory up, next to this one
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mobyx  # noqa: E402

import common  # noqa: E402
from run_da import diffusion_form, lumped_measures, piecewise_constant  # noqa: E402

#: Same clamp as :data:`mobyx.source._SMALL`: keeps the 1/s in the ray
#: direction finite on a degenerate placement.  Never active here.
_SMALL = 1.0e-12

#: Quadrature degree for the DG volume and interior-facet terms, and for the
#: diffuse source.  The integrands are products of two linears times the ray
#: direction, which varies on the scale of the 66 mm standoff, so degree 2 is
#: exact up to that variation.
QDEG = 2


def delta_eddington(mua, musp, g):
    """δ-scaled coefficients ``(mu_s^*, mu_t^*, mu_s^* g^*)``.

    In terms of the reduced scattering ``mu_s' = mu_s (1 - g)``, which is what
    the media carry: ``mu_s^* = mu_s (1 - g^2) = mu_s' (1 + g)`` and
    ``mu_s^* g^* = mu_s (1 - g^2) g / (1 + g) = g mu_s'``.  Works on numbers and
    on UFL expressions alike.
    """
    mus_star = musp * (1.0 + g)
    return mus_star, mua + mus_star, g * musp


def ray_direction(beam, x):
    """Unit direction of the ray of ``beam`` through ``x``, as UFL.

    The slit does not spread along z, so the ray through a point left the slit
    at that point's height with slope ``u = t/s`` across it; its direction is
    ``(d + u p) / sqrt(1 + u^2)``.  ``beam(x)`` is parallel to this, so
    ``beam(x) . ray_direction(beam, x)`` is the beam's fluence rate.
    """
    d, p = ufl.as_vector(beam.d), ufl.as_vector(beam.p)
    r = x - ufl.as_vector(beam.x)
    s = ufl.dot(r, d)
    t = ufl.dot(r, p)
    u = t / ufl.conditional(ufl.gt(s, _SMALL), s, _SMALL)
    return (d + u * p) / ufl.sqrt(1.0 + u * u)


class CollimatedTransport:
    r"""Upwind DG solver for ``div(ŝ c) + mu c = f`` with prescribed inflow.

    Conservative upwind discretisation on any discontinuous space ``V``:

    .. math::
       \sum_K\!\int_K (-c\,\hat s\cdot\nabla w + \mu c w)
       + \sum_F\!\int_F (\hat s\cdot n)\,c^{\rm up}\,[\![w]\!]
       + \int_{\Gamma_+}(\hat s\cdot n)\,c\,w
       = \int f w - \int_{\Gamma_-} (S\cdot n)\, w ,

    where ``c^up`` is the upwind trace and ``Γ±`` the outflow/inflow parts of
    the boundary.  The inflow datum is the *flux* ``S . n`` rather than a value
    of ``c``: on ``Γ-`` the two are the same thing, ``c ŝ . n = S . n``.

    The matrix is assembled once.  :meth:`solve` takes the inflow and a volume
    source separately, so the path-length moment, which has the same operator,
    reuses the matrix and the preconditioner.

    Parameters
    ----------
    V
        A discontinuous function space, e.g. ``("DG", 1)``.  The mesh must be
        ghosted if run in parallel.
    beta
        UFL unit direction field ``ŝ``.
    mu
        Extinction coefficient (UFL / DG0).
    rtol, max_it, restart
        GMRES controls.  The preconditioner is block-Jacobi with ILU(0) on
        each rank.
    """

    def __init__(self, V, beta, mu, rtol=1e-10, max_it=2000, restart=200):
        self.V = V
        msh = V.mesh
        self.beta = beta
        self.n = ufl.FacetNormal(msh)
        meta = {"quadrature_degree": QDEG}
        self.dx = ufl.Measure("dx", domain=msh, metadata=meta)
        self.dS = ufl.Measure("dS", domain=msh, metadata=meta)
        self.ds = ufl.Measure("ds", domain=msh, metadata=meta)

        c, w = ufl.TrialFunction(V), ufl.TestFunction(V)
        bn = ufl.dot(beta, self.n)
        self.un = 0.5 * (bn + abs(bn))  # outflow part of the normal velocity
        un = self.un
        a = (
            (-c * ufl.dot(beta, ufl.grad(w)) + mu * c * w) * self.dx
            + (un("+") * c("+") - un("-") * c("-")) * ufl.jump(w) * self.dS
            + un * c * w * self.ds
        )
        self.A = fem_petsc.assemble_matrix(fem.form(a))
        self.A.assemble()

        self.solver = mobyx.KrylovSolver(
            msh.comm, "gmres", "bjacobi", rtol=rtol, atol=0.0, max_it=max_it
        )
        self.solver.ksp.setGMRESRestart(restart)
        self.solver.set_operator(self.A)

    def solve(self, inflow=None, source=None, name="c"):
        """Solve with inflow flux ``inflow`` (a UFL vector) and volume ``source``.

        Returns ``(c, iterations)``.  Raises if GMRES did not converge.
        """
        w = ufl.TestFunction(self.V)
        L = 0
        if inflow is not None:
            # Only where the flux enters: max(-S.n, 0).  The default degree
            # estimate is kept for this term so that the power let in is
            # integrated exactly as BoundaryQ0Source integrates it.
            ds_in = ufl.Measure("ds", domain=self.V.mesh)
            L = L + ufl.max_value(-ufl.dot(inflow, self.n), 0.0) * w * ds_in
        if source is not None:
            L = L + source * w * self.dx
        b = fem_petsc.assemble_vector(fem.form(L))
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                      mode=PETSc.ScatterMode.REVERSE)
        # The DG basis sums to one, so the entries of b sum to the power the
        # discrete problem actually injects.  This, not a separately integrated
        # surface flux, is what closes the discrete balance exactly.
        self.injected = b.sum()

        c = fem.Function(self.V, name=name)
        its = self.solver.solve(c.x.petsc_vec, b)
        c.x.scatter_forward()
        b.destroy()
        if self.solver.converged_reason < 0:
            raise RuntimeError(
                f"collimated transport solve for {name!r} did not converge: "
                f"PETSc reason {self.solver.converged_reason} after {its} "
                f"iterations"
            )
        return c, its

    def outflow(self, c, weight=1.0):
        """UFL form for the power leaving through the outflow boundary.

        ``weight`` restricts it to part of the boundary, e.g. a conditional on
        the facet normal.
        """
        return weight * self.un * c * self.ds

    def destroy(self):
        self.solver.destroy()
        self.A.destroy()


def diffuse_rhs(V, phi_c, beta, D, mus_star, mus_gstar):
    """δ-Eddington right-hand side of the diffusion equation, as a linear form.

    ``mu_s^* phi_c`` is the light scattered out of the beam; the second term
    is the forward dipole ``-div(3 D mu_s^* g^* phi_c ŝ)``, integrated by parts.
    Its boundary term is absorbed into the Robin condition on the diffuse flux,
    so there is none here -- see the module docstring.
    """
    v = ufl.TestFunction(V)
    dxq = ufl.Measure("dx", domain=V.mesh, metadata={"quadrature_degree": QDEG})
    return (mus_star * phi_c * v * dxq
            + 3.0 * D * mus_gstar * phi_c * ufl.dot(beta, ufl.grad(v)) * dxq)


def total(comm, form):
    """Assemble a scalar form and sum over ranks."""
    return comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM)


def raytrace_check(labels, spacing, origin, media, water, source, phi_c_grid,
                   body):
    """The same collimated field by ``common.ballistic_source``.

    ``ballistic_source`` attenuates with ``mua + musp`` and deposits
    ``musp * phi_coll``; handing it ``musp -> mu_s^*`` makes it the δ-Eddington
    collimated beam, by an entirely separate code path (a polar ray trace on the
    voxel grid instead of a DG solve on the mesh).
    """
    media_star = {
        lbl: dict(mua=m["mua"],
                  musp=delta_eddington(m["mua"], m["musp"], m["g"])[0])
        for lbl, m in media.items()
    }
    mus_star = np.zeros(labels.shape)
    for lbl, m in media_star.items():
        mus_star[labels == lbl] = m["musp"]
    q, info = common.ballistic_source(labels, spacing, origin, media_star,
                                      water, source)
    ray = np.zeros(labels.shape)
    np.divide(q, mus_star, out=ray, where=body & (mus_star > 0))

    # Voxel ratio where the beam is still significant.  The ray trace samples
    # voxel centres and the DG field is voxel-averaged, which on an exponential
    # of decay length 1/mu_t^* differs by (mu_t^* h)^2 / 24 (0.6% at 0.3 mm),
    # so the integrated powers are the cleaner comparison.
    sig = body & (ray > 1e-2 * ray[body].max())
    r = phi_c_grid[sig] / ray[sig]
    return dict(
        ray_converted=info["converted_power"],
        ray_absorbed=info["ballistic_absorbed"],
        ray_mean_depth=info["mean_depth"],
        ratio_median=float(np.median(r)),
        ratio_q1=float(np.percentile(r, 25)),
        ratio_q3=float(np.percentile(r, 75)),
        n_voxels=int(sig.sum()),
    )


def main(args):
    comm = MPI.COMM_WORLD
    rank0 = comm.rank == 0
    t0 = time.perf_counter()

    labels, spacing, origin, cfg = common.load_setup(args.setup)
    media, water, source = cfg["media"], cfg["water"], cfg["source"]
    if source.get("model") != "divergent_slit":
        raise SystemExit(
            f"unknown source model {source.get('model')!r}; re-run prepare.py"
        )

    msh, tags = common.build_mesh(labels, spacing, origin, comm, ghosted=True)
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    n_cells = comm.allreduce(msh.topology.index_map(tdim).size_local, op=MPI.SUM)

    Vh_m = fem.functionspace(msh, ("DG", 0))
    Vh_c = fem.functionspace(msh, ("DG", 1))
    Vh_phi = fem.functionspace(msh, ("Lagrange", 1))
    n_dofs = Vh_phi.dofmap.index_map.size_global
    n_dofs_c = Vh_c.dofmap.index_map.size_global

    if rank0:
        print(f"mesh    : {n_cells/1e6:.2f} M tets, {n_dofs/1e6:.2f} M P1 dofs "
              f"(diffuse), {n_dofs_c/1e6:.2f} M DG1 dofs (collimated)")

    mua = piecewise_constant(Vh_m, tags, media, "mua")
    musp = piecewise_constant(Vh_m, tags, media, "musp")
    g = piecewise_constant(Vh_m, tags, media, "g")
    D = 1.0 / (3.0 * (mua + musp))
    mus_star, mut_star, mus_gstar = delta_eddington(mua, musp, g)

    if rank0:
        body = labels > 0
        vals = np.array([[*delta_eddington(m["mua"], m["musp"], m["g"]),
                          m["mua"] + m["musp"], m["g"]]
                         for m in media.values()])
        g_set = ", ".join(f"{v:g}" for v in sorted(set(np.round(vals[:, 4], 3))))
        print(f"δ-Edd.  : g in {{{g_set}}}, "
              f"f = g^2;  mu_t^*/mu_t' in "
              f"[{(vals[:, 1]/vals[:, 3]).min():.2f}, "
              f"{(vals[:, 1]/vals[:, 3]).max():.2f}]")
        mtyp = np.zeros(labels.shape)
        for lbl, m in media.items():
            mtyp[labels == lbl] = delta_eddington(m["mua"], m["musp"], m["g"])[1]
        print(f"          typical mu_t^* = {np.median(mtyp[body]):.3f} /mm -> "
              f"collimated beam extinguished over "
              f"1/mu_t^* = {1/np.median(mtyp[body]):.3f} mm")

    A, r_eff = mobyx.robin_coefficient(common.N_TISSUE, water["n"])
    if rank0:
        print(f"Robin   : n_tissue={common.N_TISSUE} n_water={water['n']} "
              f"-> R_eff={r_eff:.5f}, A={A:.5f}  (on the diffuse flux only)")

    beam = mobyx.SlitDivergentBeam(
        x=source["position"], d=source["direction"], height=source["height"],
        divergence=source["divergence"], power=source["power"], mua=water["mua"],
    )
    x = ufl.SpatialCoordinate(msh)
    S = beam(x)
    beta = ray_direction(beam, x)
    if rank0:
        print(f"source  : divergent slit, power={beam.total_power():.4f} W, "
              f"spot sigma {beam.spot_sigma(source['standoff']):.2f} mm at the "
              f"front face")

    # ---- collimated part: upwind DG1 ------------------------------------
    t1 = time.perf_counter()
    transport = CollimatedTransport(Vh_c, beta, mut_star, rtol=args.rtol)
    phi_c, its_c = transport.solve(inflow=S, name="Collimated")
    p_in = transport.injected
    # path-length moment: div(ŝ psi) + mu psi = phi_c, psi = 0 on inflow
    psi, its_l = transport.solve(source=phi_c, name="PathMoment")

    dxq = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": QDEG})
    p_scat = total(comm, mus_star * phi_c * dxq)
    p_abs_c = total(comm, mua * phi_c * dxq)
    p_out = total(comm, transport.outflow(phi_c))
    # Through faces facing downstream (within 45 deg of the beam axis) versus
    # sideways.  On the voxel mesh the sideways part is the staircase leak: rays
    # crossing the side face of a step into the water.
    facing = ufl.dot(ufl.FacetNormal(msh), ufl.as_vector(beam.d))
    p_out_down = total(comm, transport.outflow(
        phi_c, ufl.conditional(ufl.gt(facing, np.sqrt(0.5)), 1.0, 0.0)))
    depth = total(comm, mus_star * psi * dxq) / p_scat
    p_neg = total(comm, mus_star * ufl.min_value(phi_c, 0.0) * dxq)
    phi_c_min = comm.allreduce(phi_c.x.array.min(), op=MPI.MIN)
    phi_c_max = comm.allreduce(phi_c.x.array.max(), op=MPI.MAX)
    transport.destroy()
    t_coll = time.perf_counter() - t1

    if rank0:
        bal = p_in - p_scat - p_abs_c - p_out
        print(f"\ncollimated (DG1, {t_coll:.1f} s): {its_c} GMRES iterations, "
              f"{its_l} for the path-length moment")
        print(f"  entering the body        {p_in:.4f} W")
        print(f"  scattered into diffuse   {p_scat:.4f} W  (mu_s^* phi_c)")
        print(f"  absorbed unscattered     {p_abs_c:.4f} W  (mu_a phi_c)")
        print(f"  leaving still collimated {p_out:.4f} W  "
              f"({p_out_down:.4f} W through faces facing downstream, "
              f"{p_out - p_out_down:.4f} W sideways)")
        print(f"  balance residual         {bal:.2e} W "
              f"({abs(bal)/p_in:.1e} relative)")
        print(f"  scattered at mean path length {depth:.3f} mm in tissue")
        print(f"  phi_c range [{phi_c_min:.3e}, {phi_c_max:.3e}] "
              f"(min/max = {phi_c_min/phi_c_max:.1e}); negative part "
              f"carries {100*p_neg/p_scat:.3f}% of the scattered power")

    # ---- diffuse part: the run_da operator, δ-Eddington right-hand side --
    dx_lump, ds_lump = lumped_measures(msh)
    a = diffusion_form(Vh_phi, tags, D, mua, A)
    L = diffuse_rhs(Vh_phi, phi_c, beta, D, mus_star, mus_gstar)

    Amat = fem_petsc.assemble_matrix(fem.form(a))
    Amat.assemble()
    b = fem_petsc.assemble_vector(fem.form(L))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

    phi_d = fem.Function(Vh_phi, name="Diffuse")
    solver = mobyx.KrylovSolver(comm, "cg", "hypre_amg", rtol=1e-10, max_it=5000)
    solver.set_operator(Amat)
    its = solver.solve(phi_d.x.petsc_vec, b)
    phi_d.x.scatter_forward()
    if solver.converged_reason < 0:
        raise SystemExit(f"DA solve diverged: PETSc reason {solver.converged_reason}")

    # Testing with v = 1 (in the P1 space) gives the discrete balance exactly:
    # the dipole term integrates to zero against a constant, so all of the
    # scattered power is either absorbed or escapes through the Robin term.
    robin = 1.0 / (2.0 * A)
    p_abs_d = total(comm, mua * phi_d * dx_lump)
    p_esc = total(comm, robin * phi_d * ds_lump)
    if rank0:
        print(f"\ndiffuse (P1): {its} CG iterations")
        print(f"  absorbed                 {p_abs_d:.4f} W")
        print(f"  escaping through surface {p_esc:.4f} W")
        print(f"  balance residual         {p_scat - p_abs_d - p_esc:.2e} W")
        print(f"  absorbed in total        {p_abs_d + p_abs_c:.4f} W "
              f"({100*(p_abs_d + p_abs_c)/source['power']:.1f}% of launched)")

    # ---- resample onto the MCX voxel grid --------------------------------
    fov = np.stack(
        [origin, origin + np.asarray(spacing) * np.array(labels.shape)], axis=1
    )
    resampler = mobyx.CartesianGridResampler(
        Vh_phi, fov, list(labels.shape), subsampling=args.subsampling
    )
    grid_d = resampler(phi_d)
    grid_c = resampler(phi_c)

    if rank0:
        body = labels > 0
        grid = grid_d + grid_c
        print(f"\nfluence in body: min={grid[body].min():.4g} "
              f"max={grid[body].max():.4g} mean={grid[body].mean():.4g} /mm^2")

        extra = {}
        if args.raytrace_check:
            t2 = time.perf_counter()
            chk = raytrace_check(labels, spacing, origin, media, water, source,
                                 grid_c.astype(np.float64), body)
            print(f"\ncross-check against the voxel ray trace "
                  f"({time.perf_counter() - t2:.1f} s), same coefficients:")
            print(f"  {'':22s} {'DG1':>8} {'ray trace':>10}")
            print(f"  {'scattered (W)':22s} {p_scat:8.4f} "
                  f"{chk['ray_converted']:10.4f}")
            print(f"  {'absorbed (W)':22s} {p_abs_c:8.4f} "
                  f"{chk['ray_absorbed']:10.4f}")
            print(f"  {'mean depth (mm)':22s} {depth:8.3f} "
                  f"{chk['ray_mean_depth']:10.3f}")
            print(f"  voxel ratio DG1 / ray trace: median "
                  f"{chk['ratio_median']:.4f}, IQR [{chk['ratio_q1']:.4f}, "
                  f"{chk['ratio_q3']:.4f}] over {chk['n_voxels']:,} voxels")
            extra = {f"raytrace_{k}": v for k, v in chk.items()}

        name = args.out or "da_dEdd_fluence.npz"
        out = os.path.join(os.path.dirname(args.setup) or ".", name)
        np.savez_compressed(
            out, fluence=grid.astype(np.float32),
            diffuse_fluence=grid_d.astype(np.float32),
            collimated_fluence=grid_c.astype(np.float32),
            spacing=spacing, origin=origin, A=A, r_eff=r_eff,
            divergence=beam.divergence, n_tet=n_cells, n_dofs=n_dofs,
            n_dofs_collimated=n_dofs_c, source_model="dEdd",
            power_in=p_in, converted_power=p_scat, collimated_absorbed=p_abs_c,
            collimated_out=p_out, collimated_out_downstream=p_out_down,
            diffuse_absorbed=p_abs_d,
            diffuse_escaped=p_esc, deposition_mean_depth=depth,
            iterations=its, iterations_collimated=its_c, **extra,
        )
        print(f"wrote {out}  ({time.perf_counter() - t0:.1f} s in all)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", default="out/setup")
    ap.add_argument("--subsampling", type=int, default=1,
                    help="0 = voxel centres, 1 = average over 8 Gauss points")
    ap.add_argument("--rtol", type=float, default=1e-10,
                    help="GMRES relative tolerance for the collimated solve")
    ap.add_argument("--no-raytrace-check", dest="raytrace_check",
                    action="store_false",
                    help="skip the cross-check against common.ballistic_source")
    ap.add_argument("--out", default=None,
                    help="output file name (default da_dEdd_fluence.npz)")
    main(ap.parse_args())
