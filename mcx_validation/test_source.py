r"""Check that the mobyx beams and the MCX sources are the same beams.

Both are verified against the same closed form rather than against each other,
so the test cannot pass by two matching mistakes:

.. math::
   S(x) = I_0 \\exp(-t^2/2\\sigma^2)\\,\\exp(-\\mu_a s)\\,\\hat d,
   \\qquad |z - z_s| \\le H/2, \\; s > 0

Parts 1 and 2 do this for the parallel sheet of :class:`mobyx.SlitGaussianBeam`
against an MCX ``srctype="pattern"`` launch.  Parts 3 and 4 do it for the
divergent slit actually used by this comparison --
:class:`mobyx.SlitDivergentBeam` against an MCX ``srctype="slit"`` launch --
whose closed form is

.. math::
   S(x) = \frac{P}{H}\,\frac{g_\sigma(u)}{s}\,
          e^{-\mu_a\sqrt{s^2+t^2}}\,(\hat d + u\hat p),
   \qquad u = t/s .

Part 3 also asserts that the magnitude of this field is exactly what
``run_mcx.analytic_water`` computes, so the DA's source and the formula the
Monte Carlo is validated against cannot drift apart.

Run in the ``dolfinx`` environment:  python test_source.py
"""

import os
import sys

import numpy as np
import ufl
from dolfinx import fem, mesh as dmesh
from mpi4py import MPI

# the repo's mobyx package lives one directory up, next to this one
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mobyx  # noqa: E402

I0, SIGMA, HEIGHT, MUA = 0.05, 2.0, 20.0, 0.002
XS = np.array([-6.0, 10.0, 30.0])  # slit centre
D = np.array([1.0, 0.0, 0.0])      # propagation direction
P_HAT = np.array([-D[1], D[0], 0.0])

# --- divergent slit ---
DIV = mobyx.SlitDivergentBeam.divergence_from_theta_1e2(np.radians(7.5))
POWER = 1.0
XS_D = np.array([-30.0, 10.0, 30.0])  # far enough that the spot is resolved

_failures = []


def check(name, err, tol):
    ok = err <= tol
    _failures.append(name) if not ok else None
    print(f"{'PASS' if ok else 'FAIL'}  {name:46s} err={err:.3e} (tol {tol:.0e})")


def analytic(pts):
    """Closed-form S(x) at points of shape (n, 3)."""
    r = pts - XS
    s = r @ D
    p = np.array([-D[1], D[0], 0.0])
    t = r @ p
    z = r[:, 2]
    mag = I0 * np.exp(-(t**2) / (2 * SIGMA**2)) * np.exp(-MUA * s)
    on = (np.abs(z) <= HEIGHT / 2) & (s > 0)
    return (mag * on)[:, None] * D[None, :]


def analytic_div(pts, mua=MUA, power=POWER):
    """Closed-form S(x) of the divergent slit, at points of shape (n, 3)."""
    r = pts - XS_D
    s = r @ D
    t = r @ P_HAT
    z = r[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = t / s
        g = np.exp(-(u**2) / (2 * DIV**2)) / (DIV * np.sqrt(2 * np.pi))
        mag = power / HEIGHT * g / s * np.exp(-mua * np.sqrt(s**2 + t**2))
    on = (np.abs(z) <= HEIGHT / 2) & (s > 0)
    mag = np.where(on, np.nan_to_num(mag), 0.0)
    vec = D[None, :] + u[:, None] * P_HAT[None, :]
    return mag[:, None] * np.where(on[:, None], vec, 0.0)


def part1_ufl():
    print("--- 1. SlitGaussianBeam UFL vs closed form ---")
    comm = MPI.COMM_WORLD
    msh = dmesh.create_box(
        comm, [np.array([0.0, 2.0, 22.0]), np.array([12.0, 18.0, 38.0])],
        [16, 16, 16], cell_type=dmesh.CellType.tetrahedron,
    )
    V = fem.functionspace(msh, ("Lagrange", 1, (3,)))
    beam = mobyx.SlitGaussianBeam(XS, D, HEIGHT, SIGMA, I0, MUA)

    x = ufl.SpatialCoordinate(msh)
    f = fem.Function(V)
    f.interpolate(fem.Expression(beam(x), V.element.interpolation_points))
    f.x.scatter_forward()

    pts = V.tabulate_dof_coordinates()
    got = f.x.array.reshape(-1, 3)
    want = analytic(pts)
    scale = np.abs(want).max()
    check("UFL beam matches closed form", np.abs(got - want).max() / scale, 1e-12)

    # Total power through the source plane
    err = abs(beam.total_power() - I0 * HEIGHT * SIGMA * np.sqrt(2 * np.pi))
    check("total_power()", err / beam.total_power(), 1e-12)
    i0n = mobyx.SlitGaussianBeam.normalised_intensity(HEIGHT, SIGMA)
    b2 = mobyx.SlitGaussianBeam(XS, D, HEIGHT, SIGMA, i0n, MUA)
    check("normalised_intensity gives unit power", abs(b2.total_power() - 1.0), 1e-12)

    # On a face whose outward normal is -d, Q0 must equal |S|
    q = mobyx.BoundaryQ0Source(msh)
    q.append(beam)
    msh.topology.create_connectivity(2, 3)
    facets = dmesh.locate_entities_boundary(
        msh, 2, lambda X: np.isclose(X[0], 0.0))
    tags = dmesh.meshtags(msh, 2, np.sort(facets),
                          np.ones(len(facets), dtype=np.int32))
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    got_q = comm.allreduce(fem.assemble_scalar(fem.form(q() * ds(1))), op=MPI.SUM)
    # analytic: integral of I0 exp(-t^2/2s^2) exp(-mua s) over the lit part of the face
    s_face = 0.0 - XS[0]
    from scipy.special import erf
    y0, y1 = 2.0 - XS[1], 18.0 - XS[1]
    gauss = SIGMA * np.sqrt(np.pi / 2) * (
        erf(y1 / (SIGMA * np.sqrt(2))) - erf(y0 / (SIGMA * np.sqrt(2))))
    z_lo, z_hi = max(22.0, XS[2] - HEIGHT / 2), min(38.0, XS[2] + HEIGHT / 2)
    want_q = I0 * np.exp(-MUA * s_face) * gauss * (z_hi - z_lo)
    check("BoundaryQ0Source on an entry face", abs(got_q - want_q) / want_q, 2e-3)


def part2_mcx():
    print("\n--- 2. MCX pattern source vs the same closed form ---")
    try:
        import pmcx
    except ImportError:
        print("SKIP  pmcx not installed")
        return

    h = 0.3
    nx, ny, nz = 60, 90, 100
    origin = np.array([XS[0] - 2 * h, XS[1] - ny * h / 2, XS[2] - nz * h / 2])
    vol = np.ones((nx, ny, nz), dtype=np.uint8)

    half_w = 4.0 * SIGMA
    n1 = int(np.ceil(4 * 2 * half_w / h))
    t = (np.arange(n1) + 0.5) / n1 * (2 * half_w) - half_w
    pat = np.ascontiguousarray(
        np.exp(-(t**2) / (2 * SIGMA**2))[:, None].astype(np.float32))

    corner = XS + np.array([0.0, -half_w, -HEIGHT / 2])
    res = pmcx.run(
        nphoton=int(4e7), vol=vol,
        prop=[[0, 0, 1, 1], [MUA, 0.0, 1.0, 1.0]],
        tstart=0, tend=5e-8, tstep=5e-8,
        srctype="pattern", srcpos=list((corner - origin) / h), srcdir=list(D),
        srcparam1=[0.0, 2 * half_w / h, 0.0, float(n1)],
        srcparam2=[0.0, 0.0, HEIGHT / h, 1.0],
        srcpattern=pat, issrcfrom0=1, isnormalized=1,
        outputtype="fluence", unitinmm=h, seed=20260102,
    )
    flux = res["flux"][:, :, :, 0]

    # MCX normalises per unit launched power; scale to this beam's I0
    power = I0 * HEIGHT * SIGMA * np.sqrt(2 * np.pi)
    got = flux * power

    xs = origin[0] + (np.arange(nx) + 0.5) * h
    ys = origin[1] + (np.arange(ny) + 0.5) * h
    kc = nz // 2
    zc = origin[2] + (kc + 0.5) * h
    pts = np.stack(np.broadcast_arrays(
        xs[:, None], ys[None, :], np.full((nx, ny), zc)), axis=-1).reshape(-1, 3)
    want = np.linalg.norm(analytic(pts), axis=1).reshape(nx, ny)

    m = want > 0.2 * want.max()
    rel = np.abs(got[:, :, kc][m] - want[m]) / want[m]
    check("MCX pattern beam matches closed form", float(np.median(rel)), 0.02)
    print(f"      (median |rel| {100*np.median(rel):.2f}%, "
          f"max {100*np.max(rel):.1f}% over {m.sum()} voxels)")


def part3_divergent():
    print("\n--- 3. SlitDivergentBeam UFL vs closed form ---")
    comm = MPI.COMM_WORLD
    # Offset in z so that no vertex lands exactly on the slit's end planes
    # (z = 30 +/- 10).  There the test's `|z| <= H/2` and the generated kernel's
    # disagree on a tie at the last bit, which is a property of the knife edge
    # and not of the beam; the box still spans the whole slit height, which the
    # power check below needs.
    lo, hi = np.array([0.0, -10.0, 18.5]), np.array([12.0, 30.0, 42.5])
    msh = dmesh.create_box(comm, [lo, hi], [8, 80, 24],
                           cell_type=dmesh.CellType.tetrahedron)
    V = fem.functionspace(msh, ("Lagrange", 1, (3,)))
    beam = mobyx.SlitDivergentBeam(XS_D, D, HEIGHT, DIV, POWER, MUA)

    x = ufl.SpatialCoordinate(msh)
    f = fem.Function(V)
    f.interpolate(fem.Expression(beam(x), V.element.interpolation_points))
    f.x.scatter_forward()

    pts = V.tabulate_dof_coordinates()
    got = f.x.array.reshape(-1, 3)
    want = analytic_div(pts)
    scale = np.abs(want).max()
    check("divergent UFL beam matches closed form",
          np.abs(got - want).max() / scale, 1e-12)

    check("divergence_from_theta_1e2 round-trips",
          abs(np.degrees(beam.theta_1e2()) - 7.5) / 7.5, 1e-9)
    check("spot_sigma at the source plane",
          abs(beam.spot_sigma(30.0) - DIV * 30.0), 1e-12)

    # The DA's source field and the formula MCX is validated against must be
    # the same object: |S| is the fluence rate of a collimated ray bundle.
    import run_mcx
    src = dict(position=list(XS_D), divergence=DIV, height=HEIGHT, power=POWER)
    r = pts - XS_D
    s_, t_ = r @ D, r @ P_HAT
    phi = run_mcx.analytic_water(src, dict(mua=MUA), s_, pts[:, 1], pts[:, 2])
    mag = np.linalg.norm(want, axis=1)
    check("|S| equals run_mcx.analytic_water",
          np.abs(phi - mag).max() / mag.max(), 1e-12)

    # Power through a plane: with no absorption the whole launched power must
    # cross x = 0, since the box spans the slit height and many spot sigmas.
    beam0 = mobyx.SlitDivergentBeam(XS_D, D, HEIGHT, DIV, POWER, 0.0)
    q = mobyx.BoundaryQ0Source(msh)
    q.append(beam0)
    msh.topology.create_connectivity(2, 3)
    facets = dmesh.locate_entities_boundary(msh, 2, lambda X: np.isclose(X[0], 0.0))
    tags = dmesh.meshtags(msh, 2, np.sort(facets),
                          np.ones(len(facets), dtype=np.int32))
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    got_p = comm.allreduce(fem.assemble_scalar(fem.form(q() * ds(1))), op=MPI.SUM)
    check("power through an entry plane", abs(got_p - POWER) / POWER, 1e-2)
    print(f"      (integrated {got_p:.6f} W of {POWER:.1f} W launched)")


def part4_mcx_slit():
    print("\n--- 4. MCX srctype='slit' vs the same closed form ---")
    try:
        import pmcx
    except ImportError:
        print("SKIP  pmcx not installed")
        return

    h = 0.3
    lo = np.array([XS_D[0] - 1.0, XS_D[1] - 12.0, XS_D[2] - 13.0])
    nx, ny, nz = 134, 80, 87
    vol = np.ones((nx, ny, nz), dtype=np.uint8)

    start = XS_D - np.array([0.0, 0.0, HEIGHT / 2])
    res = pmcx.run(
        nphoton=int(4e7), vol=vol,
        prop=[[0, 0, 1, 1], [MUA, 0.0, 1.0, 1.0]],
        tstart=0, tend=5e-8, tstep=5e-8,
        srctype="slit", srcpos=list((start - lo) / h), srcdir=[*D, 0.0],
        srcparam1=[0.0, 0.0, HEIGHT / h, 0.0],
        srcparam2=[DIV, 0.0, 0.0, 0.0],
        issrcfrom0=1, isnormalized=1, outputtype="fluence",
        unitinmm=h, bc="aaaaaa", seed=20260102,
    )
    flux = res["flux"][:, :, :, 0] * POWER

    xs = lo[0] + (np.arange(nx) + 0.5) * h
    ys = lo[1] + (np.arange(ny) + 0.5) * h
    kc = nz // 2
    zc = lo[2] + (kc + 0.5) * h
    pts = np.stack(np.broadcast_arrays(
        xs[:, None], ys[None, :], np.full((nx, ny), zc)), axis=-1).reshape(-1, 3)
    want = np.linalg.norm(analytic_div(pts), axis=1).reshape(nx, ny)

    # Away from the near field, where the line is thinner than a voxel
    s = xs - XS_D[0]
    m = (want > 0.2 * want.max()) & (s[:, None] > 10.0)
    rel = np.abs(flux[:, :, kc][m] - want[m]) / want[m]
    check("MCX slit beam matches closed form", float(np.median(rel)), 0.02)
    print(f"      (median |rel| {100*np.median(rel):.2f}%, "
          f"max {100*np.max(rel):.1f}% over {m.sum()} voxels)")


def part5_internal_source():
    """The ballistic source of the internal-source DA model.

    Checked against closed forms on a homogeneous slab, where every quantity it
    reports is known analytically.  Along a ray the collimated beam decays as
    ``exp(-mu_t' l)``, so of the power that enters, a fraction
    ``1 - exp(-mu_t' L)`` is extinguished, split between scattering and
    absorption in the ratio ``mu_s' : mu_a``, and the path length at which the
    scattered part is deposited has mean
    ``1/mu_t' - L e^{-mu_t' L} / (1 - e^{-mu_t' L})``.
    """
    print("--- 5. internal (ballistic) source ---")
    import common

    mua, musp = 0.03, 0.30
    mut = mua + musp
    L = 12.0                       # slab thickness, 4 transport mfp
    h = 0.25
    # Big enough across the beam to catch all of it: 4 sigma at the far face,
    # and taller than the slit so the top-hat is fully contained.
    x0, y0, z0 = 0.0, -16.0, -12.0
    nx, ny, nz = int(L / h), int(32.0 / h), int(24.0 / h)
    labels = np.ones((nx, ny, nz), dtype=np.int32)
    spacing = np.array([h, h, h])
    origin = np.array([x0, y0, z0])

    source = dict(model="divergent_slit", position=[-40.0, 0.0, 0.0],
                  direction=[1.0, 0.0, 0.0], height=HEIGHT, divergence=DIV,
                  power=POWER)
    media = {1: dict(mua=mua, musp=musp)}
    water = dict(mua=0.0)          # no standoff attenuation, so P_in = P

    # (a) the irradiance used by the source is the same closed form the rest of
    #     this file is anchored on
    rng = np.random.default_rng(3)
    pts = np.stack([XS_D[0] + rng.uniform(1.0, 60.0, 20000),
                    XS_D[1] + rng.uniform(-12.0, 12.0, 20000),
                    XS_D[2] + rng.uniform(-0.6 * HEIGHT, 0.6 * HEIGHT, 20000)],
                   axis=1)
    src0 = dict(source, position=list(XS_D), direction=list(D))
    got = common.beam_irradiance(src0, dict(mua=MUA),
                                 pts[:, 0], pts[:, 1], pts[:, 2])
    want = np.linalg.norm(analytic_div(pts), axis=1)
    scale = want.max()
    check("beam_irradiance is |S| of the divergent slit",
          float(np.abs(got - want).max() / scale), 1e-12)

    q, info = common.ballistic_source(labels, spacing, origin, media, water,
                                      source)

    ext = POWER * (1.0 - np.exp(-mut * L))
    check("converted power = (mu_s'/mu_t') x extinction",
          abs(info["converted_power"] - musp / mut * ext) / (musp / mut * ext),
          2e-2)
    check("ballistic absorption = (mu_a/mu_t') x extinction",
          abs(info["ballistic_absorbed"] - mua / mut * ext) / (mua / mut * ext),
          2e-2)

    want_depth = 1.0 / mut - L * np.exp(-mut * L) / (1.0 - np.exp(-mut * L))
    check("mean deposition depth = 1/mu_t' (truncated at the slab)",
          abs(info["mean_depth"] - want_depth) / want_depth, 2e-2)
    print(f"      (deposited at mean depth {info['mean_depth']:.3f} mm, "
          f"closed form {want_depth:.3f} mm, 1/mu_t' = {1/mut:.3f} mm)")

    # (b) a thick slab puts the source exactly one mean free path deep
    L2 = 40.0
    n2 = int(L2 / h)
    q2, info2 = common.ballistic_source(
        np.ones((n2, ny, nz), dtype=np.int32), spacing, origin, media, water,
        source)
    check("thick slab: mean deposition depth = 1/mu_t'",
          abs(info2["mean_depth"] - 1.0 / mut) * mut, 2e-2)


def part6_collimated_dg():
    r"""The DG1 collimated transport of the δ-Eddington model, on a slab.

    The divergent slit shines on a homogeneous slab ``0 <= x <= L``.  Every ray
    enters through the front face and the beam only diverges, so the side faces
    are pure outflow and the field inside is known exactly: the beam in water,
    with the water attenuation over the in-slab path swapped for the tissue's,

    .. math::  \phi_c = |S|\,e^{(\mu_a^w - \mu)\,\ell}, \qquad
               \ell = (s - s_0)\sqrt{1+u^2},

    and the path-length moment is ``psi = l phi_c``.  The conservative form must
    also close the energy budget to solver tolerance.
    """
    print("\n--- 6. δ-Eddington collimated transport (DG1) ---")
    import run_dEdd

    comm = MPI.COMM_WORLD
    mu, L = 1.3, 6.0               # mu_t^* of the phantom; 7.8 decay lengths
    beam = mobyx.SlitDivergentBeam(XS_D, D, HEIGHT, DIV, POWER, MUA)
    s0 = 0.0 - XS_D[0]
    # Inside the slit height in z, so the top-hat does not cut the box
    lo, hi = np.array([0.0, XS_D[1] - 8.0, 27.0]), np.array([L, XS_D[1] + 8.0, 33.0])

    errs = []
    for h in (0.4, 0.2):
        n = [int(round((hi[i] - lo[i]) / h)) for i in range(3)]
        msh = dmesh.create_box(comm, [lo, hi], n,
                               cell_type=dmesh.CellType.tetrahedron)
        msh.topology.create_connectivity(2, 3)
        V = fem.functionspace(msh, ("DG", 1))
        x = ufl.SpatialCoordinate(msh)
        beta = run_dEdd.ray_direction(beam, x)
        S = beam(x)
        mu_c = fem.Constant(msh, mu)

        tr = run_dEdd.CollimatedTransport(V, beta, mu_c, rtol=1e-12)
        c, its = tr.solve(inflow=S)
        psi, _ = tr.solve(source=c)

        r = x - ufl.as_vector(XS_D)
        u = r[1] / r[0]
        ell = (r[0] - s0) * ufl.sqrt(1.0 + u * u)
        c_ex = ufl.dot(S, beta) * ufl.exp((MUA - mu) * ell)
        dxh = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 6})

        def rel_l2(a, b):
            num = run_dEdd.total(comm, (a - b) ** 2 * dxh)
            return np.sqrt(num / run_dEdd.total(comm, b ** 2 * dxh))

        e_c, e_l = rel_l2(c, c_ex), rel_l2(psi, ell * c_ex)
        errs.append((h, e_c, e_l))
        print(f"      h={h}: {its} GMRES its, ||e||/||phi_c|| = {e_c:.2e}, "
              f"||e||/||psi|| = {e_l:.2e}")

        p_in = run_dEdd.total(
            comm, ufl.max_value(-ufl.dot(S, ufl.FacetNormal(msh)), 0.0)
            * ufl.Measure("ds", domain=msh))
        p_ext = run_dEdd.total(comm, mu_c * c * ufl.Measure(
            "dx", domain=msh, metadata={"quadrature_degree": 2}))
        p_out = run_dEdd.total(comm, tr.outflow(c))
        tr.destroy()

    check("DG1 collimated beam matches closed form", errs[-1][1], 5e-3)
    check("DG1 path-length moment matches closed form", errs[-1][2], 1e-2)
    rate = np.log2(errs[0][1] / errs[1][1])
    check("DG1 converges at second order (rate - 2)", abs(rate - 2.0), 0.3)
    print(f"      (observed rate {rate:.2f})")
    check("DG1 energy balance in = extinguished + out",
          abs(p_in - p_ext - p_out) / p_in, 1e-9)


def part7_delta_eddington_1d():
    r"""The whole δ-Eddington model on a 1D slab, against its closed form.

    A plane wave of irradiance ``E0`` falls normally on a slab ``0 <= z <= L``
    with the index-corrected Robin condition on both faces.  Then
    ``phi_c = E0 exp(-mu_t^* z)`` and

    .. math::
       \phi_d = C e^{-\mu_t^* z} + B_1 e^{-\kappa z} + B_2 e^{-\kappa(L-z)},
       \qquad
       C = E_0\,\frac{\mu_s^* + 3D\mu_s^* g^*\mu_t^*}{\mu_a - D\mu_t^{*2}},
       \quad \kappa^2 = \mu_a/D,

    with ``B1, B2`` fixed by ``F_d . nu = phi_d / (2A)`` on each face, where
    ``F_d = -D phi_d' + 3 D mu_s^* g^* phi_c``.  The dipole term enters both the
    particular solution and the boundary conditions, so a sign error in it, or
    a stray boundary source term, cannot pass.
    """
    print("\n--- 7. δ-Eddington diffusion, 1D slab vs closed form ---")
    import run_da
    import run_dEdd

    comm = MPI.COMM_SELF   # 1D: serial is plenty
    mua, musp, g, E0, L = 0.02, 0.7, 0.9, 1.0, 10.0
    A, _ = mobyx.robin_coefficient(1.37, 1.33)
    mus_s, mut_s, mus_gs = run_dEdd.delta_eddington(mua, musp, g)
    Dc = 1.0 / (3.0 * (mua + musp))

    kap = np.sqrt(mua / Dc)
    C = E0 * (mus_s + 3 * Dc * mus_gs * mut_s) / (mua - Dc * mut_s**2)
    Q0, QL = 3 * Dc * mus_gs * E0, 3 * Dc * mus_gs * E0 * np.exp(-mut_s * L)
    rr, e = 1.0 / (2.0 * A), np.exp(-kap * L)
    eL = np.exp(-mut_s * L)
    M = np.array([[-Dc * kap - rr, (Dc * kap - rr) * e],
                  [(Dc * kap - rr) * e, -Dc * kap - rr]])
    rhs = np.array([Dc * mut_s * C + Q0 + C * rr,
                    -(Dc * mut_s * C * eL + QL - C * eL * rr)])
    B1, B2 = np.linalg.solve(M, rhs)

    def exact(z):
        return C * np.exp(-mut_s * z) + B1 * np.exp(-kap * z) \
            + B2 * np.exp(-kap * (L - z))

    from dolfinx.fem import petsc as fem_petsc

    def solve(n_cells):
        msh = dmesh.create_interval(comm, n_cells, [0.0, L])
        msh.topology.create_connectivity(0, 1)
        ncell = msh.topology.index_map(1).size_local
        tags = dmesh.meshtags(msh, 1, np.arange(ncell, dtype=np.int32),
                              np.ones(ncell, dtype=np.int32))
        media = {1: dict(mua=mua, musp=musp, g=g)}
        V0 = fem.functionspace(msh, ("DG", 0))
        Vc = fem.functionspace(msh, ("DG", 1))
        V = fem.functionspace(msh, ("Lagrange", 1))
        f_mua = run_da.piecewise_constant(V0, tags, media, "mua")
        f_musp = run_da.piecewise_constant(V0, tags, media, "musp")
        f_g = run_da.piecewise_constant(V0, tags, media, "g")
        Df = 1.0 / (3.0 * (f_mua + f_musp))
        ms, mt, mg = run_dEdd.delta_eddington(f_mua, f_musp, f_g)

        beta = ufl.as_vector([1.0])
        tr = run_dEdd.CollimatedTransport(Vc, beta, mt, rtol=1e-13)
        c, _ = tr.solve(inflow=E0 * beta)
        tr.destroy()

        Amat = fem_petsc.assemble_matrix(
            fem.form(run_da.diffusion_form(V, tags, Df, f_mua, A)))
        Amat.assemble()
        b = fem_petsc.assemble_vector(
            fem.form(run_dEdd.diffuse_rhs(V, c, beta, Df, ms, mg)))
        phi = fem.Function(V)
        ksp = mobyx.KrylovSolver(comm, "preonly", "lu")
        ksp.set_operator(Amat)
        ksp.solve(phi.x.petsc_vec, b)
        return dict(msh=msh, V=V, Vc=Vc, c=c, ms=ms, phi=phi, ksp=ksp,
                    z=V.tabulate_dof_coordinates()[:, 0])

    def max_rel(sol):
        want = exact(sol["z"])
        return float(np.abs(sol["phi"].x.array - want).max() / np.abs(want).max())

    fine = solve(4000)
    check("δ-Eddington phi_d matches the 1D closed form", max_rel(fine), 1e-4)
    zc = fine["Vc"].tabulate_dof_coordinates()[:, 0]
    check("collimated part is E0 exp(-mu_t^* z)",
          float(np.abs(fine["c"].x.array - E0 * np.exp(-mut_s * zc)).max() / E0),
          1e-5)
    # At the phantom's 0.3 mm the beam decays over 2.6 cells; the answer must
    # still hold, or the phantom run would be resolution-limited.
    coarse = solve(int(round(L / 0.3)))
    check("...and still does at the phantom's 0.3 mm", max_rel(coarse), 1e-3)
    coarse["ksp"].destroy()
    msh, V, c, ms, phi, ksp, z = (fine[k] for k in
                                   ("msh", "V", "c", "ms", "phi", "ksp", "z"))

    # Sign of the dipole term: dropping it must make the answer clearly wrong,
    # and wrong in the right direction -- less light deep down.
    b0 = fem_petsc.assemble_vector(fem.form(
        ms * c * ufl.TestFunction(V)
        * ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 2})))
    phi0 = fem.Function(V)
    ksp.solve(phi0.x.petsc_vec, b0)
    deep = z > 0.5 * L
    ratio = float(np.median(phi0.x.array[deep] / phi.x.array[deep]))
    print(f"      (without the dipole term phi_d deep down is x{ratio:.3f})")
    check("dipole term pushes light deeper", max(ratio - 0.95, 0.0), 0.0)
    ksp.destroy()


if __name__ == "__main__":
    part1_ufl()
    part2_mcx()
    part3_divergent()
    part4_mcx_slit()
    part5_internal_source()
    part6_collimated_dg()
    part7_delta_eddington_1d()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED: {_failures}")
        sys.exit(1)
    print("all source checks passed")
