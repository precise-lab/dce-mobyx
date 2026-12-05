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


if __name__ == "__main__":
    part1_ufl()
    part2_mcx()
    part3_divergent()
    part4_mcx_slit()
    part5_internal_source()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED: {_failures}")
        sys.exit(1)
    print("all source checks passed")
