"""Monte Carlo reference solution with MCX.

The mouse sits in water and is illuminated by a slit standing off at
:data:`common.SLIT_DISTANCE` from the centre of the body.  The slit is realised
with MCX's native ``srctype="slit"``.

What ``srctype="slit"`` actually does
-------------------------------------
From ``mcx_core.cu`` (``case(MCX_SRC_SLIT)``), for every photon:

* the launch point is ``srcpos + r * srcparam1[0:3]`` with ``r`` uniform on
  ``[0, 1]`` -- so ``srcpos`` is one **end** of the slit, not its centre, and
  ``srcparam1[0:3]`` is the full segment vector (in voxel units);
* if ``srcparam2[0] > 0`` or ``srcparam2[1] > 0`` the launch direction is
  tilted::

      g  = sqrt(2 * rand_next_scatlen())            # Rayleigh
      v += srcparam2[0] * g * cos(phi) * e_across
         + srcparam2[1] * g * sin(phi) * e_along     # phi ~ U[0, 2pi)
      v /= |v|

  with ``e_across = normalise(srcparam1 x srcdir)`` and ``e_along =
  normalise(srcparam1)``.

``rand_next_scatlen()`` is an Exp(1) variate, so ``sqrt(2 E) cos(phi)`` and
``sqrt(2 E) sin(phi)`` are a Box-Muller pair of independent ``N(0, 1)``.  The
two ``srcparam2`` entries are therefore the standard deviations of the launch
**slope** ``tan(theta)`` across and along the slit: ``v`` is a unit vector and
the broadening is added perpendicular to it, so the added component *is* the
tangent of the deflection.  They are dimensionless -- both are divided by the
length of the basis vector they multiply -- so no voxel-unit conversion applies.

Requirement 3 of this setup is a 1/e^2 half-angle of 7.5 degrees across the
slit.  A Gaussian ``p(u) = exp(-u^2 / 2 sigma^2)`` falls to 1/e^2 at
``u = 2 sigma``, hence ``sigma = tan(7.5 deg) / 2 = 0.065826`` (see
:data:`common.SLIT_DIVERGENCE`).  Along the slit there is no spread, so
``srcparam2 = [sigma, 0, 0, 0]``.

The slit has no width of its own.  Everything about the spot on the mouse comes
from the divergence: at a distance ``s`` the transverse profile is a Gaussian of
standard deviation ``sigma * s``, which at the front face of the body is about
4.3 mm.

Absolute normalisation
----------------------
The run is checked in situ against the exact answer.  In the non-scattering
water the beam is a fan of straight rays, so the fluence rate is known in closed
form (:func:`analytic_water`), including the ``sqrt(1 + u^2)`` path-length
lengthening of off-axis rays.  Comparing MCX's output with it verifies three
things at once: the absolute normalisation, the 1/s spreading of the fan, and --
through a separate width fit -- that ``srcparam2[0]`` really is the slope
standard deviation we think it is.  The fit is a *check*, not a correction: it
must come out at 1 or the run is refused.

Usage
-----
    python run_mcx.py [--setup out/setup] [--nphoton 3e8]
"""

import argparse
import json
import os

import numpy as np
import pmcx

import common

TEND = 5e-8  # s; long enough that essentially no photon is time-gated away
N_SIGMA = 4.0  # beam is considered contained within this many sigma

#: All six faces absorbing.  Without this MCX applies Fresnel reflection at the
#: domain boundary, where the water (n = 1.33) meets the implicit n = 1 exterior.
#: A photon heading downstream strikes the side walls at near-grazing incidence
#: and is totally internally reflected back into the box -- a pure artefact of
#: the box being finite.  The water is non-scattering, so a photon that leaves
#: the simulated region genuinely never comes back, and absorbing is exact.
#: This only touches the *domain* faces; the physical water/tissue index step is
#: an internal interface and is still handled by ``isreflect`` (default 1).
BC = "aaaaaa"


def slit_vectors(source):
    """Slit end-point and segment vector, in mm.

    MCX launches from ``srcpos + r * srcparam1``, so ``srcpos`` is an end of the
    segment while ``source["position"]`` is its centre.
    """
    height = source["height"]
    seg = np.array([0.0, 0.0, height])  # the slit runs along z
    start = np.asarray(source["position"], dtype=np.float64) - 0.5 * seg
    return start, seg


def build_volume(labels, spacing, origin, source):
    """Embed the mouse in water, padded to hold the slit and the beam.

    The slit now stands a long way off, so the padding is dominated by the water
    column between it and the mouse.  Transversely the box only has to be wide
    enough to carry the beam to the body: a ray that is already outside the box
    at the front face would have missed the mouse anyway, and with absorbing
    faces dropping it is the right thing to do.

    Returns the label volume (0 is never used: every voxel is a real medium),
    the index remapping, the padded origin and the low-side padding.
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    x_s, y_c, z_c = source["position"]
    margin = 3.0 * spacing

    # Half-width of the beam where it first meets the body
    half_w = N_SIGMA * source["divergence"] * source["standoff"]

    upper = origin + spacing * np.array(labels.shape)
    need_lo = np.array([x_s, y_c - half_w, min(z_c - 0.5 * source["height"],
                                               origin[2])]) - margin
    need_hi = np.array([upper[0],
                        y_c + half_w,
                        max(z_c + 0.5 * source["height"], upper[2])]) + margin

    pad_lo = np.maximum(np.ceil((origin - need_lo) / spacing).astype(int), 0)
    pad_hi = np.maximum(np.ceil((need_hi - upper) / spacing).astype(int), 0)

    padded = np.pad(
        labels,
        [(pad_lo[i], pad_hi[i]) for i in range(3)],
        mode="constant",
        constant_values=0,
    )
    new_origin = origin - pad_lo * spacing

    # Medium indices: 1 = water (everything that is not mouse), 2.. = tissues
    tissue_labels = sorted(int(x) for x in np.unique(labels) if x != 0)
    remap = {lab: i + 2 for i, lab in enumerate(tissue_labels)}

    vol = np.ones(padded.shape, dtype=np.uint8)  # water everywhere
    for lab, idx in remap.items():
        vol[padded == lab] = idx

    return vol, remap, new_origin, pad_lo


def run(vol, prop, source, origin, spacing, nphoton, seed=1648335518):
    """Launch MCX with a divergent slit source.

    ``unitinmm`` is **not** optional.  MCX runs on a unit-spacing voxel grid and
    defaults to treating one voxel as 1 mm, so leaving it unset silently
    rescales the whole geometry: at 0.3 mm voxels the mouse would be simulated
    with more than three times its true optical thickness.  With it set, MCX's
    normalised output is already irradiance per unit launched power, which the
    calibration below confirms.
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    start, seg = slit_vectors(source)
    srcpos_vox = (start - np.asarray(origin)) / spacing
    seg_vox = seg / spacing

    cfg = dict(
        nphoton=int(nphoton),
        vol=np.ascontiguousarray(vol),
        prop=prop,
        tstart=0.0,
        tend=TEND,
        tstep=TEND,
        srctype="slit",
        srcpos=list(map(float, srcpos_vox)),
        srcdir=[*map(float, source["direction"]), 0.0],  # 0 = collimated
        srcparam1=[*map(float, seg_vox), 0.0],
        # Gaussian broadening across the slit only; nothing along it.
        srcparam2=[float(source["divergence"]), 0.0, 0.0, 0.0],
        issrcfrom0=1,
        isnormalized=1,
        outputtype="fluence",
        unitinmm=float(spacing[0]),
        bc=BC,
        autopilot=1,
        seed=int(seed),
    )
    res = pmcx.run(**cfg)
    return res["flux"][:, :, :, 0]


def analytic_water(source, water, s, y, z):
    """Exact fluence rate of the divergent slit in a non-scattering medium.

    Every ray leaves the slit with slope ``u ~ N(0, sigma^2)`` across the slit
    and none along it, so a ray that has advanced ``s`` along the axis has moved
    ``u s`` across it: the transverse distribution at ``s`` is Gaussian of
    standard deviation ``sigma s``.  Fluence rate is weight times path length
    per unit volume, and a ray of slope ``u`` covers ``sqrt(1 + u^2)`` of path
    per unit advance in ``s``, so::

        phi = (P / H) * g(u) / s * sqrt(1 + u^2) * exp(-mu_a s sqrt(1 + u^2))

    with ``u = (y - y_c) / s`` and ``g`` the unit Gaussian of width ``sigma``.
    Integrating over ``y`` and over the slit height returns ``P``, as it must.

    ``s``, ``y`` and ``z`` broadcast against each other.
    """
    sigma = source["divergence"]
    _, y_c, z_c = source["position"]
    height = source["height"]

    s = np.where(s > 0.0, s, np.nan)
    u = (y - y_c) / s
    sec = np.sqrt(1.0 + u * u)
    g = np.exp(-(u * u) / (2.0 * sigma**2)) / (sigma * np.sqrt(2.0 * np.pi))

    phi = (
        source["power"] / height
        * g / s
        * sec
        * np.exp(-water["mua"] * s * sec)
    )
    phi = np.where(np.abs(z - z_c) < 0.5 * height, phi, 0.0)
    return np.nan_to_num(phi, nan=0.0, posinf=0.0)


def calibrate(source, spacing, water, nphoton):
    """Fire the same slit into pure water and compare with :func:`analytic_water`.

    Returns ``(scale, residual, sigma_measured)``.  ``scale`` converts MCX's
    output into irradiance per unit launched power and must come out at 1;
    ``sigma_measured`` is the transverse width recovered from the simulated beam
    divided by the propagation distance, and must come out at
    ``source["divergence"]`` -- an independent confirmation that ``srcparam2[0]``
    is the slope standard deviation.
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    sigma = source["divergence"]
    _, y_c, z_c = source["position"]
    x_s = source["position"][0]
    s_max = source["standoff"]

    # A water box spanning the whole standoff, wide enough for N_SIGMA at s_max
    half_w = N_SIGMA * sigma * s_max
    lo = np.array([x_s, y_c - half_w, z_c - 0.5 * source["height"]]) - 3 * spacing
    hi = np.array([x_s + s_max, y_c + half_w,
                   z_c + 0.5 * source["height"]]) + 3 * spacing
    shape = tuple(int(np.ceil((hi[i] - lo[i]) / spacing[i])) for i in range(3))
    origin = lo

    vol = np.ones(shape, dtype=np.uint8)
    prop = [[0, 0, 1, 1], [water["mua"], water["mus"], water["g"], water["n"]]]
    flux = run(vol, prop, source, origin, spacing, nphoton)

    nx, ny, nz = shape
    xs = origin[0] + (np.arange(nx) + 0.5) * spacing[0]
    ys = origin[1] + (np.arange(ny) + 0.5) * spacing[1]
    zs = origin[2] + (np.arange(nz) + 0.5) * spacing[2]
    s = xs - x_s

    kc = nz // 2
    got = flux[:, :, kc]
    ana = analytic_water(source, water, s[:, None], ys[None, :], zs[kc])

    # Stay clear of the near field, where a zero-width line source is narrower
    # than a voxel and no continuum formula can describe the discrete answer,
    # and of the far wings, where the Monte Carlo is noisy.
    s_min = max(5.0 * spacing[1] / sigma, 10.0 * spacing[0])
    core = np.abs(ys[None, :] - y_c) < 2.0 * sigma * s[:, None]
    mask = core & (s[:, None] > s_min)

    scale = float(np.sum(got[mask] * ana[mask]) / np.sum(got[mask] ** 2))
    resid = float(
        np.sqrt(np.mean((scale * got[mask] - ana[mask]) ** 2))
        / np.mean(ana[mask])
    )

    # Independent width check.  The transverse width of the fan must grow as
    # sigma * s, so take the second moment of the profile at every downstream
    # plane and fit a straight line through the origin: the slope is the slope
    # standard deviation MCX actually used.  This is what pins down the meaning
    # of srcparam2[0]; the scale fit above would not notice a wrong width, since
    # a wider beam that still carries unit power fits almost as well.
    i_far = np.where(s > s_min)[0]
    prof = got[i_far, :]
    tot = prof.sum(axis=1)
    mean_y = (prof * ys[None, :]).sum(axis=1) / tot
    var_y = (prof * (ys[None, :] - mean_y[:, None]) ** 2).sum(axis=1) / tot
    width = np.sqrt(var_y)
    s_far = s[i_far]
    sigma_meas = float(np.sum(width * s_far) / np.sum(s_far**2))

    return scale, resid, sigma_meas, float(s_min)


def main(args):
    labels, spacing, origin, cfg = common.load_setup(args.setup)
    source, water = cfg["source"], cfg["water"]
    media = cfg["media"]

    if source.get("model") != "divergent_slit":
        raise SystemExit(
            "setup predates the divergent-slit source; re-run prepare.py"
        )
    if not np.allclose(spacing, spacing[0]):
        raise SystemExit(
            f"MCX's unitinmm is a single scalar, so the voxels must be "
            f"isotropic; got spacing {spacing}"
        )

    sigma = source["divergence"]
    print(f"grid    : {labels.shape} @ {spacing} mm")
    print(f"slit    : centre {np.round(source['position'], 2).tolist()} mm, "
          f"dir {source['direction']}, H={source['height']} mm")
    print(f"          {source['distance']:.1f} mm to the body centre "
          f"(x={source['x_center']:.2f}), standoff {source['standoff']:.2f} mm "
          f"to the front face (x={source['x_front']:.2f})")
    print(f"          divergence sigma={sigma:.6f} (slope), 1/e^2 half-angle "
          f"{np.degrees(source['theta_1e2']):.2f} deg")
    print(f"          -> spot sigma {sigma * source['standoff']:.2f} mm at the "
          f"front face")

    # ---- normalisation and divergence check ----------------------------
    print("\nchecking against the analytic water solution ...")
    scale, resid, sigma_meas, s_min = calibrate(
        source, spacing, water, args.cal_nphoton
    )
    print(f"  fit above s = {s_min:.1f} mm")
    print(f"  MCX->physical scale     = {scale:.6g}")
    print(f"  residual vs analytic    = {100*resid:.3f} %")
    print(f"  divergence recovered    = {sigma_meas:.6g} "
          f"(declared {sigma:.6g}, {100*(sigma_meas/sigma - 1):+.2f} %)")
    # With unitinmm set, MCX's normalised output *is* irradiance per unit
    # launched power, so the scale is a check, not a correction, and it is
    # deliberately not applied: it is fitted from a separate, noisier run, so
    # applying a 0.98 would inject bias rather than remove it.  A scale away
    # from 1 means the geometry is misdeclared.
    if resid > 0.05:
        print("  WARNING: residual above 5% -- check the source setup")
    if abs(scale - 1.0) > 0.05:
        raise SystemExit(
            f"calibration scale {scale:.4g} is not ~1: MCX geometry is "
            f"misdeclared (unitinmm? slit segment? grid spacing?). "
            f"Refusing to produce a comparison from it."
        )
    if abs(sigma_meas / sigma - 1.0) > 0.05:
        raise SystemExit(
            f"the simulated beam has slope width {sigma_meas:.4g} against the "
            f"declared {sigma:.4g}: srcparam2 is not being interpreted as "
            f"assumed.  Refusing to produce a comparison from it."
        )
    print("  -> normalisation and divergence verified; MCX output used as-is")

    # ---- the real run ---------------------------------------------------
    vol, remap, new_origin, pad_lo = build_volume(labels, spacing, origin, source)
    prop = [[0.0, 0.0, 1.0, 1.0],
            [water["mua"], water["mus"], water["g"], water["n"]]]
    for lab in sorted(remap, key=lambda L: remap[L]):
        m = media[lab]
        prop.append([m["mua"], m["mus"], m["g"], m["n"]])

    start, _ = slit_vectors(source)
    print(f"\nmouse-in-water volume: {vol.shape} ({vol.size/1e6:.1f} M voxels), "
          f"{len(prop)-1} media")
    print(f"  padded origin {np.round(new_origin,2).tolist()} mm, "
          f"slit end at voxel "
          f"{np.round((start - new_origin)/spacing, 2).tolist()}")
    print(f"  launching {args.nphoton:.3g} photons ...")

    flux = run(vol, prop, source, new_origin, spacing, args.nphoton)
    fluence = flux  # already irradiance per unit launched power

    # Crop back to the phantom grid so both codes share one index space
    sl = tuple(
        slice(pad_lo[i], pad_lo[i] + labels.shape[i]) for i in range(3)
    )
    fluence = np.ascontiguousarray(fluence[sl])

    out = os.path.join(os.path.dirname(args.setup) or ".", "mcx_fluence.npz")
    np.savez_compressed(
        out, fluence=fluence.astype(np.float32), spacing=spacing, origin=origin,
        scale=scale, residual=resid, sigma_measured=sigma_meas,
        nphoton=float(args.nphoton),
    )
    body = labels > 0
    print(f"\nfluence in body: min={fluence[body].min():.4g} "
          f"max={fluence[body].max():.4g} mean={fluence[body].mean():.4g} /mm^2")
    print(f"wrote {out}")

    with open(args.setup + ".json") as fid:
        meta = json.load(fid)
    meta.setdefault("mcx", {}).update(
        dict(scale=scale, residual=resid, sigma_measured=sigma_meas,
             nphoton=float(args.nphoton), n_media=len(prop) - 1,
             srctype="slit", bc=BC)
    )
    with open(args.setup + ".json", "w") as fid:
        json.dump(meta, fid, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="out/setup")
    ap.add_argument("--nphoton", type=float, default=3e8)
    ap.add_argument("--cal-nphoton", type=float, default=2e7)
    main(ap.parse_args())
