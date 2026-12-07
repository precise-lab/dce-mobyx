r"""Diagnostic: error of the voxel ray trace on a flat slab, against resolution.

:func:`common.ballistic_source` -- the polar ray trace behind ``run_da.py
--source internal`` and behind ``run_dEdd.py``'s cross-check -- on a
homogeneous slab with a flat face, lit by the comparison's divergent slit.
There the power it extinguishes and the mean depth at which it deposits are
known exactly, so its discretisation error can be read off directly, at
several voxel sizes.

The medium is the setup's dominant tissue, with either set of coefficients:

``--coefficients dEdd``
    extinction ``mu_t^* = mu_a + mu_s'(1+g)``, as in ``run_dEdd.py``'s
    cross-check;
``--coefficients internal``
    extinction ``mu_t' = mu_a + mu_s'``, as in ``run_da.py --source internal``.

Closed form
-----------
The water is made non-absorbing, so the whole launched power ``P`` reaches the
slab.  The slit is 40 mm upstream, which puts the slab's sides more than six
spot widths out, so no light reaches them.  A ray of slope ``u`` crosses a slab
of thickness ``L`` over a path ``l_u = L sqrt(1+u^2)``.  Averaging over the
slit's Gaussian ``g_sigma(u)``,

.. math::
   P_{\rm ext} = P \int g_\sigma(u)\,\big(1 - e^{-\mu l_u}\big)\,du ,
   \qquad
   \bar\ell = \frac{\int g_\sigma(u)\,\big(1/\mu - l_u e^{-\mu l_u}
              /(1 - e^{-\mu l_u})\big)\big(1 - e^{-\mu l_u}\big)\,du}
              {\int g_\sigma(u)\,\big(1 - e^{-\mu l_u}\big)\,du} .

Not run by ``run_all.sh``.  Pure NumPy, serial; needs only ``out/setup``.

Usage
-----
    python diag_raytrace_slab.py [--coefficients dEdd|internal] [--h 0.6 0.3 0.15]
"""

import argparse

import numpy as np

import common
from run_dEdd import delta_eddington

#: Slit position relative to the slab's front face, and the slab's transverse
#: extent: far enough that the sides see no light, close enough to stay cheap.
STANDOFF = 40.0      # mm
HALF_Y, HALF_Z = 16.0, 12.0


def closed_form(mu, L, divergence):
    """Extinguished fraction and mean deposition path length (see docstring)."""
    u = np.linspace(-10.0, 10.0, 20001) * divergence
    w = np.exp(-0.5 * (u / divergence) ** 2)
    w /= np.trapezoid(w, u)
    lu = L * np.sqrt(1.0 + u * u)
    ext = 1.0 - np.exp(-mu * lu)
    mean = 1.0 / mu - lu * np.exp(-mu * lu) / ext
    p_ext = np.trapezoid(w * ext, u)
    return p_ext, np.trapezoid(w * ext * mean, u) / p_ext


def main(args):
    labels, _, _, cfg = common.load_setup(args.setup)
    label, m = common.dominant_medium(labels, cfg["media"])
    if args.coefficients == "dEdd":
        scatter = delta_eddington(m["mua"], m["musp"], m["g"])[0]
    else:
        scatter = m["musp"]
    mu = m["mua"] + scatter
    media = {1: dict(mua=m["mua"], musp=scatter)}
    src = dict(model="divergent_slit", position=[-STANDOFF, 0.0, 0.0],
               direction=[1.0, 0.0, 0.0], height=common.SLIT_HEIGHT,
               divergence=common.SLIT_DIVERGENCE, power=1.0)
    want_ext, want_depth = closed_form(mu, args.thickness, src["divergence"])

    print(f"medium: label {label} ({m['tissue']}), {args.coefficients} "
          f"coefficients: extinction {mu:.4f} /mm (1/mu = {1/mu:.3f} mm); "
          f"slab {args.thickness:g} mm thick\n")
    print(f"{'h (mm)':>7} {'voxels per 1/mu':>16} {'extinguished (W)':>17} "
          f"{'error':>8} {'mean depth (mm)':>16} {'error':>8}")
    for h in args.h:
        n = [int(round(args.thickness / h)), int(round(2 * HALF_Y / h)),
             int(round(2 * HALF_Z / h))]
        slab = np.ones(n, dtype=np.int32)
        _, info = common.ballistic_source(
            slab, np.full(3, h), np.array([0.0, -HALF_Y, -HALF_Z]), media,
            dict(mua=0.0), src)
        ext = info["converted_power"] + info["ballistic_absorbed"]
        print(f"{h:7.3f} {1/(mu*h):16.2f} {ext:17.4f} "
              f"{100*(ext/want_ext - 1):+7.2f}% {info['mean_depth']:16.3f} "
              f"{100*(info['mean_depth']/want_depth - 1):+7.2f}%")
    print(f"{'exact':>7} {'':16} {want_ext:17.4f} {'':8} {want_depth:16.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", default="out/setup")
    ap.add_argument("--coefficients", choices=("dEdd", "internal"),
                    default="dEdd")
    ap.add_argument("--h", type=float, nargs="+", default=[0.6, 0.3, 0.15],
                    help="voxel sizes (mm)")
    ap.add_argument("--thickness", type=float, default=6.0, help="slab (mm)")
    main(ap.parse_args())
