"""Compare the diffusion approximation against the MCX Monte Carlo reference.

Both fields live on the same voxel grid in the same units (irradiance per unit
launched power, 1/mm^2), so they can be compared directly -- no free scale
factor is fitted, though the best-fit scale is reported as a diagnostic.

The headline number is deliberately *not* a single whole-body error.  The DA is
known to fail near the entry surface, where it treats a collimated beam as a
diffuse influx, and to be noisy in MCX where the fluence has decayed by orders
of magnitude.  So errors are reported against depth below the surface, measured
in transport mean free paths, which is the scale on which the approximation is
supposed to become valid.

Usage
-----
    python compare.py [--setup out/setup] [--figdir out]
"""

import argparse
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import ndimage  # noqa: E402

import common  # noqa: E402


def load(setup):
    labels, spacing, origin, cfg = common.load_setup(setup)
    base = os.path.dirname(setup) or "."
    mcx = np.load(os.path.join(base, "mcx_fluence.npz"))
    da = np.load(os.path.join(base, "da_fluence.npz"))
    return labels, spacing, origin, cfg, mcx, da


def depth_map(body, spacing):
    """Distance from each body voxel to the nearest non-body voxel, in mm."""
    return ndimage.distance_transform_edt(body, sampling=spacing)


def metrics(a, b, mask):
    """Agreement of ``a`` (DA) with ``b`` (MCX) over ``mask``."""
    if mask.sum() == 0:
        return None
    x, y = a[mask].astype(np.float64), b[mask].astype(np.float64)
    good = (y > 0) & (x > 0)
    out = dict(n=int(mask.sum()), n_positive=int(good.sum()))
    if good.sum() < 10:
        return out
    x, y = x[good], y[good]
    out["median_ratio"] = float(np.median(x / y))
    out["rel_rms"] = float(np.sqrt(np.mean(((x - y) / y) ** 2)))
    out["rel_median_abs"] = float(np.median(np.abs(x - y) / y))
    out["best_fit_scale"] = float(np.sum(x * y) / np.sum(x * x))
    lx, ly = np.log(x), np.log(y)
    out["log_rmse"] = float(np.sqrt(np.mean((lx - ly) ** 2)))
    out["pearson_log"] = float(np.corrcoef(lx, ly)[0, 1])
    return out


def main(args):
    labels, spacing, origin, cfg, mcx, da = load(args.setup)
    phi_mc = mcx["fluence"].astype(np.float64)
    phi_da = da["fluence"].astype(np.float64)
    media, source = cfg["media"], cfg["source"]

    body = labels > 0
    depth = depth_map(body, spacing)

    # A representative transport mean free path, volume-weighted over the body
    musp_vol = np.zeros_like(phi_mc)
    for label, m in media.items():
        musp_vol[labels == label] = m["musp"]
    musp_typ = float(np.median(musp_vol[body]))
    mfp = 1.0 / musp_typ

    print("=" * 72)
    print("  Diffusion approximation vs MCX Monte Carlo")
    print("=" * 72)
    print(f"grid            : {labels.shape} @ {spacing[0]:.3f} mm")
    print(f"body voxels     : {body.sum():,}")
    print(f"typical mu_s'   : {musp_typ:.3f} /mm  ->  transport mfp = {mfp:.3f} mm")
    print(f"MCX photons     : {mcx['nphoton']:.3g}, calibration scale "
          f"{float(mcx['scale']):.4f} (resid {100*float(mcx['residual']):.2f}%)")
    print(f"DA mesh         : {int(da['n_tet']):,} tets, "
          f"{int(da['n_dofs']):,} dofs, A={float(da['A']):.4f}")

    # ---- metrics by depth ------------------------------------------------
    # Restrict to voxels MCX actually resolves: below ~1e-4 of peak the Monte
    # Carlo estimate is dominated by photon noise, not by any DA error.
    floor = args.floor * phi_mc[body].max()
    resolved = body & (phi_mc > floor)
    print(f"\nnoise floor     : {floor:.3g} /mm^2 "
          f"({100*resolved.sum()/body.sum():.1f}% of body above it)")

    edges_mfp = [0, 1, 2, 3, 5, 8, np.inf]
    print(f"\n{'depth (mfp)':>12} {'depth (mm)':>18} {'voxels':>9} "
          f"{'med DA/MC':>10} {'med |rel|':>10} {'log RMSE':>9}")
    rows = []
    for lo, hi in zip(edges_mfp[:-1], edges_mfp[1:]):
        m = resolved & (depth >= lo * mfp) & (depth < hi * mfp)
        r = metrics(phi_da, phi_mc, m)
        if r is None or "median_ratio" not in r:
            continue
        lbl = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}"
        mm = (f"{lo*mfp:.2f}-{hi*mfp:.2f}" if np.isfinite(hi)
              else f">{lo*mfp:.2f}")
        print(f"{lbl:>12} {mm:>18} {r['n_positive']:>9,} "
              f"{r['median_ratio']:>10.3f} {100*r['rel_median_abs']:>9.1f}% "
              f"{r['log_rmse']:>9.3f}")
        rows.append(dict(depth_mfp=lbl, depth_mm=mm, **r))

    # ---- energy balance --------------------------------------------------
    # Steady state with no internal source: the power absorbed in the body is
    # exactly the net power that crossed the surface inwards.  Comparing the
    # two codes' absorbed power isolates "how much of the beam actually got in"
    # from "how it was distributed once inside".
    mua_vol = np.zeros_like(phi_mc)
    for label, m in media.items():
        mua_vol[labels == label] = m["mua"]
    dV = float(np.prod(spacing))
    abs_mc = float((mua_vol * phi_mc)[body].sum() * dV)
    abs_da = float((mua_vol * phi_da)[body].sum() * dV)
    p_launch = float(source["power"])
    print(f"\nenergy balance (absorbed in body, per {p_launch:.0f} W launched):")
    print(f"  MCX {abs_mc:.4f} W ({100*abs_mc/p_launch:.1f}%)   "
          f"DA {abs_da:.4f} W ({100*abs_da/p_launch:.1f}%)   "
          f"DA/MCX = {abs_da/abs_mc:.3f}")
    print(f"  the DA delivered {100*float(da['power_in'])/p_launch:.1f}% of the "
          f"launched power to the surface, so the shortfall is light the DA "
          f"re-emits rather than light it never received")

    overall = metrics(phi_da, phi_mc, resolved)
    deep = metrics(phi_da, phi_mc, resolved & (depth >= 2 * mfp))
    print(f"\noverall (resolved body): median DA/MC = {overall['median_ratio']:.3f}, "
          f"median |rel err| = {100*overall['rel_median_abs']:.1f}%, "
          f"log-corr = {overall['pearson_log']:.4f}")
    print(f"deeper than 2 mfp      : median DA/MC = {deep['median_ratio']:.3f}, "
          f"median |rel err| = {100*deep['rel_median_abs']:.1f}%, "
          f"log-corr = {deep['pearson_log']:.4f}")

    # ---- figures ---------------------------------------------------------
    os.makedirs(args.figdir, exist_ok=True)
    nx, ny, nz = labels.shape
    y_c = int(round((source["position"][1] - origin[1]) / spacing[1]))
    z_c = int(round((source["position"][2] - origin[2]) / spacing[2]))
    y_c = int(np.clip(y_c, 0, ny - 1))
    z_c = int(np.clip(z_c, 0, nz - 1))
    xs = origin[0] + (np.arange(nx) + 0.5) * spacing[0]
    ys = origin[1] + (np.arange(ny) + 0.5) * spacing[1]

    # (1) depth profile along the beam axis
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    col = body[:, y_c, z_c]
    ax[0].semilogy(xs[col], phi_mc[:, y_c, z_c][col], "k-", lw=1.8, label="MCX")
    ax[0].semilogy(xs[col], phi_da[:, y_c, z_c][col], "C3--", lw=1.8, label="DA")
    ax[0].set_xlabel("x (mm)  —  beam axis")
    ax[0].set_ylabel(r"fluence  $\phi$  (mm$^{-2}$ per W)")
    ax[0].set_title(f"Along the beam axis (y={ys[y_c]:.1f} mm, z-slice {z_c})")
    ax[0].legend(); ax[0].grid(alpha=.3)

    ratio = np.full_like(phi_mc, np.nan)
    np.divide(phi_da, phi_mc, out=ratio, where=resolved)
    d_flat, r_flat = depth[resolved] / mfp, ratio[resolved]
    bins = np.linspace(0, min(12, d_flat.max()), 25)
    idx = np.digitize(d_flat, bins)
    med = [np.median(r_flat[idx == i]) for i in range(1, len(bins))]
    q1 = [np.percentile(r_flat[idx == i], 25) if (idx == i).sum() else np.nan
          for i in range(1, len(bins))]
    q3 = [np.percentile(r_flat[idx == i], 75) if (idx == i).sum() else np.nan
          for i in range(1, len(bins))]
    ctr = 0.5 * (bins[1:] + bins[:-1])
    ax[1].fill_between(ctr, q1, q3, alpha=.25, color="C0", label="IQR")
    ax[1].plot(ctr, med, "C0-", lw=2, label="median")
    ax[1].axhline(1.0, color="k", ls=":", lw=1)
    ax[1].set_xlabel("depth below surface (transport mean free paths)")
    ax[1].set_ylabel("DA / MCX")
    ax[1].set_ylim(0, 2.5)
    ax[1].set_title("Agreement vs depth")
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "profiles.png"), dpi=140)
    plt.close(fig)

    # (2) slices through the slit centre
    vmax = phi_mc[:, :, z_c][body[:, :, z_c]].max() if body[:, :, z_c].any() else 1
    vmin = vmax * 1e-5
    norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ext = [ys[0], ys[-1], xs[0], xs[-1]]
    for a, f, t in ((ax[0], phi_mc, "MCX"), (ax[1], phi_da, "Diffusion approx.")):
        img = np.where(body[:, :, z_c], f[:, :, z_c], np.nan)
        h = a.imshow(img, origin="lower", extent=ext, norm=norm, cmap="inferno")
        a.set_title(t); a.set_xlabel("y (mm)"); a.set_ylabel("x (mm)")
        plt.colorbar(h, ax=a, label=r"$\phi$ (mm$^{-2}$ per W)")
    img = np.where(resolved[:, :, z_c], ratio[:, :, z_c], np.nan)
    h = ax[2].imshow(img, origin="lower", extent=ext, cmap="RdBu_r",
                     vmin=0.25, vmax=1.75)
    ax[2].set_title("DA / MCX"); ax[2].set_xlabel("y (mm)"); ax[2].set_ylabel("x (mm)")
    plt.colorbar(h, ax=ax[2], label="ratio")
    fig.suptitle(f"z = {origin[2] + (z_c + .5) * spacing[2]:.1f} mm "
                 f"(slit centre); beam enters from -x")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "slices.png"), dpi=140)
    plt.close(fig)

    # (3) scatter
    fig, a = plt.subplots(figsize=(5.2, 5))
    sel = resolved & (depth >= 2 * mfp)
    s = np.random.default_rng(0).choice(
        np.flatnonzero(sel.ravel()), size=min(40000, sel.sum()), replace=False)
    a.loglog(phi_mc.ravel()[s], phi_da.ravel()[s], ".", ms=1.5, alpha=.25)
    lim = [phi_mc[sel].min(), phi_mc[sel].max()]
    a.loglog(lim, lim, "k-", lw=1, label="1:1")
    for f, ls in ((2, "--"), (0.5, "--")):
        a.loglog(lim, [f * v for v in lim], "k" + ls, lw=.8, alpha=.6)
    a.set_xlabel(r"MCX $\phi$ (mm$^{-2}$ per W)")
    a.set_ylabel(r"DA $\phi$ (mm$^{-2}$ per W)")
    a.set_title(f"Deeper than 2 mfp ({mfp*2:.1f} mm)\n"
                f"median DA/MC = {deep['median_ratio']:.3f}  "
                f"(dashed: factor 2)")
    a.legend(); a.grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "scatter.png"), dpi=140)
    plt.close(fig)

    summary = dict(
        grid=list(labels.shape), spacing=float(spacing[0]),
        musp_typical=musp_typ, transport_mfp=mfp,
        noise_floor=float(floor), overall=overall, deeper_than_2mfp=deep,
        by_depth=rows,
        energy=dict(absorbed_mcx=abs_mc, absorbed_da=abs_da,
                    ratio=abs_da / abs_mc, launched=p_launch),
        mcx=dict(nphoton=float(mcx["nphoton"]), scale=float(mcx["scale"]),
                 residual=float(mcx["residual"])),
        da=dict(n_tet=int(da["n_tet"]), n_dofs=int(da["n_dofs"]),
                A=float(da["A"]), r_eff=float(da["r_eff"]),
                power_in=float(da["power_in"])),
    )
    out = os.path.join(args.figdir, "comparison.json")
    with open(out, "w") as fid:
        json.dump(summary, fid, indent=2)
    print(f"\nfigures + summary written to {args.figdir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="out/setup")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--floor", type=float, default=1e-4,
                    help="MCX noise floor as a fraction of peak body fluence")
    main(ap.parse_args())
