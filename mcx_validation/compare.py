"""Compare the diffusion approximation against the MCX Monte Carlo reference.

Three DA source models are compared against the same Monte Carlo run:

``robin``
    the beam enters as a diffuse influx through the surface (what the pipeline
    does);
``internal``
    the boundary is source-free and the beam is deposited as an isotropic
    source about one transport mean free path inside the tissue;
``dEdd``
    δ-Eddington: the forward peak of the phase function stays with the
    collimated beam (computed with DG1), which feeds the diffusion equation
    through an isotropic and a forward-dipole source.  Its fluence is diffuse
    *plus* collimated, since MCX's fluence counts both.

All three solve the identical diffusion operator on the identical mesh, so any
difference between them is entirely the way the light is injected.  Whichever
of the files exist are compared; none is individually required.

All fields live on the same voxel grid in the same units (irradiance per unit
launched power, 1/mm^2), so they can be compared directly -- no free scale
factor is fitted, though the best-fit scale is reported as a diagnostic.

The headline number is deliberately *not* a single whole-body error.  The DA is
known to fail near the entry surface, and to be noisy where MCX's fluence has
decayed by orders of magnitude.  So errors are reported against depth below the
surface, measured in transport mean free paths, which is the scale on which the
approximation is supposed to become valid.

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

# name -> (file, legend label, colour)
MODELS = (
    ("robin", "da_fluence.npz", "DA, Robin influx", "C3"),
    ("internal", "da_internal_fluence.npz", "DA, internal source", "C0"),
    ("dEdd", "da_dEdd_fluence.npz", "δ-Eddington", "C2"),
)


def load(setup):
    labels, spacing, origin, cfg = common.load_setup(setup)
    base = os.path.dirname(setup) or "."
    mcx = np.load(os.path.join(base, "mcx_fluence.npz"))
    das = {}
    for key, fname, legend, colour in MODELS:
        path = os.path.join(base, fname)
        if os.path.exists(path):
            das[key] = dict(data=np.load(path), legend=legend, colour=colour)
    if not das:
        raise SystemExit(
            "no DA result found; run run_da.py --source robin|internal and/or "
            "run_dEdd.py first"
        )
    return labels, spacing, origin, cfg, mcx, das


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
    labels, spacing, origin, cfg, mcx, das = load(args.setup)
    phi_mc = mcx["fluence"].astype(np.float64)
    for m in das.values():
        m["phi"] = m["data"]["fluence"].astype(np.float64)
    media, source = cfg["media"], cfg["source"]

    body = labels > 0
    depth = depth_map(body, spacing)

    # A representative transport mean free path, volume-weighted over the body
    musp_vol = np.zeros_like(phi_mc)
    for label, m in media.items():
        musp_vol[labels == label] = m["musp"]
    musp_typ = float(np.median(musp_vol[body]))
    mfp = 1.0 / musp_typ

    print("=" * 78)
    print("  Diffusion approximation vs MCX Monte Carlo")
    print("=" * 78)
    print(f"grid            : {labels.shape} @ {spacing[0]:.3f} mm")
    print(f"body voxels     : {body.sum():,}")
    print(f"typical mu_s'   : {musp_typ:.3f} /mm  ->  transport mfp = {mfp:.3f} mm")
    print(f"MCX photons     : {mcx['nphoton']:.3g}, calibration scale "
          f"{float(mcx['scale']):.4f} (resid {100*float(mcx['residual']):.2f}%)")
    d0 = next(iter(das.values()))["data"]
    print(f"DA mesh         : {int(d0['n_tet']):,} tets, "
          f"{int(d0['n_dofs']):,} dofs, A={float(d0['A']):.4f}")
    for key, m in das.items():
        line = (f"  {key:9s}     injected {float(m['data']['power_in']):.4f} W "
                f"of {float(source['power']):.0f} W launched")
        if "deposition_mean_depth" in m["data"]:
            line += (f"; deposited at mean depth "
                     f"{float(m['data']['deposition_mean_depth']):.3f} mm "
                     f"({float(m['data']['deposition_mean_depth'])/mfp:.2f} mfp)")
        print(line)

    # ---- metrics by depth ------------------------------------------------
    # Restrict to voxels MCX actually resolves: below ~1e-4 of peak the Monte
    # Carlo estimate is dominated by photon noise, not by any DA error.
    floor = args.floor * phi_mc[body].max()
    resolved = body & (phi_mc > floor)
    print(f"\nnoise floor     : {floor:.3g} /mm^2 "
          f"({100*resolved.sum()/body.sum():.1f}% of body above it)")

    edges_mfp = [0, 1, 2, 3, 5, 8, np.inf]
    hdr = f"\n{'depth (mfp)':>12} {'depth (mm)':>16} {'voxels':>9}"
    for key in das:
        hdr += f" | {key + ' DA/MC':>13} {'med |rel|':>10} {'logRMSE':>8}"
    print(hdr)
    rows = []
    for lo, hi in zip(edges_mfp[:-1], edges_mfp[1:]):
        sel = resolved & (depth >= lo * mfp) & (depth < hi * mfp)
        res = {k: metrics(m["phi"], phi_mc, sel) for k, m in das.items()}
        if any(r is None or "median_ratio" not in r for r in res.values()):
            continue
        lbl = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}"
        mm = (f"{lo*mfp:.2f}-{hi*mfp:.2f}" if np.isfinite(hi)
              else f">{lo*mfp:.2f}")
        line = (f"{lbl:>12} {mm:>16} "
                f"{next(iter(res.values()))['n_positive']:>9,}")
        for k in das:
            r = res[k]
            line += (f" | {r['median_ratio']:>13.3f} "
                     f"{100*r['rel_median_abs']:>9.1f}% {r['log_rmse']:>8.3f}")
        print(line)
        rows.append(dict(depth_mfp=lbl, depth_mm=mm,
                         models={k: res[k] for k in das}))

    # ---- entry layer -----------------------------------------------------
    # The depth bins above measure depth from *any* surface, so the first one
    # mixes the face the beam enters through with the dark far side.  Where the
    # collimated beam is still alive is where the source models differ most, so
    # report it on its own.  The layer is defined by the δ-Eddington collimated
    # field, when there is one.
    entry = None
    lit_src = next((m for m in das.values()
                    if "collimated_fluence" in m["data"]), None)
    if lit_src is not None:
        phi_c = lit_src["data"]["collimated_fluence"].astype(np.float64)
        lit = resolved & (phi_c > args.lit * phi_c[body].max())
        print(f"\nentry layer     : {lit.sum():,} voxels where the collimated "
              f"beam exceeds {args.lit:g} of its peak "
              f"(mean depth {depth[lit].mean():.2f} mm)")
        entry = dict(n=int(lit.sum()), threshold=args.lit,
                     mean_depth=float(depth[lit].mean()), models={})
        for key, m in das.items():
            r = m["phi"][lit] / phi_mc[lit]
            q1, med, q3 = np.percentile(r, [25, 50, 75])
            print(f"  {key:9s} median DA/MC = {med:.3f}, IQR [{q1:.3f}, {q3:.3f}]")
            entry["models"][key] = dict(median_ratio=float(med), q1=float(q1),
                                        q3=float(q3))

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
    p_launch = float(source["power"])
    print(f"\nenergy balance (absorbed in body, per {p_launch:.0f} W launched):")
    print(f"  MCX       {abs_mc:.4f} W ({100*abs_mc/p_launch:.1f}%)")
    energy = dict(absorbed_mcx=abs_mc, launched=p_launch)
    for key, m in das.items():
        a = float((mua_vol * m["phi"])[body].sum() * dV)
        print(f"  {key:9s} {a:.4f} W ({100*a/p_launch:.1f}%)   "
              f"DA/MCX = {a/abs_mc:.3f}")
        energy[f"absorbed_{key}"] = a
        energy[f"ratio_{key}"] = a / abs_mc
        # The internal-source model leaves the unscattered beam out of the
        # diffusion field by construction, but MCX's voxel fluence contains it,
        # so the budgets are only comparable once it is added back.
        if "ballistic_absorbed" in m["data"]:
            bal = float(m["data"]["ballistic_absorbed"])
            print(f"  {'':9s} + {bal:.4f} W absorbed ballistically, never "
                  f"diffuse = {a + bal:.4f} W   DA/MCX = {(a + bal)/abs_mc:.3f}")
            energy[f"ballistic_{key}"] = bal
            energy[f"ratio_with_ballistic_{key}"] = (a + bal) / abs_mc
        # The δ-Eddington fluence already contains the collimated beam; show
        # how the absorbed power splits between the two parts.
        if "collimated_fluence" in m["data"]:
            phi_c = m["data"]["collimated_fluence"].astype(np.float64)
            a_c = float((mua_vol * phi_c)[body].sum() * dV)
            print(f"  {'':9s}   of which {a_c:.4f} W collimated, "
                  f"{a - a_c:.4f} W diffuse")
            energy[f"absorbed_collimated_{key}"] = a_c

    print()
    summary_models = {}
    for key, m in das.items():
        overall = metrics(m["phi"], phi_mc, resolved)
        deep = metrics(m["phi"], phi_mc, resolved & (depth >= 2 * mfp))
        m["overall"], m["deep"] = overall, deep
        print(f"{key:9s} overall : median DA/MC = {overall['median_ratio']:.3f}, "
              f"median |rel err| = {100*overall['rel_median_abs']:.1f}%, "
              f"log-corr = {overall['pearson_log']:.4f}")
        print(f"{'':9s} >2 mfp  : median DA/MC = {deep['median_ratio']:.3f}, "
              f"median |rel err| = {100*deep['rel_median_abs']:.1f}%, "
              f"log-corr = {deep['pearson_log']:.4f}")
        summary_models[key] = dict(
            overall=overall, deeper_than_2mfp=deep,
            n_tet=int(m["data"]["n_tet"]), n_dofs=int(m["data"]["n_dofs"]),
            A=float(m["data"]["A"]), r_eff=float(m["data"]["r_eff"]),
            power_in=float(m["data"]["power_in"]),
            absorbed=energy[f"absorbed_{key}"], absorbed_ratio=energy[f"ratio_{key}"],
        )
        for extra in ("deposition_mean_depth", "deposition_median_depth",
                      "converted_power", "collimated_absorbed",
                      "collimated_out", "diffuse_escaped",
                      "raytrace_ray_converted", "raytrace_ratio_median"):
            if extra in m["data"]:
                summary_models[key][extra] = float(m["data"][extra])

    # ---- figures ---------------------------------------------------------
    os.makedirs(args.figdir, exist_ok=True)
    nx, ny, nz = labels.shape
    y_c = int(np.clip(round((source["position"][1] - origin[1]) / spacing[1]),
                      0, ny - 1))
    z_c = int(np.clip(round((source["position"][2] - origin[2]) / spacing[2]),
                      0, nz - 1))
    xs = origin[0] + (np.arange(nx) + 0.5) * spacing[0]
    ys = origin[1] + (np.arange(ny) + 0.5) * spacing[1]

    for m in das.values():
        r = np.full_like(phi_mc, np.nan)
        np.divide(m["phi"], phi_mc, out=r, where=resolved)
        m["ratio"] = r

    # (1) depth profile along the beam axis + agreement vs depth
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    col = body[:, y_c, z_c]
    ax[0].semilogy(xs[col], phi_mc[:, y_c, z_c][col], "k-", lw=2, label="MCX")
    for m in das.values():
        ax[0].semilogy(xs[col], m["phi"][:, y_c, z_c][col], "--", lw=1.8,
                       color=m["colour"], label=m["legend"])
        if "collimated_fluence" in m["data"]:
            phi_c = m["data"]["collimated_fluence"][:, y_c, z_c][col]
            keep = phi_c > 1e-6 * phi_c.max()
            ax[0].semilogy(xs[col][keep], phi_c[keep], ":", lw=1.4,
                           color=m["colour"],
                           label=f"{m['legend']}, collimated part")
    ax[0].set_xlabel("x (mm)  —  beam axis")
    ax[0].set_ylabel(r"fluence  $\phi$  (mm$^{-2}$ per W)")
    ax[0].set_title(f"Along the beam axis (y={ys[y_c]:.1f} mm, z-slice {z_c})")
    ax[0].legend(); ax[0].grid(alpha=.3)

    d_flat = depth[resolved] / mfp
    bins = np.linspace(0, min(12, d_flat.max()), 25)
    idx = np.digitize(d_flat, bins)
    ctr = 0.5 * (bins[1:] + bins[:-1])
    for m in das.values():
        r_flat = m["ratio"][resolved]
        med, q1, q3 = [], [], []
        for i in range(1, len(bins)):
            sel = r_flat[idx == i]
            sel = sel[np.isfinite(sel)]
            if sel.size:
                med.append(np.median(sel))
                q1.append(np.percentile(sel, 25))
                q3.append(np.percentile(sel, 75))
            else:
                med.append(np.nan); q1.append(np.nan); q3.append(np.nan)
        ax[1].fill_between(ctr, q1, q3, alpha=.18, color=m["colour"])
        ax[1].plot(ctr, med, "-", lw=2, color=m["colour"], label=m["legend"])
    ax[1].axhline(1.0, color="k", ls=":", lw=1)
    ax[1].set_xlabel("depth below surface (transport mean free paths)")
    ax[1].set_ylabel("DA / MCX")
    ax[1].set_ylim(0, 2.0)
    ax[1].set_title("Agreement vs depth (median, IQR)")
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "profiles.png"), dpi=140)
    plt.close(fig)

    # (2) slices through the slit centre: fields on top, ratios below
    sl = body[:, :, z_c]
    vmax = phi_mc[:, :, z_c][sl].max() if sl.any() else 1.0
    norm = matplotlib.colors.LogNorm(vmin=vmax * 1e-5, vmax=vmax)
    ncol = 1 + len(das)
    fig, ax = plt.subplots(2, ncol, figsize=(5.0 * ncol, 8.4))
    ext = [ys[0], ys[-1], xs[0], xs[-1]]
    panels = [(phi_mc, "MCX")] + [(m["phi"], m["legend"]) for m in das.values()]
    for a, (f, t) in zip(ax[0], panels):
        img = np.where(sl, f[:, :, z_c], np.nan)
        h = a.imshow(img, origin="lower", extent=ext, norm=norm, cmap="inferno")
        a.set_title(t); a.set_xlabel("y (mm)"); a.set_ylabel("x (mm)")
        plt.colorbar(h, ax=a, label=r"$\phi$ (mm$^{-2}$ per W)")
    ax[1][0].axis("off")
    for a, m in zip(ax[1][1:], das.values()):
        img = np.where(resolved[:, :, z_c], m["ratio"][:, :, z_c], np.nan)
        h = a.imshow(img, origin="lower", extent=ext, cmap="RdBu_r",
                     vmin=0.25, vmax=1.75)
        a.set_title(f"{m['legend']} / MCX")
        a.set_xlabel("y (mm)"); a.set_ylabel("x (mm)")
        plt.colorbar(h, ax=a, label="ratio")
    fig.suptitle(f"z = {origin[2] + (z_c + .5) * spacing[2]:.1f} mm "
                 f"(slit centre); beam enters from -x")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "slices.png"), dpi=140)
    plt.close(fig)

    # (3) scatter, deeper than 2 mfp
    sel = resolved & (depth >= 2 * mfp)
    pick = np.random.default_rng(0).choice(
        np.flatnonzero(sel.ravel()), size=min(40000, int(sel.sum())), replace=False)
    fig, ax = plt.subplots(1, len(das), figsize=(5.2 * len(das), 5),
                           squeeze=False)
    lim = [phi_mc[sel].min(), phi_mc[sel].max()]
    for a, m in zip(ax[0], das.values()):
        a.loglog(phi_mc.ravel()[pick], m["phi"].ravel()[pick], ".", ms=1.5,
                 alpha=.25, color=m["colour"])
        a.loglog(lim, lim, "k-", lw=1, label="1:1")
        for f in (2, 0.5):
            a.loglog(lim, [f * v for v in lim], "k--", lw=.8, alpha=.6)
        a.set_xlabel(r"MCX $\phi$ (mm$^{-2}$ per W)")
        a.set_ylabel(r"DA $\phi$ (mm$^{-2}$ per W)")
        a.set_title(f"{m['legend']}, deeper than 2 mfp\n"
                    f"median DA/MC = {m['deep']['median_ratio']:.3f}  "
                    f"(dashed: factor 2)")
        a.legend(); a.grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "scatter.png"), dpi=140)
    plt.close(fig)

    summary = dict(
        grid=list(labels.shape), spacing=float(spacing[0]),
        musp_typical=musp_typ, transport_mfp=mfp,
        noise_floor=float(floor),
        by_depth=rows, entry_layer=entry, energy=energy, models=summary_models,
        mcx=dict(nphoton=float(mcx["nphoton"]), scale=float(mcx["scale"]),
                 residual=float(mcx["residual"])),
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
    ap.add_argument("--lit", type=float, default=1e-3,
                    help="entry layer: collimated fluence above this fraction "
                         "of its peak (needs the δ-Eddington result)")
    main(ap.parse_args())
