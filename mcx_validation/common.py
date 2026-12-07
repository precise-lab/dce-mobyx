"""Shared setup for the MCX / diffusion-approximation comparison.

Everything that both codes must agree on lives here: the geometry, the
piecewise-constant optical properties, and the source placement.  The whole
point of the comparison is that MCX and the DA solve the *same* problem, so
neither runner is allowed to derive these independently.

Conventions
-----------
Lengths are millimetres, so absorption/scattering coefficients are 1/mm.
The phantom voxel grid is indexed ``[i, j, k]`` -> ``(x, y, z)``; ``origin`` is
the physical coordinate of voxel centre ``[0, 0, 0]``'s lower corner.
"""

import csv
import json
import os

import h5py
import numpy as np

PHANTOM = os.environ.get(
    "MOBY_PHANTOM", "/scratch/uvilla/dce-moby/phantom_anatomy_0.h5"
)

WAVELENGTH = 800.0  # nm

#: "First frame" of the pipeline: run_optical_model2.py starts at start_time
#: = -36 s, before the contrast agent bolus (AIF.T0 = 0), so the contrast-agent
#: concentration is identically zero and this is the baseline anatomy.
FRAME_TIME = -36.0  # s

#: Oxygen saturation prescribed per tissue, as in the production pipeline.
SAT_MAP = {"artery": 0.98, "vein": 0.7, "tumor": 0.371, "tumor_core": 0}

#: Refractive indices.  Tissue is the usual soft-tissue value; the coupling
#: medium is water.  The mismatch is what the Robin BC correction accounts for.
N_TISSUE = 1.37
N_WATER = 1.33

#: Water as the coupling medium: absorption from the measured spectrum at
#: WAVELENGTH, scattering neglected.
WATER_MUS = 0.0
WATER_G = 1.0

# ---- source -----------------------------------------------------------------
SLIT_HEIGHT = 20.0  # mm, extent of the slit along z

#: Distance from the slit to the *centre* of the mouse, along the beam axis.
SLIT_DISTANCE = 80.0  # mm

#: Half-angle at which the slit's angular profile has fallen to 1/e^2 of its
#: on-axis value, measured across the slit (in the plane spanned by the beam
#: axis and the slit normal).  The slit is a *line*: it has no width of its own,
#: so the spot it paints on the mouse is set entirely by this divergence.
SLIT_THETA_1E2 = np.radians(7.5)

#: Standard deviation of the launch *slope* ``tan(theta)``, which is what MCX's
#: ``srcparam2[0]`` actually is (see ``run_mcx.py``).  A Gaussian in the slope,
#: ``p(u) = exp(-u^2 / 2 sigma^2)``, reaches 1/e^2 at ``u = 2 sigma``, so
#: ``sigma = tan(theta_1e2) / 2``.  At these angles ``tan(theta) ~= theta`` to
#: 0.6%, so this is also the angular standard deviation in radians to that
#: accuracy.
SLIT_DIVERGENCE = 0.5 * np.tan(SLIT_THETA_1E2)

SOURCE_POWER = 1.0  # W; both codes are normalised per unit launched power

# ---- default geometry crop --------------------------------------------------
# The production pipeline meshes z voxels 140..410; the imaging FOV is
# z = 26.25..56.25 mm (voxels 175..375).  The slit is centred on the FOV.
ZMIN, ZMAX = 140, 410


def _tissue_table():
    """Per-label (g, mu_s_ref, ref_wavelength, b_exponent) from the moby CSV."""
    here = os.path.dirname(os.path.abspath(__file__))
    # the mobyx package sits next to this directory and carries its own data
    fname = os.path.join(os.path.dirname(here), "mobyx", "tissue_composition.csv")
    table = {}
    with open(fname, newline="") as fid:
        for row in csv.DictReader(fid):
            table[int(row["label"])] = dict(
                tissue=row["tissue"],
                g=float(row["g"]),
                mu_s_ref=float(row["mu_s_ref"]),
                ref_wavelength=float(row["ref_wavelength"]),
                b_exponent=float(row["b_exponent"]),
            )
    return table


def load_phantom(path=PHANTOM, zmin=ZMIN, zmax=ZMAX, downsample=1):
    """Load the voxel phantom, crop in z, optionally coarsen.

    Returns
    -------
    labels : (nx, ny, nz) uint8
    spacing : (3,) float -- voxel size in mm after coarsening
    origin : (3,) float -- physical coordinate of the grid's lower corner
    """
    with h5py.File(path, "r") as fid:
        dset = fid["/phantom"]
        h = np.asarray(dset.attrs["spacing"], dtype=np.float64)
        labels = dset[:, :, zmin:zmax].astype(np.uint8)

    if downsample > 1:
        labels = labels[::downsample, ::downsample, ::downsample]

    spacing = h * downsample
    origin = np.array([0.0, 0.0, zmin * h[2]])
    return labels, spacing, origin


def optical_properties(labels_present, so2_by_label, wavelength=WAVELENGTH,
                       time=FRAME_TIME):
    """Piecewise-constant optical properties for every tissue label present.

    ``mu_a`` follows the same chromophore decomposition the pipeline uses
    (:meth:`mobyx.FEMPhantom.compute_mu_a`), evaluated with a single oxygen
    saturation per label so that MCX -- which can only carry one medium per
    label -- and the DA see identical media.

    ``mu_s`` is recovered from the reduced scattering coefficient and the
    anisotropy stored in the CSV: ``mu_s = mu_s' / (1 - g)``.  MCX needs the
    unreduced value; the DA only ever uses ``mu_s'``.

    Returns
    -------
    dict
        ``{label: {"tissue", "mua", "mus", "musp", "g", "n"}}``
    """
    import mobyx

    tc = mobyx.TissueComposition.create()
    chromo = mobyx.ChromophoreDecomposition.fromFile()
    chromo.setThBConcentration(tc.c_thb_b)

    pk_time = np.arange(-36.0, 684.01, 0.05)
    pk = mobyx.PKModel(mobyx.AIF(), pk_time, 0.3 / 60, 0.75 / 60)
    ca_aif, ca_tumor, ca_core, ca_liver = pk(time)

    chrom_list = [
        mobyx.Chromophore.HB,
        mobyx.Chromophore.HBO2,
        mobyx.Chromophore.WATER,
        mobyx.Chromophore.CA,
    ]
    pure = chromo.get_pure_mu_a(wavelength, chrom_list)
    label2tissue = {v: k for k, v in tc.tissue2label.items()}
    table = _tissue_table()

    out = {}
    for label in sorted(int(x) for x in labels_present):
        if label == 0:
            continue
        name = label2tissue[label]
        f_b = tc.getVolumeFraction(label, "blood")
        f_w = tc.getVolumeFraction(label, "water")
        f_ca = f_b * ca_aif
        if name == "tumor":
            f_ca += (1.0 - f_b) * ca_tumor
        if name == "tumor_core":
            f_ca += (1.0 - f_b) * ca_core
        if name == "liver":
            f_ca += (1.0 - f_b) * ca_liver

        s_coeff = (pure[mobyx.Chromophore.HBO2] - pure[mobyx.Chromophore.HB]) * f_b
        c_coeff = (
            pure[mobyx.Chromophore.HB] * f_b
            + pure[mobyx.Chromophore.WATER] * f_w
            + pure[mobyx.Chromophore.CA] * f_ca
        )
        mua = float(s_coeff * so2_by_label[label] + c_coeff)

        musp = float(tc.getReducedScattering(label, wavelength))
        g = table[label]["g"]
        mus = musp / (1.0 - g) if g < 1.0 else 0.0

        out[label] = dict(
            tissue=name, mua=mua, mus=float(mus), musp=musp, g=float(g),
            n=N_TISSUE,
        )
    return out


def dominant_medium(labels, media):
    """The tissue occupying the most voxels, as ``(label, properties)``.

    The diagnostics use it as the phantom's representative medium, so that
    their synthetic problems carry the phantom's coefficients rather than
    numbers typed in by hand.
    """
    present = [lbl for lbl in media if lbl > 0]
    counts = np.bincount(labels.ravel(), minlength=max(present) + 1)
    label = max(present, key=lambda lbl: counts[lbl])
    return label, media[label]


def water_properties(wavelength=WAVELENGTH):
    """Optical properties of the coupling medium."""
    import mobyx

    chromo = mobyx.ChromophoreDecomposition.fromFile()
    tc = mobyx.TissueComposition.create()
    chromo.setThBConcentration(tc.c_thb_b)
    mua = float(
        chromo.get_pure_mu_a(wavelength, [mobyx.Chromophore.WATER])[
            mobyx.Chromophore.WATER
        ]
    )
    return dict(tissue="water", mua=mua, mus=WATER_MUS, musp=WATER_MUS,
                g=WATER_G, n=N_WATER)


def source_geometry(labels, spacing, origin,
                    distance=SLIT_DISTANCE, height=SLIT_HEIGHT,
                    divergence=SLIT_DIVERGENCE):
    """Place the slit: parallel to z, facing +x, ``distance`` mm from the mouse.

    The slit is a line of length ``height`` centred on the body in y and z,
    sitting ``distance`` mm upstream of the body's centre along the beam axis.
    It launches collimated along +x apart from a Gaussian spread of the launch
    slope, standard deviation ``divergence``, *across* the slit only; there is
    no spread along the slit.

    Because the slit has no width, the illuminated spot is produced purely by
    that divergence: at a distance ``s`` the transverse profile is a Gaussian of
    standard deviation ``divergence * s``.

    "Centre of the mouse" is the mid-point of the body's extent along the beam
    axis, restricted to the z-slab the slit actually illuminates -- the same
    slab the front face is measured in, so the two are consistent.

    Returns a dict of plain floats/lists so it can be JSON-serialised and shared
    verbatim between the two runners.
    """
    body = labels > 0
    ii, jj, kk = np.where(body)

    # Centre the slit on the body's z and y extent
    z_c = origin[2] + (kk.min() + kk.max() + 1) * 0.5 * spacing[2]
    y_c = origin[1] + (jj.min() + jj.max() + 1) * 0.5 * spacing[1]

    # Body extent along the beam axis, restricted to the illuminated slab
    k_lo = int(np.floor((z_c - 0.5 * height - origin[2]) / spacing[2]))
    k_hi = int(np.ceil((z_c + 0.5 * height - origin[2]) / spacing[2]))
    k_lo, k_hi = max(k_lo, 0), min(k_hi, labels.shape[2])
    slab = body[:, :, k_lo:k_hi]
    occupied = np.where(slab.any(axis=(1, 2)))[0]
    x_front = origin[0] + occupied.min() * spacing[0]
    x_back = origin[0] + (occupied.max() + 1) * spacing[0]
    x_c = 0.5 * (x_front + x_back)

    x_s = x_c - distance
    return dict(
        model="divergent_slit",
        position=[float(x_s), float(y_c), float(z_c)],
        direction=[1.0, 0.0, 0.0],
        height=float(height),
        divergence=float(divergence),
        theta_1e2=float(SLIT_THETA_1E2),
        distance=float(distance),
        standoff=float(x_front - x_s),
        x_front=float(x_front),
        x_center=float(x_c),
        power=float(SOURCE_POWER),
    )


def beam_irradiance(source, water, x, y, z):
    """Fluence rate of the divergent slit in a clear medium, on a point cloud.

    The closed form the whole comparison is anchored on: ``run_mcx`` validates
    the Monte Carlo against it, ``test_source`` asserts that the magnitude of
    :class:`mobyx.SlitDivergentBeam` *is* it, and the internal-source model
    below uses it as the ballistic beam it converts.

    ``s`` is the distance downstream of the slit plane and ``t`` the offset
    across the slit; the ray through a point leaves the slit at the same ``z``,
    so the slit height enters only as a top-hat cutoff.  The ``sqrt(1+u^2)``
    that lengthens an off-axis ray's path cancels against the one that
    normalises its direction, which is why no such factor appears here.
    """
    pos = np.asarray(source["position"], dtype=np.float64)
    d = np.asarray(source["direction"], dtype=np.float64)
    if not np.allclose(d, [1.0, 0.0, 0.0]):
        raise NotImplementedError(
            f"beam_irradiance assumes the beam points along +x, got {d}"
        )
    sigma = float(source["divergence"])
    half = 0.5 * float(source["height"])

    s = x - pos[0]
    t = y - pos[1]
    s_safe = np.where(s > 0.0, s, np.inf)
    u = t / s_safe
    sec = np.sqrt(1.0 + u * u)
    g = np.exp(-0.5 * (u / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
    # sec is the path a ray of slope u covers per unit advance in s: this is the
    # fluence rate, not the axial flux component, because what scatters is the
    # fluence.  s * sec is just the straight-line distance from the slit.
    phi = (source["power"] / source["height"]) * g / s_safe * sec
    phi *= np.exp(-water["mua"] * np.sqrt(s * s + t * t))
    return np.where((s > 0.0) & (np.abs(z - pos[2]) <= half), phi, 0.0)


def ballistic_source(labels, spacing, origin, media, water, source,
                     step=0.25):
    r"""Volumetric source density for the "internal source" diffusion model.

    The boundary-influx model injects the beam as a *diffuse* flux at the
    surface, which is wrong by construction: the beam is collimated and only
    becomes diffuse after about one transport mean free path.  The standard
    alternative leaves the boundary source-free and puts an isotropic source
    inside the tissue, where the collimated beam actually scatters:

        q(r) = mu_s'(r) . phi_coll(r),
        phi_coll(r) = phi_beam(r) . exp(-int_entry^r mu_t' dl),
        mu_t' = mu_a + mu_s'.

    The *reduced* coefficients are what make this "a source one mean free path
    deep": the deposition profile along a ray is ``mu_s' exp(-mu_t' l)``, whose
    mean depth is ``1/mu_t' ~= 1/mu_s'``.  Attenuating with the unreduced
    ``mu_t`` instead would extinguish the beam within ~0.01 mm and put the
    source straight back on the surface, which is the thing this model exists to
    avoid.  The depth actually achieved is measured and returned rather than
    assumed.

    The rays are straight lines out of the slit.  The slit has no angular spread
    along its own axis, so the ray reaching a point at height ``z`` left the slit
    at that same ``z`` and the fan is two-dimensional in every z-plane.  That is
    what makes the line integral cheap: each slice is resampled onto a polar
    grid centred on the slit, the integral along a ray becomes a cumulative sum
    down the radius, and the result is mapped back to the voxels.  The cost is
    O(voxels), not O(voxels x steps).

    ``beam_irradiance`` already carries ``exp(-mu_a^water L)`` over the entire
    path from the slit, so the part of that path lying inside the body is
    divided back out before the tissue attenuation is applied.

    Returns ``(q, info)``: the source density in W/mm^3 on the voxel grid, and a
    dict of diagnostics -- the power converted to a diffuse source, the power
    absorbed ballistically before it ever scattered, and the mean and median
    depth at which the source was deposited.
    """
    from scipy.ndimage import map_coordinates

    labels = np.asarray(labels)
    spacing = np.asarray(spacing, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    body = labels > 0

    mut = np.zeros(labels.shape, dtype=np.float64)
    mus = np.zeros(labels.shape, dtype=np.float64)
    for label, m in media.items():
        sel = labels == label
        mus[sel] = m["musp"]
        mut[sel] = m["mua"] + m["musp"]

    pos = np.asarray(source["position"], dtype=np.float64)
    half = 0.5 * float(source["height"])
    nx, ny, nz = labels.shape
    xs = origin[0] + (np.arange(nx) + 0.5) * spacing[0]
    ys = origin[1] + (np.arange(ny) + 0.5) * spacing[1]
    zs = origin[2] + (np.arange(nz) + 0.5) * spacing[2]

    # Voxel centres, as a fan coordinate about the slit
    Xc, Yc = np.meshgrid(xs, ys, indexing="ij")
    rad_c = np.hypot(Xc - pos[0], Yc - pos[1])
    ang_c = np.arctan2(Yc - pos[1], Xc - pos[0])

    slab = np.flatnonzero(np.abs(zs - pos[2]) <= half)
    lit = body[:, :, slab].any(axis=2)
    if not lit.any():
        raise RuntimeError("the slit illuminates no body voxel")

    # Only the angular/radial window the body occupies has to be traced.
    dr = step * float(spacing.min())
    r_lo = max(rad_c[lit].min() - dr, 0.0)
    r_hi = rad_c[lit].max() + dr
    a_lo, a_hi = ang_c[lit].min(), ang_c[lit].max()
    n_rad = int(np.ceil((r_hi - r_lo) / dr)) + 1
    da = dr / max(r_hi, dr)
    n_ang = int(np.ceil((a_hi - a_lo) / da)) + 2
    a_lo -= 0.5 * da
    rad = r_lo + dr * np.arange(n_rad)
    ang = a_lo + da * np.arange(n_ang)

    Xp = pos[0] + rad[None, :] * np.cos(ang[:, None])
    Yp = pos[1] + rad[None, :] * np.sin(ang[:, None])
    coords = np.stack([(Xp - origin[0]) / spacing[0] - 0.5,
                       (Yp - origin[1]) / spacing[1] - 0.5])
    back = np.stack([(ang_c - a_lo) / da, (rad_c - r_lo) / dr])

    tau = np.zeros(labels.shape, dtype=np.float64)   # int mu_t' dl in tissue
    ell = np.zeros(labels.shape, dtype=np.float64)   # path length in tissue
    for k in slab:
        if not body[:, :, k].any():
            continue
        for src, dest in ((mut[:, :, k], tau), (body[:, :, k].astype(np.float64), ell)):
            # Nearest-neighbour, not linear: the medium is piecewise constant
            # over voxels, so a voxel occupies its whole cell.  Interpolating
            # linearly instead starts the attenuation at the first voxel
            # *centre*, which shortens every ray by half a voxel and inflates
            # the source by exp(mu_t' h / 2) -- 5% at 0.3 mm voxels.
            #
            # "grid-constant", not "constant": with plain "constant" scipy
            # treats everything outside [0, n-1] -- i.e. outside the voxel
            # *centres* -- as cval even at order 0, which puts the half-voxel
            # back.  "grid-constant" uses the cell extent [-0.5, n-0.5].
            pol = map_coordinates(src, coords, order=0, mode="grid-constant",
                                  cval=0.0)
            # Cumulative trapezoid up to each sample: this puts an entry face
            # midway between the samples that bracket it, which is the unbiased
            # estimate.  The residual error is O(dr), with no systematic sign.
            cum = (np.cumsum(pol, axis=1) - 0.5 * pol) * dr
            dest[:, :, k] = map_coordinates(cum, back, order=1, mode="nearest")

    Z = np.broadcast_to(zs, labels.shape)
    X = xs[:, None, None]
    Y = ys[None, :, None]
    phi = beam_irradiance(source, water, X, Y, Z)
    # beam_irradiance attenuated with water over the whole ray; undo that over
    # the stretch inside the body and attenuate with the tissue instead.
    coll = phi * np.exp(water["mua"] * ell - tau)
    q = np.where(body, mus * coll, 0.0)

    dV = float(np.prod(spacing))
    power = float(q.sum() * dV)
    # The part of the beam absorbed before it ever scatters.  The diffusion
    # field cannot carry it -- it is not diffuse light -- but MCX's voxel
    # fluence does, so the energy budgets only close once it is added back.
    mua = np.zeros(labels.shape, dtype=np.float64)
    for label, m in media.items():
        mua[labels == label] = m["mua"]
    ballistic = float(np.where(body, mua * coll, 0.0).sum() * dV)
    if power > 0:
        w = q[body] * dV
        depth = ell[body]
        order = np.argsort(depth)
        cw = np.cumsum(w[order])
        mean_depth = float((w * depth).sum() / power)
        median_depth = float(depth[order][np.searchsorted(cw, 0.5 * cw[-1])])
    else:
        mean_depth = median_depth = float("nan")
    musp_typ = float(np.median(mus[body]))
    info = dict(
        converted_power=power,
        ballistic_absorbed=ballistic,
        mean_depth=mean_depth,
        median_depth=median_depth,
        transport_mfp=1.0 / musp_typ if musp_typ > 0 else float("nan"),
        n_radial=int(n_rad), n_angular=int(n_ang), step_mm=float(dr),
    )
    return q, info


def build_mesh(labels, spacing, origin, comm, ghosted=False):
    """Tetrahedral mesh of the mouse body, with cells tagged by tissue label.

    Same construction as ``mobyx/pipeline2/generate_mesh_structured.py`` (one
    isotropic box cell per voxel, split into tetrahedra, then restricted to the
    body), but kept in memory rather than round-tripped through XDMF.

    ``ghosted=True`` keeps one layer of ghost cells across partition
    boundaries.  Continuous-Galerkin forms do not need it, but any interior-facet
    integral does -- an upwind DG flux, say -- and DOLFINx refuses to assemble
    one over an interprocess facet without the cell on the far side.  The box
    is created ghosted, but ``create_submesh`` only ghosts what it is handed, so
    the ghost cells have to be passed in explicitly.  The cells, vertices and
    ownership are the same either way: only the ghost layer differs.
    """
    import mobyx
    from dolfinx import mesh as dmesh

    nx, ny, nz = labels.shape
    lower = np.asarray(origin, dtype=np.float64)
    upper = lower + np.asarray(spacing) * np.array([nx, ny, nz])

    outer = dmesh.create_box(
        comm, [lower, upper], [nx, ny, nz], cell_type=dmesh.CellType.tetrahedron
    )

    tdim = outer.topology.dim
    imap = outer.topology.index_map(tdim)
    n_cells = imap.size_local + (imap.num_ghosts if ghosted else 0)
    cells = np.arange(n_cells, dtype=np.int32)
    mids = dmesh.compute_midpoints(outer, tdim, cells)

    idx = np.floor((mids[:, :3] - lower) / spacing).astype(np.int64)
    for d in range(3):
        np.clip(idx[:, d], 0, labels.shape[d] - 1, out=idx[:, d])
    inside = labels[idx[:, 0], idx[:, 1], idx[:, 2]] > 0

    msh = dmesh.create_submesh(outer, tdim, cells[inside])[0]
    tags = mobyx.numpy2MeshTags(msh, spacing, labels, offset=lower, name="c_labels")
    return msh, tags


def save_setup(path, labels, spacing, origin, media, water, source, meta=None):
    """Persist the shared problem definition."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(
        path + ".npz", labels=labels, spacing=spacing, origin=origin
    )
    with open(path + ".json", "w") as fid:
        json.dump(
            dict(
                media={str(k): v for k, v in media.items()},
                water=water,
                source=source,
                spacing=spacing.tolist(),
                origin=origin.tolist(),
                shape=list(labels.shape),
                wavelength=WAVELENGTH,
                frame_time=FRAME_TIME,
                meta=meta or {},
            ),
            fid,
            indent=2,
        )


def load_setup(path):
    """Read back what :func:`save_setup` wrote."""
    with np.load(path + ".npz") as d:
        labels = d["labels"]
        spacing = d["spacing"]
        origin = d["origin"]
    with open(path + ".json") as fid:
        cfg = json.load(fid)
    cfg["media"] = {int(k): v for k, v in cfg["media"].items()}
    return labels, spacing, origin, cfg
