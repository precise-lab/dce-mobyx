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
    fname = os.path.join(here, "..", "mobyx", "mobyx", "tissue_composition.csv")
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


def build_mesh(labels, spacing, origin, comm):
    """Tetrahedral mesh of the mouse body, with cells tagged by tissue label.

    Same construction as ``mobyx/pipeline2/generate_mesh_structured.py`` (one
    isotropic box cell per voxel, split into tetrahedra, then restricted to the
    body), but kept in memory rather than round-tripped through XDMF.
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
    cells = np.arange(outer.topology.index_map(tdim).size_local, dtype=np.int32)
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
