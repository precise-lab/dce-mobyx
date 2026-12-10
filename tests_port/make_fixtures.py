"""Generate small synthetic inputs shared by the mobyx tests.

Runs in either conda environment -- it only needs numpy and h5py.  The phantom
is a coarse mouse-like volume carrying the tissue labels the pipeline actually
touches, and the motion file mimics the structure of ``motion_vectors.h5``.
"""

import argparse
import os

import h5py
import numpy as np

# Labels used by the pipeline (see mobyx/tissue_composition.csv)
BACKGROUND, BODY, SKIN = 0, 1, 2
LUNG, LIVER, SPINE, FEMUR, RIB = 22, 29, 94, 88, 82
VEIN, ARTERY, TUMOR, TUMOR_CORE = 95, 96, 97, 98

SPACING = np.array([0.6, 0.6, 0.6])  # mm, coarse stand-in for the real 0.15
SHAPE = (32, 32, 40)
NFRAMES = 4
DT = 0.05


def make_phantom():
    nx, ny, nz = SHAPE
    data = np.full(SHAPE, BACKGROUND, dtype=np.int32)

    ii, jj, kk = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
    )
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0

    # Body: an elliptical cylinder down the z axis
    body = ((ii - cx) / (0.38 * nx)) ** 2 + ((jj - cy) / (0.30 * ny)) ** 2 <= 1.0
    body &= (kk > 2) & (kk < nz - 3)
    data[body] = BODY

    def ball(ci, cj, ck, r):
        return (ii - ci) ** 2 + (jj - cj) ** 2 + (kk - ck) ** 2 <= r * r

    data[body & ball(cx - 5, cy, 0.30 * nz, 4)] = LUNG
    data[body & ball(cx + 5, cy, 0.45 * nz, 5)] = LIVER
    data[body & ball(cx, cy + 6, 0.60 * nz, 3)] = TUMOR
    data[body & ball(cx, cy + 6, 0.60 * nz, 1)] = TUMOR_CORE
    data[body & ball(cx, cy - 7, 0.55 * nz, 2)] = ARTERY
    data[body & ball(cx - 7, cy - 4, 0.50 * nz, 2)] = VEIN
    data[body & ball(cx + 2, cy - 2, 0.70 * nz, 2)] = RIB

    # Spine: a bar along z, and a femur stub
    spine = body & (np.abs(ii - cx) < 2) & (np.abs(jj - (cy + 9)) < 2)
    data[spine] = SPINE
    femur = body & (np.abs(ii - (cx + 8)) < 2) & (np.abs(jj - cy) < 2) & (kk > 0.8 * nz)
    data[femur] = FEMUR

    return data


def make_motion():
    """A smooth, periodic 'breathing' field plus its 'imposed' mask."""
    nx, ny, nz = SHAPE
    motion = np.zeros(SHAPE + (3, NFRAMES), dtype=np.float64)
    interpolated = np.ones(SHAPE + (NFRAMES,), dtype=np.int32)

    ii, jj, kk = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
    )
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    r2 = ((ii - cx) / nx) ** 2 + ((jj - cy) / ny) ** 2

    for f in range(NFRAMES):
        amp = 0.35 * np.sin(2.0 * np.pi * f / NFRAMES)  # mm
        envelope = np.exp(-6.0 * r2) * np.sin(np.pi * kk / nz)
        motion[..., 0, f] = amp * envelope * (ii - cx) / nx
        motion[..., 1, f] = amp * envelope * (jj - cy) / ny
        motion[..., 2, f] = 0.5 * amp * envelope
        # "imposed" (==0) in the interior region where motion is prescribed
        interpolated[..., f] = np.where(r2 < 0.05, 0, 1)

    return motion, interpolated


def main(outdir):
    os.makedirs(outdir, exist_ok=True)

    phantom_path = os.path.join(outdir, "phantom_anatomy_0.h5")
    with h5py.File(phantom_path, "w") as fid:
        dset = fid.create_dataset("/phantom", data=make_phantom())
        dset.attrs["spacing"] = SPACING

    motion, interpolated = make_motion()
    motion_path = os.path.join(outdir, "motion_vectors.h5")
    with h5py.File(motion_path, "w") as fid:
        mset = fid.create_dataset("motion", data=motion)
        mset.attrs["dt"] = DT
        mset.attrs["spacing"] = SPACING
        fid.create_dataset("interpolated", data=interpolated)

    print(f"wrote {phantom_path}  shape={SHAPE} spacing={SPACING}")
    print(f"wrote {motion_path}   nframes={NFRAMES} dt={DT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="fixtures")
    main(ap.parse_args().outdir)
