"""Build the shared problem definition for the MCX / DA comparison.

Loads the mouse phantom, works out one oxygen saturation per tissue label, and
from that one set of optical properties per label.  Both runners then consume
exactly these numbers, so the two codes are guaranteed to be solving the same
problem rather than two slightly different ones.

Why a single saturation per label: the pipeline's ``sO2`` is a *field*, obtained
by lightly diffusing the prescribed per-tissue values
(:meth:`mobyx.FEMPhantom.compute_oxygen_saturation`), so ``mu_a`` varies within
a label.  MCX carries one medium per label and cannot represent that.  Rather
than invent a value, the field is computed exactly as the pipeline does and then
averaged over each label, ``<sO2>_label = ∫_label sO2 / |label|``.

Usage
-----
    python prepare.py [--downsample 2] [--out out/setup]
"""

import argparse
import os
import sys

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

# the repo's mobyx package lives one directory up, next to this one
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mobyx  # noqa: E402

import common  # noqa: E402


def main(args):
    comm = MPI.COMM_WORLD
    rank0 = comm.rank == 0

    labels, spacing, origin = common.load_phantom(
        args.phantom, args.zmin, args.zmax, args.downsample
    )
    if rank0:
        print(f"phantom      : {args.phantom}")
        print(f"crop z       : voxels {args.zmin}..{args.zmax}")
        print(f"downsample   : {args.downsample}x  -> spacing {spacing} mm")
        print(f"grid         : {labels.shape}  ({labels.size/1e6:.1f} M voxels)")
        print(f"body fraction: {100 * (labels > 0).mean():.1f}%")

    msh, tags = common.build_mesh(labels, spacing, origin, comm)
    tdim = msh.topology.dim
    n_cells = comm.allreduce(msh.topology.index_map(tdim).size_local, op=MPI.SUM)
    if rank0:
        print(f"DA mesh      : {n_cells/1e6:.2f} M tetrahedra")

    Vh_m = fem.functionspace(msh, ("DG", 0))
    Vh_phi = fem.functionspace(msh, ("Lagrange", 1))

    tc = mobyx.TissueComposition.create()
    chromo = mobyx.ChromophoreDecomposition.fromFile()
    chromo.setThBConcentration(tc.c_thb_b)
    pk_time = np.arange(-36.0, 684.01, 0.05)
    pk = mobyx.PKModel(mobyx.AIF(), pk_time, 0.3 / 60, 0.75 / 60)

    phantom = mobyx.FEMPhantom(Vh_m, Vh_phi, tags, tc, chromo, pk)
    so2 = phantom.compute_oxygen_saturation(common.SAT_MAP)

    # <sO2> per label, over the labels that actually carry volume
    dx = ufl.Measure("dx", domain=msh, subdomain_data=tags)
    so2_by_label = {}
    present = []
    for name, label in tc.tissue2label.items():
        vol = phantom.vols[list(tc.tissue2label.keys()).index(name)]
        if vol <= 0:
            continue
        integral = comm.allreduce(
            fem.assemble_scalar(fem.form(so2 * dx(label))), op=MPI.SUM
        )
        so2_by_label[label] = integral / vol
        present.append(label)

    media = common.optical_properties(present, so2_by_label)
    water = common.water_properties()
    source = common.source_geometry(labels, spacing, origin)

    if rank0:
        print(f"\nwater        : mua={water['mua']:.5f} mus={water['mus']:.3f} "
              f"n={water['n']}")
        print(f"slit         : pos={np.round(source['position'], 2).tolist()} mm, "
              f"dir={source['direction']}, H={source['height']} mm")
        print(f"               divergence sigma={source['divergence']:.6f} "
              f"(slope), 1/e^2 half-angle "
              f"{np.degrees(source['theta_1e2']):.2f} deg")
        print(f"               body centre x={source['x_center']:.2f} mm, "
              f"front face x={source['x_front']:.2f} mm; "
              f"distance to centre {source['distance']:.1f} mm, "
              f"standoff {source['standoff']:.2f} mm")
        print(f"               spot sigma at the front face "
              f"{source['divergence'] * source['standoff']:.2f} mm")
        print(f"\n{'label':>6} {'tissue':<14} {'<sO2>':>7} {'mua':>9} {'musp':>8} "
              f"{'mus':>9} {'g':>5}")
        for label in sorted(media)[:60]:
            m = media[label]
            print(f"{label:6d} {m['tissue']:<14} {so2_by_label[label]:7.3f} "
                  f"{m['mua']:9.5f} {m['musp']:8.4f} {m['mus']:9.4f} {m['g']:5.2f}")
        print(f"({len(media)} labels present)")

        common.save_setup(
            args.out, labels, spacing, origin, media, water, source,
            meta=dict(
                downsample=args.downsample, zmin=args.zmin, zmax=args.zmax,
                n_tet=int(n_cells), phantom=args.phantom,
                so2_by_label={str(k): v for k, v in so2_by_label.items()},
            ),
        )
        print(f"\nwrote {args.out}.npz and {args.out}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phantom", default=common.PHANTOM)
    ap.add_argument("--zmin", type=int, default=common.ZMIN)
    ap.add_argument("--zmax", type=int, default=common.ZMAX)
    ap.add_argument("--downsample", type=int, default=2)
    ap.add_argument("--out", default="out/setup")
    main(ap.parse_args())
