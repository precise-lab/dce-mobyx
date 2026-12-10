# mobyx

`mobyx` simulates dynamic contrast-enhanced (DCE) multispectral photoacoustic
computed tomography (PACT) data from a 4D digital mouse. The anatomy and
respiratory motion come from the MOBY phantom, with a spiculated tumour (and a
necrotic core) added. Light transport is modelled with the diffusion
approximation and solved by the finite element method in
[DOLFINx](https://github.com/FEniCS/dolfinx).

It extends an earlier version, [**dce-moby4d**](https://github.com/precise-lab/dce-moby4d),
which built the same pipeline on FEniCS 2019.1 and hIPPYlib:

* dce-moby4d's `moby` package and `pipeline2` scripts are ported here to
  DOLFINx 0.10. There is no dependency on FEniCS 2019.1, hIPPYlib or hIPPYlibX.
* New in mobyx: corrected beam and boundary models for the optical forward
  model, validated against Monte Carlo; an unstructured mesh generator; and
  acoustic forward modelling and reconstruction.

[PORT_NOTES.md](PORT_NOTES.md) explains how the port was done. It also lists
every change that makes results differ from dce-moby4d's. Read it before
comparing output from the two.

The phantom inputs are still produced with dce-moby4d's scripts (see
[Inputs](#inputs)).

## What it does

For each respiratory phase, the pipeline does the following:

1. **Meshes the phantom.** The input is a labelled voxel volume. There are two
   mesh generators:
   * *structured*: six tetrahedra, or one hexahedron, per voxel;
   * *unstructured* (gmsh): the mesh conforms to the body, tumour and core
     surfaces and is refined towards the vasculature.
2. **Assigns tissue properties to the mesh.**
   * Each label has a tissue composition (blood and water fractions,
     scattering parameters), set in `tissue_composition.csv`.
   * Absorption is computed from chromophore spectra: deoxy- and
     oxyhaemoglobin, water, lipid, melanin and the contrast agent (ICG).
   * A pharmacokinetic model gives the contrast-agent concentration over time:
     an arterial input function, plus a Ktrans/kep model for the tumour, the
     tumour core and the liver.
3. **Moves the mesh** with the MOBY displacement field for that phase.
4. **Solves the diffusion approximation** for the fluence φ at every imaging
   time.
   * The mouse is lit by 20 slit sources on a circle of radius 40 mm.
   * The Robin boundary condition is corrected for the refractive-index step
     between tissue and water.
   * The initial pressure is p0 = μa φ.
5. **Resamples onto a Cartesian voxel grid** and writes HDF5:
   * p0;
   * the tissue indicators (artery, tumour, tumour core, liver);
   * the displacement.

   It writes each of these twice: once on the moving mesh, and once mapped
   back to the undeformed configuration (`*_ref` files).

Two further steps sit outside the per-phase loop:

* `acoustic-inversion.py` simulates the PACT measurement for one time frame
  and reconstructs p0. The detection geometry is a cylindrical aperture; the
  data are simulated with the spherical Radon transform, Gaussian noise is
  added, and the reconstruction uses Tikhonov-damped LSQR on the GPU.
* `mcx_validation/` checks the optical model against an MCX Monte Carlo
  reference on the same phantom.

Lengths are in millimetres and times in seconds.

## Repository layout

```
mobyx/                           the Python package (import mobyx)
├── femPhantom.py                optical and functional property maps on the mesh
├── tissue_composition.py        per-label tissue composition (tissue_composition.csv)
├── chromophore_decomposition.py absorption spectra (spectra.h5)
├── pkModel.py                   arterial input function and pharmacokinetic model
├── source.py                    illumination models, written in UFL
├── boundary.py                  Robin coefficient for a refractive-index step
├── meshMover.py                 respiratory deformation of the mesh
├── numpy2fem.py                 voxel grid → mesh (trilinear sampler, mesh tags)
├── cartesianGridResampler.py    mesh → voxel grid
└── petsc_utils.py               KrylovSolver, a thin petsc4py wrapper

pipeline2/                       the scripts
├── generate_mesh_structured.py    voxel-based mesh (tetrahedra or hexahedra)
├── generate_mesh_unstructured.py  gmsh mesh fitted to the tissue labels
├── run_optical_model.py           one respiratory phase, all imaging times
├── run_all.sh                     all 200 phases, one after another
├── job.slurm, submit_all.sh       the same on TACC, 10 phases per job
├── plot_TAC.py                    time-activity curves: artery, tumour, tumour core
├── eigendecom.py                  SVD of the p0 time series (GPU)
└── acoustic-inversion.py          PACT data and reconstruction for one frame (GPU)

mcx_validation/                  diffusion approximation vs. Monte Carlo (see its README)
unit_test/                       MPI unit tests
```

## Inputs

The pipeline reads two files, both written by scripts in dce-moby4d:

| file | written by (in dce-moby4d) | contents |
| --- | --- | --- |
| `phantom_anatomy_0.h5` | `scripts/combine_phantom_elements.py` | labelled volume: MOBY anatomy, vessels, tumour |
| `motion_vectors.h5` | `scripts/save_motion_vectors_from_moby_output.py` | MOBY respiratory displacement for each phase |

Put both in `pipeline2/`. Running from there, the scripts find them under
their default names.

## Running

All commands run from `pipeline2/` in the `dolfinx` conda environment. The
scripts locate the package relative to their own path, so they also work from
any other directory. To use a different copy of the package, set
`MOBYX_BASE_DIR`.

**Mesh**

```bash
conda activate dolfinx
cd pipeline2
python generate_mesh_structured.py -f phantom_anatomy_0.h5 -o moby_mesh.xdmf
# or: python generate_mesh_unstructured.py --help
```

**Optical model**

```bash
mpirun -n 32 python -u run_optical_model.py -p 0 -w 800   # phase 0 at 800 nm
./run_all.sh                                             # phases 0-199
```

Each phase writes these files:

| output | contents |
| --- | --- |
| `p0/p0_<phase>.h5` | p0 on the voxel grid, one volume per imaging time |
| `p0_ref/p0_<phase>_ref.h5` | the same, in the undeformed configuration |
| `indicator/indicator_<phase>.h5`, `indicator_<phase>_ref.h5` | tissue indicators |
| `disp/disp_<phase>.h5` | displacement field |

Then `python plot_TAC.py` plots time-activity curves from them.

**Acoustic inversion**

This needs a CUDA GPU, CuPy, PyLops and
[caSRT](https://github.com/precise-lab/SRT_cylindrical_aperture). See
[Dependencies](#dependencies) for how to install caSRT.

```bash
module load cuda/13.4
mpirun -n 32 python -u acoustic-inversion.py --time-frame 0
```

The optical model runs on all ranks; the acoustic part runs on rank 0's GPU.
The script writes two outputs:

* `pact/p0_recon_<frame>.xdmf`: the true and reconstructed p0 on the mesh, for
  ParaView;
* a PNG of maximum intensity projections.

Run `--help` to see the aperture, noise and regularisation options.

**Tests**

```bash
./unit_test/run_tests.sh [max_ranks]   # default: 1 to 4 MPI ranks
```

## Dependencies

The code was tested with the `dolfinx` conda environment (Python 3.12).

| package | tested version | used by |
| --- | --- | --- |
| dolfinx, basix, ufl, ffcx | 0.10.0, 0.10.0, 2025.2.1, 0.10.0 | package, all pipeline scripts |
| petsc4py | 3.25.6 | package, optical model, MCX validation |
| mpi4py | 4.1.2 (MPICH) | package, pipeline scripts |
| numpy | 2.5.5 | everything |
| scipy | 1.18.1 | `meshMover`, mesh generators, `plot_TAC`, MCX validation |
| h5py (MPI build) | 3.16.0 | package, pipeline scripts, MCX validation |
| matplotlib | 3.11.2 | `plot_TAC`, `eigendecom`, `acoustic-inversion`, MCX validation |
| gmsh | 4.15.2 | `generate_mesh_unstructured` |
| scikit-image | 0.26.0 | `generate_mesh_unstructured` |
| cupy (`cupy-cuda13x`) | 14.2.0 | `acoustic-inversion`, `eigendecom` |
| pylops | 2.9.0 | `acoustic-inversion` |
| caSRT | 0.2.0 (git tag, commit [`8ddacb9`](https://github.com/precise-lab/SRT_cylindrical_aperture/commit/8ddacb974ed768f4ce307b69ec57de249f69a436)) | `acoustic-inversion` |
| pmcx | 0.8.1 | `mcx_validation/run_mcx.py`, `test_source.py` |

The package itself needs only the packages in the first six rows. CuPy needs
the CUDA libraries at run time, which is why `module load cuda/13.4` comes
first.

caSRT is installed from GitHub, at the tested release:

```bash
pip install "caSRT[cuda13] @ git+https://github.com/precise-lab/SRT_cylindrical_aperture.git@0.2.0"
```

The `cuda13` extra also installs `cupy-cuda13x` and `pylops`. Releases before
0.2.0 do not have `PACTOperator`.

## References

## References

If you use this software please cite

1. Cam, R.M., Huang, H.K., Lozenski, L., Park, S., Segars, W.P., Anastasio, M.A. and Villa, U., 2026. Toward Realistic Numerical Mouse Phantoms to Enable Virtual Imaging-based Assessment of Preclinical Multispectral Dynamic Contrast-Enhanced Photoacoustic Computed Tomography. arXiv preprint [arXiv:2611.35234](https://arxiv.org/abs/2611.35234v1).

2. Lozenski, L., Cam, R. M., Pagel, M. D., Anastasio, M. A., Villa, U., “ProxNF: Neural Field Proximal Training for High-Resolution 4D Dynamic Image Reconstruction”. In: Transactions on Computational Imaging 10 (2024), pp. 1368–1383. doi: [10.1109/TCI.2024.3458397](https://doi.org/10.1109/TCI.2024.3458397)

3. Shah, J., Lozenski, L., Anastasio, M., Pagel, M., Villa, U., “A low-rank-based image reconstruction method for dynamic contrast-enhanced multispectral optoacoustic tomography (DCE-MSOT)”. In: Medical Imaging 2025: Ultrasonic Imaging and Tomography. Ed. by Christian Boehm and Mohammad Mehrmohammadi. Vol. 13412. International Society for Optics and Photonics. SPIE, 2025, p. 134120I. doi: [10.1117/12.3047128](https://doi.org/10.1117/12.3047128)





## Acknowledgement
This work is funded in part by the US National Institutes of Health (NIH) under award R01EB034261. 
