# mobyx — FEniCSx port of `moby` and `pipeline2`

`mobyx` is a port of the [`moby`](../moby) package and the [`pipeline2`](../pipeline2)
scripts from **FEniCS 2019.1 + hIPPYlib** to **FEniCSx (DOLFINx) 0.10**. It does not depend on hIPPYlib or hIPPYlibX.

```
mobyx/
├── mobyx/          the ported package   (import mobyx)
├── pipeline2/      the ported scripts
├── tests/          verification against the legacy stack
└── unit_test/      MPI unit tests (./unit_test/run_tests.sh [max_ranks])
```

## Running it

```bash
conda activate dolfinx

cd mobyx/pipeline2
python generate_mesh_structured.py -f phantom_anatomy_0.h5 -o moby_mesh.xdmf
mpirun -n 32 python -u run_optical_model.py -p 0
```

The scripts find the package relative to their own location, so they work from
any working directory; set `MOBYX_BASE_DIR` to override.

## What changed, and why

### Files that did not need porting

`tissue_composition.py`, `pkModel.py`, `chromophore_decomposition.py`,
`labels.py`, `eigendecom.py`, `plot_TAC.py` (formerly `plot_TAC2.py`) are pure
NumPy/h5py and were copied verbatim, along with `spectra.h5` and
`tissue_composition.csv`. They are duplicated rather than imported from `moby`
because `moby/__init__.py` imports `dolfin`, so the legacy package cannot even
be imported in a FEniCSx environment.

### `source.cpp` → UFL

The legacy package JIT-compiled a pybind11 module (`dolfin.compile_cpp_code`)
exposing `dolfin::Expression` subclasses. DOLFINx has no `Expression` class to
subclass. Since the beams are analytic functions of position, they are now
written symbolically in terms of `ufl.SpatialCoordinate`, and FFCx folds them
into the generated kernels. **Nothing is compiled by `mobyx.source`** — the C++
file and its build step are gone.

`BoundaryQ0Source` needs the outward normal. The legacy `BoundaryNormal`
computed it by iterating over the facets of the current cell and keeping
whichever exterior facet came last, which is ambiguous for a cell with more
than one exterior facet and undefined for a cell with none. The port uses
`ufl.FacetNormal`, which inside an exterior-facet integral is exactly the
normal of the facet being integrated.

### hIPPYlib helpers with no hIPPYlibX counterpart

| legacy | `mobyx` |
| --- | --- |
| `hp.NumpyScalarExpression3D`, `hp.NumpyVectorExpression3D` | `mobyx.trilinear_sampler` |
| `hp.numpy2MeshFunction` | `mobyx.numpy2MeshTags` |
| `hp.assemblePointwiseObservation` | DOLFINx bounding-box tree + `Function.eval` inside `CartesianGridResampler` |
| `hp.PETScKrylovSolver` | `mobyx.KrylovSolver` (thin `petsc4py` wrapper) |

`hippylibX.pointwiseInterpolationMatrix` exists and is the nearest equivalent
of `assemblePointwiseObservation`, but the resampler does not use it: building
an interpolation matrix for 12.3 M grid points × 8 offsets is far more memory
than caching the point-to-cell map and calling `Function.eval`.

The trilinear sampler reproduces `hippylib`'s `numpy2Expression.cpp`
arithmetic exactly, including its asymmetric out-of-bounds test (the z axis is
treated more strictly than x and y — an apparent upstream oversight, preserved
so the port does not silently change values at the grid boundary).

### Mass lumping

The legacy forms lumped the absorption and Robin terms with
`metadata={"representation": "quadrature"}, scheme="vertex"`. FFCx implements
the same vertex rule, so these terms translate directly — only the spelling
changes:

```python
# FEniCS 2019
dx_lumped = ufl.dx(metadata={"quadrature_degree": 1,
                             "representation": "quadrature"}, scheme="vertex")
# DOLFINx
dx_lump = ufl.Measure("dx", domain=mesh,
                      metadata={"quadrature_rule": "vertex",
                                "quadrature_degree": 1})
```

FFCx ignores the obsolete `representation` key, and UFL still maps the
`scheme=` keyword onto `quadrature_rule`, so the legacy spelling works too.
The rule is a deliberate FFCx feature — [`ffcx/ir/representation.py`](https://github.com/FEniCS/ffcx)
notes it exists precisely because "the mass matrix is a simple diagonal
matrix" — and it supports cell, facet and ridge integrals.

The test suite asserts the assembled matrices are exactly diagonal (off-diagonal
mass `0.000e+00`) and that their diagonals match the legacy vertex-scheme
assembly to 4e-16.

### Mesh motion

`dolfin.ALE.move` has no DOLFINx counterpart. DOLFINx exposes mesh node
coordinates as the writable array `mesh.geometry.x`, and for the affine P1
meshes used here the dofs of a `("Lagrange", 1, (gdim,))` space are laid out in
exactly that order, so moving the mesh is a direct array update. `MeshMover`
asserts that layout at construction rather than assuming it.

### Solver tolerance

`hippylib.PETScKrylovSolver` left the KSP at PETSc's default **`rtol = 1e-5`**.
`mobyx.KrylovSolver` defaults to `1e-9`. The tighter default costs a few
iterations on these small symmetric systems and is well below the float32
precision at which `p0` is stored; pass `rtol=` or `solver_rtol=` to change it.

## Additions beyond the port

These have no `moby` counterpart; they were added for the MCX validation in
[`../mcx_validation/`](../mcx_validation/).

### `SlitGaussianBeam`

A **collimated** slit beam with a Gaussian transverse profile:

```
S(x) = I0 · exp(-t²/2σ²) · exp(-μa·s) · d̂,    |z - z_s| ≤ H/2,  s > 0
```

with `s` the distance travelled from the source plane and `t` the in-plane
offset from the slit axis. It is the exact analytic counterpart of an MCX
`srctype="pattern"` launch over a rectangle that is Gaussian across the slit
and uniform along it, and `mcx_validation/test_source.py` checks both against
that closed form (UFL to 6e-16, MCX to 0.6%).

Prefer it to `SlitBeam` when the source is a real slit. `SlitBeam` models a
*diverging* line source with a `1/(2π s²)` falloff and a hard angular cutoff.
That corresponds to no MCX source type, and the falloff is dimensionally wrong
for a line source regardless — a line radiating into 3D falls off as `1/s`, not
`1/s²`. `SlitBeam` is kept only because the legacy pipeline uses it.

### `boundary.py` — Robin BC with a refractive-index step

`moby` assumes the medium outside the tissue is index-matched, giving
`D ∂φ/∂ν + φ/2 = ...`. With a mismatch (mouse against water, say) part of the
diffuse flux reaching the surface is reflected back in:

```
D ∂φ/∂ν + φ/(2A) = 2S/(1 + R_eff),     A = (1 + R_eff)/(1 - R_eff)
```

`robin_coefficient(n_in, n_out)` returns `(A, R_eff)`, computing `R_eff` by
direct quadrature of the Fresnel coefficients rather than the usual polynomial
fit (`effective_reflection(..., polynomial=True)` gives the fit for comparison;
the two differ by ~7% at `n = 1.4` against air). Tissue against water gives
`A = 1.089`, so the surface term changes by 8%; tissue against air gives
`A = 2.95`, matching the literature.

Note the source convention: `S` here is the physical incident irradiance normal
to the surface. The legacy pipeline's `Q0` sits in a convention where the same
boundary condition reads `D ∂φ/∂ν + φ/2 = Q0/2`, i.e. `Q0 = 4S`.

## Differences you should know about before comparing results

### 1. The boundary source is integrated differently *(affects results)*

The legacy right-hand side `inner(0.5*illumination, v)*ds_lumped` was
vertex-lumped, which requires evaluating `Q0` **at a vertex** — where the
outward normal, and hence `Q0`, is not single-valued. The legacy answer
depended on which exterior facet `BoundaryNormal` happened to visit last.

The port integrates the right-hand side over facets with ordinary quadrature,
where the normal is unambiguous. This is the one place where the port is
deliberately *more accurate* rather than equivalent — it is a choice, not a
limitation: the vertex rule is available here too (it is used for the
left-hand side), and switching the RHS to `ds_lump` is a one-line change.
Note that even then the port would not reproduce `moby` exactly, because
`ufl.FacetNormal` is the facet's own normal while the legacy `BoundaryNormal`
used a cell-based one. Measured on the test phantom:

| quantity | relative difference vs legacy |
| --- | --- |
| `Q0` boundary integrals | 1.5 % |
| fluence | 0.40 % |
| `p0` | 0.52 % |

Everything upstream of the boundary source — `so2`, `mu_a`, `mu_sp`, tissue
volumes, the lumped operators, the `SlitBeam` field itself — agrees to machine
precision (≤ 3e-13).

### 2. Two resampler bugs, now fixed in *both* packages *(affects results)*

`moby.CartesianGridResampler` had two unintended behaviours. **Both have been
fixed in `moby` itself**, and `mobyx` does the correct thing unconditionally —
there is no compatibility flag in either package.

**(a) x and y were transposed.** The original called `np.meshgrid(x, y, z)`
without `indexing="ij"`, so the point list was ordered `(ny, nx, nz)` while the
result was reshaped to `(nx, ny, nz)`. With the production grid
`N = [248, 248, 200]` this did not raise — it silently transposed the x and y
axes of **every output volume**.

**(b) One of eight subsampling offsets was dropped.** With `subsampling=1` the
original built the 8 corner offsets of a 2-point Gauss rule, then iterated
`range(1, 8)` — averaging only 7 of them and rescaling by 1/7. On the test
phantom the 7-corner and 8-corner averages differ by ~10 %.

> **Existing data is affected.** Any volume produced before these fixes — the
> 200 phases in `pipeline2/p0/`, `pipeline2/200_phases/`, and anything derived
> from them — has x and y transposed and was averaged over 7 corners. It is
> *not* comparable with new output and should be regenerated.

The two packages now agree on resampled grids **bit for bit** (relative
difference 0.0), and the orientation is pinned independently on each side
against an analytic `f(x,y,z) = x` — a mutual comparison alone could not catch
an axis swap that both shared.

### 3. Mesh z-resolution, now fixed in *both* packages *(affects results)*

The original script cropped the mesh to the slab `[zmin*hz, zmax*hz]` but still
divided it into `data.shape[2]` cells, squeezing the full-volume cell count
into the slab and making cells finer in z by a factor `nz / (zmax - zmin)`.
(The earlier `pipeline/` version meshed the *full* z extent, where `data.shape`
was the consistent choice — the mismatch arrived with the cropping.)

Both versions now divide z into `zmax - zmin` cells, so cells are isotropic:

* [`pipeline2/generate_mesh_structured.py`](../pipeline2/generate_mesh_structured.py) (dolfin)
* [`tests/generate_mesh_structured.py`](../tests/generate_mesh_structured.py) (dolfin, same script with different defaults)
* [`mobyx/pipeline2/generate_mesh_structured.py`](pipeline2/generate_mesh_structured.py) (DOLFINx)

With the production settings (`zmin=140`, `zmax=410`) this **reduces the cell
count** by `nz / 270`, so meshes are coarser in z — and cheaper — than before.
Any mesh generated with the old script, and everything computed on it, should
be regenerated.

### 4. Minor

* `MeshMover.compute_displacement2`: the legacy comment listed ten tissue names
  for nine ids and put `spine` in the moving list, though id 94 (spine) is in
  `ids_still`. The ids are unchanged; only the comment is corrected.
* The pipeline scripts gained `--fov`, `-N`, `--start-time` and `--end-time`,
  all defaulting to the hard-coded legacy values, so the pipeline can be run on
  a small test phantom. Default behaviour is unchanged.
* `MeshMover.reset()` is new (restores the undeformed configuration).

## Verification

```bash
cd mobyx/tests
./run_tests.sh
```

This builds a synthetic phantom, computes reference quantities with the legacy
stack in the `dolfin` environment, reproduces them with `mobyx` in the
`dolfinx` environment, and runs the pipeline scripts end to end. Both stacks
use the *same* mesh (`make_mesh.py` writes plain points/cells arrays) so the
comparison cannot be confounded by different tetrahedralisations, and
quantities are compared in ordering-independent form (integrals, dof-vector
extrema and norms, and fields resampled onto a fixed Cartesian grid).

Current status — **18/18 checks pass at 1, 2, 3 and 4 MPI ranks**:

```
PASS  mesh cell count                    relerr=0.000e+00
PASS  tissue volumes                     relerr=1.177e-17
PASS  so2 (int, min, max, norm)          relerr=1.597e-14
PASS  mu_sp (int, min, max, norm)        relerr=1.098e-13
PASS  mu_a (int, min, max, norm)         relerr=2.008e-14
PASS  SlitBeam S0 integrals              relerr=1.901e-14
PASS  legacy lumping identity            relerr=5.383e-16
PASS  lumped absorption is diagonal      0.000e+00  (vertex rule)
PASS  lumped Robin is diagonal           0.000e+00  (vertex rule)
PASS  lumped absorption diagonal         relerr=4.307e-16
PASS  lumped Robin diagonal              relerr=2.313e-16
PASS  resampler averages 8 offsets       (both packages)
PASS  resampled mu_a grid                relerr=0.000e+00
PASS  resampled tumor indicator          relerr=0.000e+00
PASS  x-coordinate tracks axis 0         relerr=6.936e-08
PASS  x-coordinate flat along axis 1     spread_y/spread_x = 0.005
PASS  legacy axis orientation agrees     relerr=0.000e+00

INFO  Q0 boundary integrals              relerr=1.522e-02   (difference 1)
INFO  fluence                            relerr=4.049e-03   (difference 1)
INFO  p0                                 relerr=1.818e-02   (difference 1)
```

The pipeline scripts additionally reproduce serial results under MPI to
1.4e-8 on `p0` (float32 storage precision) and bit-exactly on the indicators.

## Environment

Built and tested against the `dolfinx` conda environment:
dolfinx 0.10.0, PETSc 3.25, mpich, h5py (MPI build),
Python 3.12. `pyvista` is installed for the plotting scripts.

Third-party packages

Package	| Version in dolfinx env |	Used in
| --- | ---| ---|
numpy	| 2.5.5	| nearly everything
h5py	| 3.16.0	| chromophore_decomposition, meshMover, eigendecom, both generate_mesh scripts, plot_TAC, run_optical_model
dolfinx	| 0.10.0	| cartesianGridResampler, femPhantom, meshMover, numpy2fem, both generate_mesh scripts, run_optical_model
mpi4py	| 4.1.2	| cartesianGridResampler, femPhantom, meshMover, both generate_mesh scripts, run_optical_model
ufl	| 2025.2.1 |	femPhantom, meshMover, source, generate_mesh_unstructured, run_optical_model
petsc4py |	3.25.6	| femPhantom, meshMover, petsc_utils, run_optical_model
scipy	| 1.18.1 | 	meshMover, both generate_mesh scripts, plot_TAC
matplotlib	| 3.11.2	| eigendecom, plot_TAC
basix	| 0.10.0	| generate_mesh_unstructured
gmsh |	4.15.2	| generate_mesh_unstructured
scikit-image (skimage)	| 0.26.0	|generate_mesh_unstructured
cupy	| not installed	| eigendecom
