# Porting notes: dce-moby4d → mobyx

`mobyx` started as a port of dce-moby4d's
[`moby`](https://github.com/precise-lab/dce-moby4d/tree/main/moby) package and
[`pipeline2`](https://github.com/precise-lab/dce-moby4d/tree/main/pipeline2)
scripts from **FEniCS 2019.1 + hIPPYlib** to **FEniCSx (DOLFINx) 0.10**. It
does not depend on hIPPYlib or hIPPYlibX.

This file is for anyone who knows the legacy code, or who needs to compare
output between the two. It covers:

* how each legacy file was carried over;
* what had to change, and why;
* which differences change the numbers;
* how the port was verified.

The [README](README.md) describes what the software does and how to run it.

## File map

| dce-moby4d | mobyx | how |
| --- | --- | --- |
| `moby/tissue_composition.py`, `tissue_composition.csv` | `mobyx/` | copied verbatim |
| `moby/pkModel.py` | `mobyx/pkModel.py` | copied verbatim |
| `moby/chromophore_decomposition.py`, `spectra.h5` | `mobyx/` | copied verbatim |
| `moby/femPhantom.py` | `mobyx/femPhantom.py` | ported |
| `moby/meshMover.py` | `mobyx/meshMover.py` | ported ([mesh motion](#mesh-motion)) |
| `moby/source.py` + `source.cpp` | `mobyx/source.py` | rewritten in UFL ([below](#sourcecpp--ufl)) |
| `moby/cartesianGridResampler.py` | `mobyx/cartesianGridResampler.py` | rewritten on the DOLFINx bounding-box tree |
| `moby/labels.py` | — | not carried over (unused) |
| hIPPYlib helpers | `mobyx/numpy2fem.py`, `mobyx/petsc_utils.py` | new ([below](#hippylib-helpers-with-no-hippylibx-counterpart)) |
| — | `mobyx/boundary.py` | new ([below](#boundarypy-robin-bc-with-a-refractive-index-step)) |
| `pipeline2/generate_mesh_structured.py` | `pipeline2/generate_mesh_structured.py` | ported; hexahedra added |
| `pipeline2/run_optical_model2.py` | `pipeline2/run_optical_model.py` | ported; models changed ([difference 4](#4-the-pipelines-beam-and-boundary-models-affects-results)) |
| `pipeline2/plot_TAC2.py` | `pipeline2/plot_TAC.py` | copied, then extended to the `*_ref` outputs |
| `pipeline2/eigendecom.py` | `pipeline2/eigendecom.py` | copied verbatim |
| `pipeline2/run_all.sh`, `job.slurm`, `submit_all.sh` | same names | adapted |
| `pipeline2/run_optical_model.py`, `plot_TAC.py` | — | not carried over (superseded by the `*2.py` versions) |
| — | `pipeline2/generate_mesh_unstructured.py`, `acoustic-inversion.py` | new |
| — | `mcx_validation/`, `unit_test/` | new |

The verbatim copies are pure NumPy/h5py. They are duplicated rather than
imported from `moby`, because `moby/__init__.py` imports `dolfin`, so the
legacy package cannot even be imported in a FEniCSx environment.

## What changed, and why

### `source.cpp` → UFL

The legacy package JIT-compiled a pybind11 module (`dolfin.compile_cpp_code`)
that exposed `dolfin::Expression` subclasses. DOLFINx has no `Expression`
class to subclass. The beams are analytic functions of position, so they are
now written symbolically in terms of `ufl.SpatialCoordinate`, and FFCx folds
them into the generated kernels. **`mobyx.source` compiles nothing**: the C++
file and its build step are gone.

`BoundaryQ0Source` needs the outward normal. The legacy `BoundaryNormal`
iterated over the facets of the current cell and kept whichever exterior facet
came last. That is ambiguous for a cell with more than one exterior facet, and
undefined for a cell with none. The port uses `ufl.FacetNormal`, which inside
an exterior-facet integral is exactly the normal of the facet being
integrated.

### hIPPYlib helpers with no hIPPYlibX counterpart

| legacy | `mobyx` |
| --- | --- |
| `hp.NumpyScalarExpression3D`, `hp.NumpyVectorExpression3D` | `mobyx.trilinear_sampler` |
| `hp.numpy2MeshFunction` | `mobyx.numpy2MeshTags` |
| `hp.assemblePointwiseObservation` | DOLFINx bounding-box tree + `Function.eval` inside `CartesianGridResampler` |
| `hp.PETScKrylovSolver` | `mobyx.KrylovSolver` (thin `petsc4py` wrapper) |

`hippylibX.pointwiseInterpolationMatrix` is the nearest equivalent of
`assemblePointwiseObservation`, but the resampler does not use it. An
interpolation matrix for 12.3 M grid points × 8 offsets needs far more memory
than caching the point-to-cell map and calling `Function.eval`.

The trilinear sampler reproduces the arithmetic of hIPPYlib's
`numpy2Expression.cpp` exactly. That includes its asymmetric out-of-bounds
test, which treats the z axis more strictly than x and y. This looks like an
upstream oversight; it is kept so the port does not silently change values at
the grid boundary.

### Point location in the resampler

The resampler finds, once, the cell that contains each sample point. Two
details:

* **Which cell.** Each point is assigned to the first *owned* cell, in
  bounding-box-tree order, that `dolfinx.geometry.compute_colliding_cells`
  accepts. With MPI, each point therefore belongs to exactly one rank.
* **How it is computed.** `compute_colliding_cells` runs a GJK distance
  computation for every candidate cell, and that dominated the set-up cost.
  The resampler therefore decides most (point, cell) pairs on affine
  tetrahedra from barycentric coordinates, vectorised. It sends to dolfinx
  only the pairs within a hair of dolfinx's tolerance, plus the cells too
  badly shaped to trust.

The result is identical point for point to calling dolfinx on every pair, and
`unit_test/` checks this. On the MOBY meshes this makes building a resampler
3.4× to 21× faster.

### Mass lumping

The legacy forms lumped the absorption and Robin terms with
`metadata={"representation": "quadrature"}, scheme="vertex"`. FFCx implements
the same vertex rule, so these terms translate directly; only the spelling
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
The rule is a deliberate FFCx feature: [`ffcx/ir/representation.py`](https://github.com/FEniCS/ffcx)
notes that it exists precisely because "the mass matrix is a simple diagonal
matrix". It supports cell, facet and ridge integrals.

The test suite checks that the assembled matrices are exactly diagonal
(off-diagonal mass `0.000e+00`). It also checks that their diagonals match the
legacy vertex-scheme assembly to 4e-16.

### Mesh motion

`dolfin.ALE.move` has no DOLFINx counterpart. DOLFINx exposes mesh node
coordinates as the writable array `mesh.geometry.x`. On the affine P1 meshes
used here, the dofs of a `("Lagrange", 1, (gdim,))` space are laid out in
exactly that order, so moving the mesh is a direct array update. `MeshMover`
asserts that layout at construction rather than assuming it. As in `moby`,
each `move` is measured from the undeformed configuration and is not
accumulated.

### Solver tolerance

`hippylib.PETScKrylovSolver` left the KSP at PETSc's default
**`rtol = 1e-5`**. `mobyx.KrylovSolver` defaults to `1e-9`. On these small
symmetric systems the tighter default costs only a few iterations. It is also
well below the float32 precision in which `p0` is stored. To change it, pass
`rtol=` or `solver_rtol=`.

## Differences you should know about before comparing results

Items 1–4 change the numbers. Difference 4 changes the absolute scale of `p0`.

### 1. The boundary source is integrated differently *(affects results)*

The legacy right-hand side `inner(0.5*illumination, v)*ds_lumped` was
vertex-lumped. That requires evaluating `Q0` **at a vertex**, where the
outward normal, and hence `Q0`, is not single-valued. The legacy answer
therefore depended on which exterior facet `BoundaryNormal` happened to visit
last.

The port integrates the right-hand side over facets with ordinary quadrature,
where the normal is unambiguous. This is the one place where the port is
deliberately *more accurate* than the original, rather than equivalent to it.

This was a choice, not a limitation. The vertex rule is available here too
(the left-hand side uses it), and switching the right-hand side to `ds_lump`
is a one-line change. Even then the port would not reproduce `moby` exactly,
because `ufl.FacetNormal` is the facet's own normal, while the legacy
`BoundaryNormal` used a cell-based one.

Measured on the test phantom, with the legacy beam and boundary condition:

| quantity | relative difference vs legacy |
| --- | --- |
| `Q0` boundary integrals | 1.5 % |
| fluence | 0.40 % |
| `p0` | 0.52 % |

Everything upstream of the boundary source agrees to machine precision
(≤ 3e-13): `so2`, `mu_a`, `mu_sp`, tissue volumes, the lumped operators and
the `SlitBeam` field itself.

### 2. Two resampler bugs, now fixed in *both* packages *(affects results)*

`moby.CartesianGridResampler` had two unintended behaviours. **Both have been
fixed in `moby` itself**, in dce-moby4d commit `7d746d6`. `mobyx` does the
correct thing unconditionally; neither package has a compatibility flag.

**(a) x and y were transposed.** The original called `np.meshgrid(x, y, z)`
without `indexing="ij"`. The point list was therefore ordered `(ny, nx, nz)`,
while the result was reshaped to `(nx, ny, nz)`. With the production grid
`N = [248, 248, 200]` this did not raise an error. Instead it silently
transposed the x and y axes of **every output volume**.

**(b) One of eight subsampling offsets was dropped.** With `subsampling=1`
the original built the 8 corner offsets of a 2-point Gauss rule. It then
iterated over `range(1, 8)`, so it averaged only 7 of them and rescaled by
1/7. On the test phantom the 7-corner and 8-corner averages differ by about
10 %.

> **Existing data is affected.** Any volume produced before these fixes has x
> and y transposed and was averaged over 7 corners. That includes the 200
> phases in dce-moby4d's `pipeline2/p0/` and `pipeline2/200_phases/`, and
> anything derived from them. Such data is *not* comparable with new output
> and should be regenerated.

The two packages now agree on resampled grids **bit for bit** (relative
difference 0.0). A mutual comparison alone could not catch an axis swap that
both packages shared, so the orientation is also checked independently on
each side, against the analytic field `f(x, y, z) = x`.

### 3. Mesh z-resolution, now fixed in *both* packages *(affects results)*

The original script cropped the mesh to the slab `[zmin*hz, zmax*hz]`, but
still divided it into `data.shape[2]` cells. This squeezed the full-volume
cell count into the slab, so cells were finer in z by a factor
`nz / (zmax - zmin)`. (The earlier `pipeline/` version meshed the *full* z
extent, where `data.shape` was the consistent choice. The mismatch arrived
with the cropping.)

All versions now divide z into `zmax - zmin` cells, so cells are isotropic.
The fix in dce-moby4d is commit `25c09c0`. It covers these three scripts:

* dce-moby4d [`pipeline2/generate_mesh_structured.py`](https://github.com/precise-lab/dce-moby4d/blob/main/pipeline2/generate_mesh_structured.py) (dolfin)
* dce-moby4d [`tests/generate_mesh_structured.py`](https://github.com/precise-lab/dce-moby4d/blob/main/tests/generate_mesh_structured.py) (dolfin, the same script with different defaults)
* mobyx [`pipeline2/generate_mesh_structured.py`](pipeline2/generate_mesh_structured.py) (DOLFINx)

With the production settings (`zmin=140`, `zmax=410`), this **reduces the
cell count** by a factor `nz / 270`. Meshes are therefore coarser in z, and
cheaper, than before. Any mesh generated with the old script, and everything
computed on it, should be regenerated.

### 4. The pipeline's beam and boundary models *(affects results)*

Differences 1–3 concern the port itself. `pipeline2/run_optical_model.py` goes
further and replaces two of the legacy models. Both replacements are
validated against Monte Carlo in [`mcx_validation/`](mcx_validation/).
`SlitBeam` is still in `mobyx`, so `tests_port/` can compare like with like.

**Beam: `SlitBeam` → `SlitDivergentBeam`.**

* *Legacy model.* `SlitBeam` modelled a diverging line source with a
  `1/(2π s²)` falloff and a hard angular cutoff. That falloff is dimensionally
  wrong for a line source: a line radiating into 3D falls off as `1/s`, not
  `1/s²`. The hard cutoff matches no real illuminator.
* *Replacement.* `SlitDivergentBeam` is the beam that MCX launches as
  `srctype="slit"`. It has a Gaussian angular spread of 7.5° (to 1/e²), set by
  `--slit-divergence`, and a power of 1 W per slit, set by `--slit-power`.
* *What is kept.* The slits keep their number (20), their placement (a circle
  of radius 40 mm about the mesh centre) and their orientation (inward,
  parallel to z).

**Boundary: index-matched → index-corrected Robin condition.** The legacy
surface terms were `φ/2` on the left and `Q0/2` on the right. The pipeline now
uses the partial-current condition for a tissue/water index step (n = 1.37 /
1.33; see [`boundary.py`](#boundarypy-robin-bc-with-a-refractive-index-step)):

```
D ∂φ/∂ν + φ/(2A) = 2 Q0/(1 + R_eff),     A = (1 + R_eff)/(1 - R_eff)
```

This has two effects:

* The left-hand side picks up an 8 % index correction.
* The right-hand side grows by a factor `4/(1 + R_eff) ≈ 3.8`. The legacy
  `Q0/2` was a factor of four below the partial-current form, which left the
  legacy fluence low by that factor against Monte Carlo.

The problem is linear in the source, so the second effect is a pure change of
scale, and no spatial feature of `p0` moves. Together with the change of beam,
though, it means **absolute values of `p0` are not comparable** with data
generated by dce-moby4d.

### 5. Minor

* `MeshMover.compute_displacement2`: the legacy comment listed ten tissue
  names for nine ids. It also put `spine` in the moving list, although id 94
  (spine) is in `ids_still`. The ids are unchanged; only the comment is
  corrected.
* `run_optical_model.py` gained several options: `--fov`, `-N`,
  `--start-time` and `--end-time` (defaulting to the legacy hard-coded
  values, so the pipeline can be run on a small test phantom), plus
  `--slit-divergence` and `--slit-power`.
* `run_optical_model.py` also writes outputs that the legacy script did not:
  * `disp/disp_<phase>.h5`, the displacement field;
  * `p0_ref/` and `indicator/*_ref.h5`, the same fields mapped back to the
    undeformed mesh.

  The legacy `p0/` and `indicator/` outputs keep their names and layout.
* `MeshMover.reset()` is new. It restores the undeformed configuration.

## Additions beyond the port

These have no `moby` counterpart.

### `SlitGaussianBeam` and `SlitDivergentBeam`

Both were added for the MCX validation in [`mcx_validation/`](mcx_validation/).

**`SlitGaussianBeam`** is a **collimated** slit beam with a Gaussian
transverse profile:

```
S(x) = I0 · exp(-t²/2σ²) · exp(-μa·s) · d̂,    |z - z_s| ≤ H/2,  s > 0
```

Here `s` is the distance travelled from the source plane and `t` is the
in-plane offset from the slit axis. It is the exact analytic counterpart of an
MCX `srctype="pattern"` launch over a rectangle that is Gaussian across the
slit and uniform along it. `mcx_validation/test_source.py` checks both against
that closed form: UFL agrees to 6e-16, MCX to 0.6 %.

**`SlitDivergentBeam`** is a slit of zero width whose spot is produced by a
Gaussian angular spread. It is the counterpart of MCX's `srctype="slit"`, and
agrees with it to better than 0.5 %. The pipeline uses it
([difference 4](#4-the-pipelines-beam-and-boundary-models-affects-results)).

`SlitBeam` is kept only for comparison with the legacy pipeline.

### `boundary.py`: Robin BC with a refractive-index step

`moby` assumes that the medium outside the tissue is index-matched, which
gives `D ∂φ/∂ν + φ/2 = ...`. With an index mismatch (mouse against water, for
example), part of the diffuse flux that reaches the surface is reflected back
in:

```
D ∂φ/∂ν + φ/(2A) = 2S/(1 + R_eff),     A = (1 + R_eff)/(1 - R_eff)
```

`robin_coefficient(n_in, n_out)` returns `(A, R_eff)`. It computes `R_eff` by
direct quadrature of the Fresnel coefficients, rather than with the usual
polynomial fit. (For comparison, `effective_reflection(..., polynomial=True)`
gives the fit; the two differ by about 7 % at `n = 1.4` against air.)

* Tissue against water gives `A = 1.089`, so the surface term changes by 8 %.
* Tissue against air gives `A = 2.95`, which matches the literature.

Note the source convention. Here `S` is the physical incident irradiance
normal to the surface. The legacy `Q0` uses a convention in which the same
boundary condition reads `D ∂φ/∂ν + φ/2 = Q0/2`, i.e. `Q0 = 4S`.

### Elsewhere

* `generate_mesh_structured.py --cell-type hexahedron` builds one hexahedron
  per voxel. The default is six tetrahedra per voxel.
* `generate_mesh_unstructured.py` builds a gmsh mesh that conforms to the
  body, tumour and core surfaces and is refined towards the vessels.
* `CartesianGridResampler` also resamples vector-valued functions.
* `acoustic-inversion.py` simulates PACT data and reconstructs p0 (see the
  [README](README.md#running)).

## Verification

### Against the legacy stack

```bash
cd tests_port
./run_tests.sh [max_ranks]    # default 4
```

The suite needs both conda environments: `dolfin` (legacy) and `dolfinx`
(port). It runs four steps:

1. builds a synthetic phantom;
2. computes reference quantities with the legacy stack in the `dolfin`
   environment;
3. reproduces them with `mobyx` in the `dolfinx` environment;
4. runs the pipeline scripts end to end.

Two design choices keep the comparison clean:

* **One mesh.** Both stacks use the *same* mesh: `make_mesh.py` writes plain
  points/cells arrays. The comparison therefore cannot be confounded by
  different tetrahedralisations.
* **Ordering-independent quantities.** Results are compared as integrals,
  dof-vector extrema and norms, and fields resampled onto a fixed Cartesian
  grid.

The suite compares the legacy models with their direct ports: `SlitBeam` and
the index-matched boundary condition. It does not use the models from
[difference 4](#4-the-pipelines-beam-and-boundary-models-affects-results).

Status: **18/18 checks pass at 1, 2, 3 and 4 MPI ranks.**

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

Under MPI, the pipeline scripts also reproduce the serial results. `p0` agrees
to 1.4e-8 (the float32 storage precision), and the indicators agree bit for
bit.

### Unit tests

```bash
./unit_test/run_tests.sh [max_ranks]    # default 4
```

These need only the `dolfinx` environment. They resample linear functions
(which the finite element space interpolates exactly) onto Cartesian grids,
inside and beyond the mesh, and check the result analytically. They also
check that the resampler's point location matches the dolfinx reference
exactly. They run on tetrahedral and hexahedral meshes, at 1 to `max_ranks`
MPI ranks.
