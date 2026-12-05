# Validating the diffusion approximation against Monte Carlo

Compares the diffusion-approximation (DA) optical forward model used in this
project against a [MCX](https://github.com/fangq/mcx) Monte Carlo reference, on
the real MOBY mouse phantom.

Two DA source models are compared against the same Monte Carlo run: the
boundary influx the pipeline uses, and an internal source deposited one
transport mean free path inside the tissue. They differ *only* in the
right-hand side — same operator, same mesh, same optical properties — so the
difference between them is entirely how the light gets in. It turns out to be
the whole story: the boundary influx is 30% low everywhere, the internal source
is within 2%.

```bash
conda activate dolfinx
./run_all.sh            # defaults: 0.3 mm voxels, 5e8 photons, 16 MPI ranks
./run_all.sh 1 2e9 32   # native 0.15 mm resolution
```

| file | what it does |
| --- | --- |
| `common.py` | geometry, optical properties, source placement — the single definition both codes consume |
| `prepare.py` | builds that definition from the phantom and writes `out/setup.{npz,json}` |
| `run_mcx.py` | Monte Carlo reference (needs a CUDA GPU and `pmcx`) |
| `run_da.py` | diffusion approximation via `mobyx` / DOLFINx; `--source robin` or `--source internal` |
| `compare.py` | metrics and figures |
| `test_source.py` | checks the DA source and the MCX source are the same beam |

## Requirements

Runs in the `dolfinx` conda environment plus `pmcx` (the MCX Python binding),
installed with `pip install pmcx`. Needs a CUDA GPU — this was run on an
NVIDIA L40S; 5×10⁸ photons through the 6.1 M-voxel mouse-in-water volume takes
about 13 s of kernel time, plus a few seconds for the calibration run. Most of
the volume is the 66 mm water column between the slit and the mouse. The phantom defaults to
`/scratch/uvilla/dce-moby/phantom_anatomy_0.h5`; override with `$MOBY_PHANTOM`
or `--phantom`.

Note `nvidia-smi` on this machine fails with an NVML version mismatch, but
`libcuda` itself is fine and MCX runs normally — don't let that scare you off.

## The problem both codes solve

**Geometry.** `phantom_anatomy_0.h5`, the first frame, 248×248×725 voxels at
0.15 mm, cropped to z voxels 140–410 (the imaging slab) and optionally
coarsened. The mouse is embedded in water; MCX simulates the water explicitly,
the DA meshes only the mouse and accounts for the water through the beam
attenuation and the boundary condition.

**Optical properties** at 800 nm, at the first imaging time (t = −36 s, before
the contrast bolus, so the contrast-agent term is identically zero). μa comes
from the same chromophore decomposition the pipeline uses; μs is recovered from
the reduced scattering and the anisotropy in `tissue_composition.csv`
(`μs = μs'/(1−g)`), since MCX needs the unreduced value.

MCX carries one medium per label, so μa must be piecewise constant. The
pipeline's sO2 is a *field* (a lightly diffused version of the prescribed
per-tissue values), so rather than invent a value, `prepare.py` computes that
field exactly as the pipeline does and averages it over each label:
`<sO2>_label = ∫_label sO2 / |label|`. Both codes then see identical media.

**Source.** A single slit, parallel to z, H = 20 mm, standing 80 mm off from
the *centre* of the mouse along the beam axis (65.8 mm from its front face),
pointing at it, normalised to 1 W.

The slit is a line: it has no width of its own. The spot it paints on the mouse
comes entirely from its angular spread, which is Gaussian across the slit and
zero along it, with a 1/e² half-angle of 7.5°. In terms of the launch slope
`u = tan θ`, `p(u) ∝ exp(−u²/2σ²)` reaches 1/e² at `u = 2σ`, so

```
σ = tan(7.5°)/2 = 0.065826
```

At a distance `s` the transverse profile is a Gaussian of standard deviation
`σ·s`, which is 4.33 mm where the beam first meets the body. In a
non-scattering medium the fluence rate is therefore known exactly:

```
φ(s,y,z) = (P/H) · g_σs(y − y_c)/1 · √(1+u²) · exp(−μa·s·√(1+u²)),
           u = (y − y_c)/s,     |z − z_c| ≤ H/2,    s > 0
```

including the `√(1+u²)` path-length lengthening of off-axis rays. This is
`run_mcx.analytic_water`, and it is what the MCX run is checked against.

In MCX this is the native `srctype="slit"` with `srcparam2 = [σ, 0, 0, 0]`.

**Boundary condition.** The partial-current (Robin) condition, corrected for the
refractive-index step between mouse tissue (n = 1.37) and water (n = 1.33):

```
D ∂φ/∂ν + φ/(2A) = 2S/(1 + R_eff),      A = (1 + R_eff)/(1 − R_eff)
```

`R_eff` is computed by direct Fresnel quadrature (`mobyx.robin_coefficient`).
Here it gives `R_eff = 0.0428`, `A = 1.0893` — the mismatch changes the surface
term by about 8% relative to the index-matched `φ/2` the pipeline assumes.

## The two source models

Both solve the same equation; they differ only in where the light is put.

**`--source robin`** — what the pipeline does. The beam enters as a *diffuse*
influx through the surface, `S = max(-n·S_vec, 0)`, and the Robin condition
carries the source term `2S/(1+R_eff)`.

This is wrong by construction, and not subtly. An isotropic influx has a large
fraction of its flux already pointing back out of the tissue, so a good part of
it leaves again within a fraction of a mean free path. A real collimated beam
does not: it travels roughly one transport mean free path inward before
scattering randomises its direction. The model therefore loses light that
physically should have penetrated, uniformly, everywhere.

**`--source internal`** — the boundary is left source-free and the beam is
deposited inside the tissue as an isotropic source, where it actually becomes
diffuse:

```
q(r) = μs'(r) · φ_coll(r),    φ_coll(r) = φ_beam(r) · exp(−∫ μt' dl),
μt' = μa + μs'
```

The *reduced* coefficients are what make this "a source one mean free path
deep". The deposition profile along a ray is `μs'·exp(−μt'·l)`, whose mean path
length is `1/μt' ≈ 1/μs'`. Attenuating with the unreduced `μt` instead would
extinguish the beam within ~0.01 mm and put the source straight back on the
surface, which is the thing the model exists to avoid. On the real phantom the
measured mean deposition depth is **1.415 mm against a transport mfp of
1.477 mm** (0.96 mfp) — reported every run, not assumed.

The line integral is cheap because of the slit's geometry. The slit has no
angular spread along its own axis, so the ray reaching a point at height `z`
left the slit at that same `z`: the fan is two-dimensional in every z-plane.
Each slice is resampled onto a polar grid centred on the slit, the integral
along a ray becomes a cumulative sum down the radius, and the result is mapped
back. Cost is O(voxels), not O(voxels × steps) — 0.9 s for the whole phantom.

The unscattered beam is not part of the diffusion field by construction. The
power absorbed before it ever scatters, `∫ μa φ_coll dV`, is computed and
reported separately, because MCX's voxel fluence *does* contain it and the two
energy budgets are not comparable until it is added back.

## Things that had to be got right

Three setup details each change the answer by a lot, and all three are now
checked rather than assumed.

**MCX's `unitinmm`.** MCX runs on a unit-spacing voxel grid and *defaults to
treating one voxel as 1 mm*. Left unset with 0.3 mm voxels, the mouse is
simulated with 3.3× its true optical thickness. `run_mcx.py` passes it
explicitly and refuses to run on anisotropic voxels (it is a single scalar).

**Absolute normalisation.** Before the main run, the same source is fired into
a box of pure water spanning the whole standoff, where the medium is
non-scattering and the answer is the closed form above. The ratio of MCX's
output to it must be 1; it comes out at 1.003 with a 1.6% residual over the
full 66 mm path. It is reported every run and the script aborts if it drifts
more than 5%, so a misdeclared geometry cannot produce a quiet,
plausible-looking comparison. The factor is deliberately **not** applied as a
correction: it is fitted from a separate, noisier run, so applying it would
inject bias rather than remove it.

**What `srcparam2` means for a slit.** The documentation says only "widths of a
Gaussian broadening across/along the slit", without units. Reading
`case(MCX_SRC_SLIT)` in `mcx_core.cu` settles it: the launch direction gets
`srcparam2[0]·√(2E)·cos φ` added along the across-slit unit vector, with
`E ~ Exp(1)` and `φ ~ U[0,2π)` — a Box–Muller pair, so the added component is
`σ·N(0,1)`. It is added perpendicular to an already-unit `v` and then
renormalised, so it is the *tangent* of the deflection, and it is divided by the
length of the basis vector it multiplies, so it is dimensionless and needs no
voxel-unit conversion. The calibration then confirms this empirically by
fitting the beam's second moment against distance: the recovered slope width is
0.065974 against the declared 0.065826, +0.22%. The run aborts if that check
fails by more than 5%, because the normalisation fit alone would not catch a
wrong width — a wider beam carrying the same power still fits nearly as well.

**Where a voxel starts.** The ray integral for the internal source samples
`μt'` off the voxel grid with `scipy.ndimage.map_coordinates`. Two defaults are
wrong here and both bias it the same way. Linear interpolation makes a ray begin
accumulating attenuation at the first voxel *centre*, and `mode="constant"`
treats everything outside `[0, n-1]` — outside the voxel centres — as empty even
at order 0. Either one shortens every ray by half a voxel, which inflates the
source by `exp(μt'·h/2)`: measured at **+4.9%** on a homogeneous slab. The media
are piecewise constant over cells, so the correct sampling is `order=0` with
`mode="grid-constant"`, whose extent is `[-0.5, n-0.5]`. That takes the slab
test from 4.9% to 0.3%, and it is checked against closed forms in
`test_source.py` rather than eyeballed.

**Absorbing domain faces.** `bc="aaaaaa"`. MCX otherwise applies Fresnel
reflection where the water (n = 1.33) meets the implicit n = 1 exterior at the
box walls. A downstream photon strikes the side walls at near-grazing incidence
and is totally internally reflected back in — pure artefact. With the long
water column and a diverging beam this matters: switching the faces back to the
default moves the recovered slope width from 0.065844 to 0.067390 (+2.4%) and
the normalisation from 1.0005 to 0.9909. The water is non-scattering, so a
photon that leaves the simulated region genuinely never returns and absorbing is
exact. This touches only the *domain* faces; the physical water/tissue index
step is an internal interface and is still handled by `isreflect` (default 1),
which is what the DA's Robin correction is accounting for.

## The beam models

These are the *beams* — the field the slit radiates. How that field is turned
into a source term for the diffusion equation is the previous section.

`moby.SlitBeam` models a *diverging* line source with a `1/(2π s²)` falloff and
a hard angular cutoff. That corresponds to no MCX source type, and the falloff
is dimensionally wrong for a line source anyway — a line radiating into 3D
falls off as `1/s`, not `1/s²`. It is kept only for the legacy pipeline.

`mobyx.SlitGaussianBeam` is a collimated sheet of fixed width σ — the right
model for a slit with a collimating lens, and what an MCX `srctype="pattern"`
launch produces.

`mobyx.SlitDivergentBeam` is the beam this comparison actually uses: a
zero-width line whose spot comes entirely from the angular spread, matching MCX
`srctype="slit"`. Its field is derived in the class docstring; the
`√(1+u²)` that lengthens an off-axis ray's path cancels against the one that
normalises the ray direction, which is why the expression is as simple as it is.

`test_source.py` verifies each beam and its MCX counterpart against the
*same closed form* — not against each other, so a test cannot pass by two
matching mistakes — and additionally asserts that the divergent beam's
magnitude *is* `run_mcx.analytic_water`, so the DA's source and the formula the
Monte Carlo is validated against cannot drift apart:

```
PASS  UFL beam matches closed form                   err=5.6e-16
PASS  total_power()                                  err=0.0
PASS  normalised_intensity gives unit power          err=0.0
PASS  BoundaryQ0Source on an entry face              err=2.3e-13
PASS  MCX pattern beam matches closed form           median |rel| 0.55%
PASS  divergent UFL beam matches closed form         err=7.3e-16
PASS  divergence_from_theta_1e2 round-trips          err=1.2e-16
PASS  spot_sigma at the source plane                 err=0.0
PASS  |S| equals run_mcx.analytic_water              err=1.8e-16
PASS  power through an entry plane                   1.000000 W of 1.0 W launched
PASS  MCX slit beam matches closed form              median |rel| 0.46%
PASS  beam_irradiance is |S| of the divergent slit   err=1.4e-16
PASS  converted power = (mus'/mut') x extinction     err=2.9e-03
PASS  ballistic absorption = (mua/mut') x extinction err=2.9e-03
PASS  mean deposition depth = 1/mut' (slab)          err=2.1e-03
PASS  thick slab: mean deposition depth = 1/mut'     err=2.4e-03
```

The last four check the internal source on a homogeneous slab, where every
quantity it reports is known in closed form: of the power that enters, a
fraction `1 − exp(−μt'L)` is extinguished, split between scattering and
absorption as `μs' : μa`, and the scattered part is deposited at mean path
length `1/μt' − L·exp(−μt'L)/(1 − exp(−μt'L))`.

## Results

0.3 mm voxels, 5×10⁸ photons, 4.83 M tetrahedra / 837 k P1 dofs. All three
fields are in the same absolute units (irradiance per watt launched) — **no
scale factor is fitted**; the ratios below are what the codes actually produce.

| depth below surface | DA/MCX, Robin influx | DA/MCX, internal source |
| --- | --- | --- |
| 0–1 mfp (0.0–1.5 mm) | 0.641 (36.3% err) | **0.797** (20.3%) |
| 1–2 mfp (1.5–2.9 mm) | 0.676 (32.4%) | **0.905** (9.5%) |
| 2–3 mfp (2.9–4.4 mm) | 0.690 (31.0%) | **0.953** (4.7%) |
| 3–5 mfp (4.4–7.4 mm) | 0.694 (30.6%) | **0.987** (2.0%) |
| 5–8 mfp (7.4–11.8 mm) | 0.696 (30.4%) | **1.007** (1.7%) |
| > 8 mfp (> 11.8 mm) | 0.696 (30.4%) | **1.008** (2.1%) |

Transport mean free path 1/μs' ≈ 1.48 mm. Over the resolved body:

| | median DA/MCX | median \|rel err\| | log-corr |
| --- | --- | --- | --- |
| Robin influx, overall | 0.691 | 30.9% | 0.9979 |
| Robin influx, > 2 mfp | 0.695 | 30.5% | 0.9998 |
| internal source, overall | 0.952 | 4.9% | 0.9968 |
| internal source, > 2 mfp | 0.985 | 2.3% | 0.9995 |

![profiles](figures/profiles.png)
![slices](figures/slices.png)

**The boundary influx gets the shape right and the magnitude wrong; the internal
source gets both.** The Robin ratio is a flat 0.69 — it varies by only 9% from
the surface to the deepest voxels and is constant to three figures beyond
3 mfp, which is why its log-correlation is the higher of the two (0.9998
against 0.9995 deeper than 2 mfp: a constant factor costs nothing in
correlation). The internal source removes that factor instead of fitting it:
beyond 3 mfp it agrees with the Monte Carlo to within 2%, and the ratio map in
`slices.png` goes from a uniform 0.7 wash to essentially white.

Neither model is good in the first mean free path, and neither can be. MCX's
voxel fluence there is dominated by the unscattered ballistic beam, which no
diffusion field can represent.

**Energy.** Per 1 W launched, absorbed in the body:

```
  MCX                0.2251 W (22.5%)
  Robin influx       0.1647 W (16.5%)   DA/MCX = 0.732
  internal source    0.1831 W (18.3%)   DA/MCX = 0.813
    + ballistic      0.0200 W           DA/MCX = 0.902
```

The Robin model delivers 89.7% of the launched power to the surface and then
re-emits a third of it. The internal model converts 85.3% of the launched power
into a diffuse source inside the tissue and absorbs a further 0.0200 W
ballistically; adding that back — MCX counts it, the diffusion field cannot —
closes the budget to 0.902. The residual 10% sits in the first mean free path,
where MCX's ballistic peak is, and is consistent with the depth table above.

**Why this is so much better than the 6 mm parallel slit.** The same comparison
with the beam 6 mm away and a fixed 2 mm sheet gave median DA/MCX ranging from
0.222 at the surface to 0.614 deep — a factor of 2.8 across depth — and a
log-correlation of 0.956. The depth dependence collapsed once the source became
the one MCX is actually launching. Almost none of that discrepancy was the
diffusion approximation itself; it was a source mismatch. What remained after
fixing the geometry was a constant 30% deficit, and that was the boundary
influx. The diffusion approximation itself, on this phantom at this wavelength,
is good to a couple of percent past 3 mfp.

### What this means for the pipeline

The pipeline computes `p0 ∝ μa φ`, so a near-constant factor is harmless for
reconstruction work where the absolute scale is arbitrary, and the Robin model
is adequate for that. Where the absolute scale matters — quantitative sO2,
contrast-agent concentration, comparing uptake near the surface against the
liver — the internal source is the model to use. It costs one extra ray-trace
(0.9 s) and nothing in the solve: the operator, the mesh and the Robin boundary
condition are unchanged, only the right-hand side moves from a surface integral
to a volume one.

Three caveats on the numbers:

* MCX's voxel fluence includes the unscattered ballistic beam, which neither DA
  can represent. This inflates MCX in the first millimetre or so and is why the
  0–1 mfp row is the worst one for both models.
* `max(-n·S, 0)` lights every front-facing facet with no occlusion test, while
  MCX's photons are stopped by whatever they hit first. Limbs and folds that
  shadow the trunk are lit in the Robin model and dark in MCX. The internal
  source is better but not immune: its ray integral does attenuate through an
  intervening limb, but only by that limb's `μt'`, with no notion of a surface
  being in shadow.
* μa is piecewise constant per label here, so the comparison does not test the
  pipeline's sO2 interpolation, only the transport model.

### Reproducibility

Both models are stable under resolution, the internal source somewhat less so.
Doubling the voxel size (0.3 mm / 5×10⁸ photons → 0.6 mm / 3×10⁷ photons, and
with it an 8× coarser tetrahedral mesh):

| | 0.3 mm | 0.6 mm | shift |
| --- | --- | --- | --- |
| Robin influx, median DA/MCX > 2 mfp | 0.695 | 0.707 | 1.7% |
| internal source, median DA/MCX > 2 mfp | 0.985 | 1.019 | 3.4% |
| internal source, converted power | 0.8528 W | 0.8793 W | 3.1% |
| internal source, mean deposition depth | 1.415 mm | 1.404 mm | 0.8% |
| MCX absorbed fraction | 22.51% | 22.53% | 0.1% |
| recovered beam divergence | 0.06600 | 0.06608 | 0.1% |

Log-correlations are unchanged to four figures (Robin 0.9998 → 0.9997, internal
0.9995 → 0.9996).

The internal source is the more resolution-sensitive of the two, and for a
reason worth knowing: its ray integral and its deposition profile are both
resolved on the voxel grid, and at 0.6 mm the 1.4 mm deposition depth is only
2.3 voxels. The residual error is in locating where each ray enters the body,
which is O(voxel) and biases the source upward as the grid coarsens — the
converted power and the deep ratio move together and in the same direction,
which is the signature of exactly that. It is the same effect as the half-voxel
bug above, now reduced to its irreducible discretisation floor rather than a
systematic error of 5%.

`figures/comparison.json` carries the full numbers.
