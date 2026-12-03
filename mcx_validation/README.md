# Validating the diffusion approximation against Monte Carlo

Compares the diffusion-approximation (DA) optical forward model used in this
project against a [MCX](https://github.com/fangq/mcx) Monte Carlo reference, on
the real MOBY mouse phantom.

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
| `run_da.py` | diffusion approximation via `mobyx` / DOLFINx |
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

## The source model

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

`test_source.py` verifies each DA beam and its MCX counterpart against the
*same closed form* — not against each other, so a test cannot pass by two
matching mistakes — and additionally asserts that the divergent beam's
magnitude *is* `run_mcx.analytic_water`, so the DA's source and the formula the
Monte Carlo is validated against cannot drift apart:

```
PASS  UFL beam matches closed form              err=5.6e-16
PASS  total_power()                             err=0.0
PASS  normalised_intensity gives unit power     err=0.0
PASS  BoundaryQ0Source on an entry face         err=2.3e-13
PASS  MCX pattern beam matches closed form      median |rel| 0.54%, max 1.6%
PASS  divergent UFL beam matches closed form    err=7.3e-16
PASS  divergence_from_theta_1e2 round-trips     err=1.2e-16
PASS  spot_sigma at the source plane            err=0.0
PASS  |S| equals run_mcx.analytic_water         err=1.8e-16
PASS  power through an entry plane              1.000000 W of 1.0 W launched
PASS  MCX slit beam matches closed form         median |rel| 0.46%, max 1.3%
```

## Results

0.3 mm voxels, 5×10⁸ photons, 4.83 M tetrahedra / 837 k P1 dofs. Both fields
are in the same absolute units (irradiance per watt launched) — **no scale
factor is fitted**; the ratios below are what the two codes actually produce.

| depth below surface | median DA/MCX | median \|rel err\| | log RMSE |
| --- | --- | --- | --- |
| 0–1 mfp (0.0–1.5 mm) | 0.641 | 36.3% | 0.491 |
| 1–2 mfp (1.5–2.9 mm) | 0.676 | 32.4% | 0.385 |
| 2–3 mfp (2.9–4.4 mm) | 0.690 | 31.0% | 0.368 |
| 3–5 mfp (4.4–7.4 mm) | 0.694 | 30.6% | 0.364 |
| 5–8 mfp (7.4–11.8 mm) | 0.696 | 30.4% | 0.361 |
| > 8 mfp (> 11.8 mm) | 0.696 | 30.4% | 0.360 |

Transport mean free path 1/μs' ≈ 1.48 mm. Overall, across the resolved body,
median DA/MCX = 0.691 with a log-space correlation of **0.9979**; deeper than
2 mfp the correlation is **0.9998**.

![profiles](figures/profiles.png)
![slices](figures/slices.png)

**The shape is right to within a near-constant factor.** The ratio varies by
only 9% from the surface to the deepest voxels (0.641 → 0.696) and is flat to
three significant figures beyond 3 mfp. The ratio map in `slices.png` is a
uniform wash of 0.7 across the whole body, with a thin rim at the entry face.

**Where the missing light goes.** The energy audit:

```
absorbed in the body, per 1 W launched:
  MCX   0.225 W (22.5%)
  DA    0.165 W (16.5%)      DA/MCX = 0.732
```

The DA delivers 89.7% of the launched power to the mouse surface. Water
absorption over the 65.8 mm standoff accounts for 87.7% of that
(`exp(-0.002·65.8)`), and essentially all of the beam is intercepted — the spot
is σ = 4.3 mm wide against a body 27 mm across. The remaining ~2 points are the
occlusion limitation noted below. So the light *arrives*; the DA then re-emits
it instead of absorbing it. That is the expected failure of injecting a
collimated beam as a **diffuse** boundary influx: an isotropic influx has a
large fraction of its flux pointed back out and leaves immediately, whereas MCX
carries the beam roughly one transport mean free path inward before scattering
randomises it.

**Why this is so much better than the 6 mm parallel slit.** The same comparison
with the beam 6 mm away and a fixed 2 mm sheet gave median DA/MCX ranging from
0.222 at the surface to 0.614 deep — a factor of 2.8 across depth — and a
log-correlation of 0.956. The depth dependence collapsed once the source became
the one MCX is actually launching. Almost none of the old discrepancy was the
diffusion approximation itself; it was a source mismatch.

### What this means for the pipeline

The pipeline computes `p0 ∝ μa φ`, so a near-constant factor is harmless for
reconstruction work where the absolute scale is arbitrary. At 9% variation over
the full depth range the residual bias is now small enough not to dominate
depth-dependent contrast (sO2 estimates, contrast-agent uptake near the surface
versus in the liver) — unlike the 2.8× swing the old geometry produced.

If the remaining factor matters, the standard fix is not to tune the boundary
condition but to stop injecting the beam at the boundary at all: represent the
collimated beam as a *volumetric* isotropic source
`q(r) = μs'(r)·E(r)` with `E` the attenuated ballistic irradiance, depositing
roughly one transport mean free path inside and keeping the Robin condition as
a source-free boundary. That is a change to the forward model, not to this
comparison, so it is flagged here rather than made.

Three caveats on the numbers:

* MCX's voxel fluence includes the unscattered ballistic beam, which the DA
  cannot represent by construction. This inflates MCX in the first millimetre
  or so and is part of why the 0–1 mfp row is the worst one.
* `max(-n·S, 0)` lights every front-facing facet with no occlusion test, while
  MCX's photons are stopped by whatever they hit first. Limbs and folds that
  shadow the trunk are lit in the DA and dark in MCX; this is what puts the DA's
  surface power ~2 points above what the beam geometry alone allows.
* μa is piecewise constant per label here, so the comparison does not test the
  pipeline's sO2 interpolation, only the transport model.

### Reproducibility

Results are stable under resolution. Doubling the voxel size (0.3 mm / 5×10⁸
photons → 0.6 mm / 3×10⁷ photons, and with it an 8× coarser tetrahedral mesh)
moves the deep median ratio from 0.695 to 0.707 — 1.7% — and leaves the
log-correlation at 0.9997 against 0.9998. MCX's absorbed fraction is 22.53%
against 22.51%, and the independently recovered beam divergence 0.06608 against
0.06600. `figures/comparison.json` carries the full numbers.
