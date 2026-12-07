# Validating the diffusion approximation against Monte Carlo

Compares the diffusion-approximation (DA) optical forward model used in this
project against a [MCX](https://github.com/fangq/mcx) Monte Carlo reference, on
the real MOBY mouse phantom.

Three DA source models are compared against the same Monte Carlo run: the
boundary influx the pipeline uses; an internal source deposited one transport
mean free path inside the tissue; and the δ-Eddington model, which keeps the
forward-scattering peak with the collimated beam, computes that beam with DG1
on the mesh, and feeds the diffusion equation with an isotropic and a
forward-dipole source. They differ *only* in the right-hand side — same
operator, same mesh, same optical properties — so the difference between them
is entirely how the light gets in. It turns out to be the whole story. The
boundary influx is 30% low everywhere. The internal source is within 2% beyond
3 mfp but 23% low in the layer the beam enters through. δ-Eddington is the
only one that gets that entry layer right (11% low, with a third of the
spread), and pays for it with a uniform 7–8% deficit at depth.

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
| `run_dEdd.py` | δ-Eddington: DG1 collimated beam + the same P1 diffusion operator |
| `compare.py` | metrics and figures |
| `test_source.py` | checks the DA source and the MCX source are the same beam, and the δ-Eddington solver against closed forms |
| `diag_raytrace_slab.py` | diagnostic: the voxel ray trace's error against resolution, on a flat slab with a closed form |
| `diag_internal_dg.py` | diagnostic: the internal-source model fed by the DG1 beam instead of the ray trace |
| `diag_slab.py` | diagnostic: δ-Eddington vs internal source on 1D, flat and 45°-staircase slabs, against 1D closed forms |

The `diag_*.py` scripts are not run by `run_all.sh`. Each one backs a specific
claim below, and the claim names its script.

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

## The source models

All three solve the same equation; they differ only in where the light is
put.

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

**`run_dEdd.py`** — δ-Eddington. The internal source fixes *where* the beam
becomes diffuse, but still assumes it scatters isotropically once it does. At
g = 0.9 it does not: a single scattering event barely turns a photon. The
δ-Eddington approximation replaces the Henyey–Greenstein phase function by a
forward δ-peak carrying a fraction `f = g²` of the scattering, plus a linearly
anisotropic remainder with `g* = g/(1+g)`. `f = g²` matches the first two
moments of Henyey–Greenstein. Scattering into the δ-peak does not change a
photon's direction, so that light stays in the collimated beam:

```
μs* = μs(1 − g²) = μs'(1 + g),    μt* = μa + μs*,    μs* g* = g μs'
```

The transport coefficient `μa + μs*(1 − g*) = μa + μs'` is unchanged. So `D`,
the operator, the mesh and the Robin coefficient are exactly the other two
models' (`run_da.diffusion_form` is the one definition all three use). The
radiance splits into a collimated part along the ray direction `ŝ` and a
diffuse P1 part:

```
∇·(ŝ φc) + μt* φc = 0                                   collimated, DG1
−∇·(D∇φd) + μa φd = μs* φc − ∇·(3D μs* g* φc ŝ)         diffuse,    P1
F_d·ν = φd/(2A),    F_d = −D∇φd + 3D μs* g* φc ŝ
```

The partial-current condition applies to the *diffuse* flux. Written in terms
of `F_d` it is natural, and the weak form has no boundary source term at all:

```
a(φd, v) = ∫ μs* φc v + ∫ 3D μs* g* φc ŝ·∇v
```

The second term is a forward dipole: the light scattered out of the beam keeps
a fraction ≈ g of its direction. This is not a small correction. In the 1D
closed-form test, dropping it lowers the deep fluence by 28%. The fluence
written out is `φd + φc`, since MCX's voxel fluence counts the unscattered
light too. The two parts are also saved separately.

At g = 0.9 the collimated beam is extinguished by `μt* = 1.30 /mm`, 1.9 times
`μt'`. So the scattered light starts out shallower than the internal model's:
mean path length **0.760 mm (0.51 mfp)**, against 1.415 mm. The dipole then
carries it forward.

*The collimated part* is upwind DG1 in conservative form, on the DA mesh. The
inflow datum is `S·ν` on `{S·ν < 0}`, with `S` the flux of
`mobyx.SlitDivergentBeam`. That is exactly the influx the Robin model spreads
diffusely over the surface, entering collimated here. The conservative form
makes the discrete energy budget exact rather than approximate: on the phantom,
`P_in = P_scattered + P_absorbed + P_out` closes to 9×10⁻¹². The same matrix
with right-hand side `φc` gives `ψ = ℓ φc` (because `ŝ·∇ℓ = 1`), so the mean
deposition depth costs one more solve, not a ray trace. At 0.3 mm that is
19.3 M DG1 dofs and 51 GMRES iterations (block-Jacobi/ILU(0)): 40 s on
16 ranks, under 2 minutes for the whole run.

Unlike the voxel ray trace, nothing in this depends on the phantom being
voxels, so it carries over to the unstructured meshes in `pipeline2`. Three
caveats:

* Upwind DG needs interior-facet integrals. DOLFINx can only assemble those
  across a partition boundary if the cell on the far side is present as a
  ghost, and `create_submesh` only ghosts the cells it is handed. Hence
  `common.build_mesh(..., ghosted=True)`. DOLFINx refuses outright otherwise,
  so this cannot fail silently.
* The inflow condition is applied on every facet the beam enters through. A
  ray that leaves the body and re-enters is therefore re-lit at full strength,
  where the ray trace would attenuate it through the tissue it crossed. On this
  phantom, 0.4% of the lines along the beam re-enter, and 0.1% of the
  illuminated slab lies behind a re-entry. The Robin model has the same blind
  spot. Relatedly, **0.0288 W (3.2% of what enters) leaves still collimated**,
  almost all of it (0.0286 W) sideways, through faces normal to y; the split
  is printed every run. These are diverging rays that
  cross the side face of a voxel step into the water before reaching the next
  step. MCX simulates the same staircase.
* Upwind DG1 is not monotone across a jump, and the collimated field has
  genuine jumps: along the rays grazing each voxel step's edge, and at the
  slit's ends. `φc` dips to −5.7% of its peak there, but the negative part
  carries 0.003% of the scattered power. Both numbers are printed every run.

*Cross-check.* `common.ballistic_source` with `μs'` replaced by `μs*` computes
the same collimated field by an unrelated method, a polar ray trace on the
voxel grid. `run_dEdd.py` runs it every time (1.2 s):

```
                         DG1   ray trace
  scattered (W)       0.8572      0.8700
  absorbed (W)        0.0105      0.0107
  mean depth (mm)      0.760       0.756
  voxel ratio DG1 / ray trace: median 0.9886, IQR [0.9597, 1.0355]
```

The 1.5% gap in converted power is inside the ray trace's own error band. On a
flat slab with the same `μt*` (`diag_raytrace_slab.py`), the ray trace's
extinguished power is −0.1% off at 0.3 mm but +3.8% at 0.6 mm and +0.9% at
0.15 mm: its error depends on how the faces fall against its polar sampling.
DG1, by contrast, converges at second order in `test_source.py`. Swapping the
internal model's ray-traced beam for a DG1 one (`diag_internal_dg.py`) moves
its converted power from 0.8528 W to 0.8440 W, and its deep DA/MCX from 1.007
to 0.998. The beam method therefore accounts for about 1% of the comparison,
not more.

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
PASS  DG1 collimated beam matches closed form        err=2.2e-03
PASS  DG1 path-length moment matches closed form     err=4.7e-03
PASS  DG1 converges at second order (rate - 2)       observed rate 1.94
PASS  DG1 energy balance in = extinguished + out     err=3.0e-13
PASS  δ-Eddington phi_d matches the 1D closed form   err=2.2e-08
PASS  collimated part is E0 exp(-mu_t^* z)           err=1.9e-06
PASS  ...and still does at the phantom's 0.3 mm      err=4.6e-04
PASS  dipole term pushes light deeper                (x0.720 without it)
```

The internal-source checks are on a homogeneous slab, where every quantity it
reports is known in closed form: of the power that enters, a fraction
`1 − exp(−μt'L)` is extinguished, split between scattering and absorption as
`μs' : μa`, and the scattered part is deposited at mean path length
`1/μt' − L·exp(−μt'L)/(1 − exp(−μt'L))`.

The δ-Eddington checks come in two parts. First, the divergent slit through a
homogeneous slab, solved with DG1 and compared with
`φc = |S|·exp((μa^w − μt*)ℓ)` and `ψ = ℓφc`. The beam only diverges, so the
side faces are pure outflow and that closed form holds everywhere. Second, the
whole model on a 1D slab with the index-corrected Robin condition on both
faces. There
`φd = C e^{−μt* z} + B₁ e^{−κz} + B₂ e^{−κ(L−z)}`, and the dipole term enters
both `C` and the boundary conditions. A sign error in it, or a stray boundary
source term, cannot pass. The same comparison at the phantom's 0.3 mm
resolution, where the beam decays over 2.6 cells, is still good to 5×10⁻⁴.

## Results

0.3 mm voxels, 5×10⁸ photons, 4.83 M tetrahedra / 837 k P1 dofs, plus
19.3 M DG1 dofs for the δ-Eddington beam. All four fields are in the same
absolute units (irradiance per watt launched) — **no scale factor is fitted**;
the ratios below are what the codes actually produce. Bold marks the smallest
error in each row.

| depth below surface | DA/MCX, Robin influx | DA/MCX, internal source | DA/MCX, δ-Eddington |
| --- | --- | --- | --- |
| 0–1 mfp (0.0–1.5 mm) | 0.641 (36.3% err) | 0.797 (20.3%) | **0.805** (19.8%) |
| 1–2 mfp (1.5–2.9 mm) | 0.676 (32.4%) | **0.905** (9.5%) | 0.876 (12.5%) |
| 2–3 mfp (2.9–4.4 mm) | 0.690 (31.0%) | **0.953** (4.7%) | 0.902 (9.8%) |
| 3–5 mfp (4.4–7.4 mm) | 0.694 (30.6%) | **0.987** (2.0%) | 0.916 (8.4%) |
| 5–8 mfp (7.4–11.8 mm) | 0.696 (30.4%) | **1.007** (1.7%) | 0.927 (7.3%) |
| > 8 mfp (> 11.8 mm) | 0.696 (30.4%) | **1.008** (2.1%) | 0.929 (7.1%) |

Transport mean free path 1/μs' ≈ 1.48 mm. Over the resolved body:

| | median DA/MCX | median \|rel err\| | log-corr |
| --- | --- | --- | --- |
| Robin influx, overall | 0.691 | 30.9% | 0.9979 |
| Robin influx, > 2 mfp | 0.695 | 30.5% | 0.9998 |
| internal source, overall | 0.952 | 4.9% | 0.9968 |
| internal source, > 2 mfp | 0.985 | 2.3% | 0.9995 |
| δ-Eddington, overall | 0.901 | 9.9% | 0.9987 |
| δ-Eddington, > 2 mfp | 0.917 | 8.3% | 0.9999 |

The depth table measures depth from *any* surface, so its first row mixes the
face the beam enters through with the dark far side of the body. `compare.py`
therefore also reports the **entry layer** separately: the 76,310 voxels where
the collimated beam still carries more than 10⁻³ of its peak (mean depth
1.85 mm).

| entry layer | median DA/MCX | IQR |
| --- | --- | --- |
| Robin influx | 0.688 | [0.652, 0.727] |
| internal source | 0.772 | [0.603, 0.875] |
| δ-Eddington | **0.886** | [0.846, 0.928] |

![profiles](figures/profiles.png)
![slices](figures/slices.png)

**The boundary influx gets the shape right and the magnitude wrong; beyond the
first couple of mean free paths, the internal source gets both.** The Robin
ratio is a flat 0.69. It varies by only 9% from the surface to the deepest
voxels and is constant to three figures beyond 3 mfp, which is why its
log-correlation beats the internal source's (0.9998 against 0.9995 deeper than
2 mfp: a constant factor costs nothing in correlation). The internal source
removes that factor instead of fitting it: beyond 3 mfp it agrees with the
Monte Carlo to within 2%, and its ratio map in `slices.png` goes from a uniform
0.7 wash to essentially white.

Neither of those two can be right where the beam enters. MCX's voxel fluence
there contains the unscattered beam, which no diffusion field represents. In
`slices.png` this is the dark band along the lit face of the internal-source
ratio map, down to about 0.4; the entry-layer IQR of [0.60, 0.88] is that band.

**δ-Eddington gets the entry layer right, and the depth slightly wrong.** It
carries the unscattered and forward-scattered light explicitly; the collimated
part is 9% of its fluence in the entry layer. So the band disappears: its ratio
map is the same pale ~0.9 from the lit face through to the back. The
entry-layer median rises from 0.77 to 0.89 with a third of the spread, and its
log-correlation beyond 2 mfp is the best of the three (0.9999). The price is a
flat 7–8% deficit at depth, where the internal source is within 2%.

That deficit belongs to the δ-P1 model, not to its implementation:

* The exact 1D solutions with these coefficients, at normal incidence, put
  δ-Eddington's deep fluence 2.5% below the internal source's at 10 mm. The
  finite element solution at 0.3 mm reproduces both closed forms to 0.03%
  (`diag_slab.py --geometry 1d`).
* Giving both models the same DG1 beam, the phantom puts δ-Eddington 6.7%
  below the internal source deeper than 3 mfp, a ratio of 0.933
  (`diag_internal_dg.py`).
* With the same slit and coefficients, a flat voxel slab at normal incidence
  falls below the 1D ratio by 3% at 10 mm depth, and by more the deeper it
  goes (`diag_slab.py --geometry flat`). A 45° voxel staircase matches the 1D
  oblique-incidence closed form to 0.3% below 7 mm
  (`diag_slab.py --geometry tilt45`). So the extra 3D gap appears without the
  mouse's curvature, and it is not caused by the voxel staircase. A finite
  beam, against the laterally infinite plane wave of the 1D solution, is the
  likely cause, but it has not been isolated.

So with MCX as the reference, an isotropic source at one transport mean free
path gives the deep field the right amplitude on this phantom at this
wavelength. The δ-Eddington source is the better description near the surface,
and comes out 7% low deep down.

**Energy.** Per 1 W launched, absorbed in the body:

```
  MCX                0.2251 W (22.5%)
  Robin influx       0.1647 W (16.5%)   DA/MCX = 0.732
  internal source    0.1831 W (18.3%)   DA/MCX = 0.813
    + ballistic      0.0200 W           DA/MCX = 0.902
  δ-Eddington        0.2030 W (20.3%)   DA/MCX = 0.902
    of which collimated 0.0105 W, diffuse 0.1924 W
```

The Robin model delivers 89.7% of the launched power to the surface and then
re-emits a third of it. The internal model converts 85.3% of the launched power
into a diffuse source inside the tissue and absorbs a further 0.0200 W
ballistically. Adding that back (MCX counts it, the diffusion field cannot)
closes the budget to 0.902. The residual 10% sits in the first mean free path,
where MCX's ballistic peak is, and is consistent with the depth table above.

δ-Eddington lets in the same 0.8966 W as the Robin model, but collimated. Of
that, 0.8572 W scatters into the diffuse field, 0.0105 W is absorbed before
scattering, and 0.0288 W leaves still collimated through the staircase (see
above). Its budget needs no correction, since the collimated part is in the
fluence. It lands on the same 0.902 as the internal model with its ballistic
term added back, to 0.02%, though split differently: 0.0105 W against
0.0200 W absorbed before scattering. There is no known reason they must agree.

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

Where the first couple of millimetres matter — skin, superficial vessels, a
superficial tumour — δ-Eddington is the model to use. It is the only one within
11% in the entry layer, and its error there has a third of the spread. It also
has the best log-correlation of the three. Deeper down, it is 7–8% low where
the internal source is within 2%. It costs a DG1 solve on the same mesh (40 s
on 16 ranks at 0.3 mm), against the ray trace's 0.9 s. In return, nothing
about it requires a voxel grid. That matters for `pipeline2`'s unstructured
meshes, and for either model: the internal source, driven by a DG1 beam
(`run_dEdd.CollimatedTransport` with `μt'` and no dipole), reproduced its
ray-traced result to 1% here.

Three caveats on the numbers:

* MCX's voxel fluence includes the unscattered ballistic beam, which neither the
  Robin nor the internal DA can represent. This inflates MCX in the first
  millimetre or so and is why the 0–1 mfp row is the worst one for both.
  δ-Eddington carries it, but only approximately. Its collimated beam decays
  with `μt*`, not the true `μt = μa + μs` (6.8 /mm), so it stands for
  unscattered *and* slightly scattered light together.
* `max(-n·S, 0)` lights every front-facing facet with no occlusion test, while
  MCX's photons are stopped by whatever they hit first. Limbs and folds that
  shadow the trunk are lit in the Robin model and dark in MCX. The internal
  source is better but not immune: its ray integral does attenuate through an
  intervening limb, but only by that limb's `μt'`, with no notion of a surface
  being in shadow. δ-Eddington's inflow condition re-lights a ray that
  re-enters the body, the Robin model's blind spot again; on this phantom that
  touches 0.1% of the illuminated slab.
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

That floor is O(voxel) in size but not of fixed sign. On a flat slab with the
internal source's coefficients (`diag_raytrace_slab.py --coefficients
internal`), the ray trace's extinguished power is off by +3.6% at 0.6 mm,
−0.4% at 0.3 mm and +0.7% at 0.15 mm. The +3.6% at 0.6 mm matches the phantom's
+3.1% shift. The non-monotone sequence means the 0.3 mm result should not be
read as converged to better than about 1%.

The δ-Eddington model has not been through this resolution study yet. It is
the one most likely to need it: its 0.77 mm extinction length is 2.6 voxels at
0.3 mm and would be 1.3 at 0.6 mm. What has been checked is that its two
solvers keep their accuracy at 0.3 mm on closed forms (`test_source.py`, parts
6 and 7).

`figures/comparison.json` carries the full numbers.
