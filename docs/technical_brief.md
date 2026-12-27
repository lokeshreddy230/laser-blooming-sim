# Ground-to-UAV Optical Power Beaming at 2 km
## Atmospheric compensation study — technical brief

**System under study.** 5 kW CW, 1064 nm Yb-fiber source, 30 cm beam director,
2 km horizontal path in humid air, delivering to a 30 cm circular PV array
(707 cm²) on a UAV. Hard constraint: **10 W/cm² peak irradiance** at the
receiver; target 3–5 W/cm² average. Cooperative 1550 nm beacon, ground
Shack-Hartmann sensor, 32-mode deformable mirror.

**Maturity: TRL 2–3.** This is a validated wave-optics study, not hardware.

> **Revision note.** All controller numbers in this document are POST-BUGFIX.
> An independent review found that the return-beacon path applied an extra
> reversal after an `argsort` that had already reversed the layer ordering, so
> the downlink beacon traversed the turbulence screens `0→7` — the same order
> as the uplink — instead of `7→0`. Every wavefront measurement, for both the
> AO baseline and the network, was therefore taken through the wrong
> atmosphere. The fix improved the classical baseline and changed the learned
> controller's result qualitatively (see §3). Datasets were regenerated and
> all controllers retrained from scratch with fixed seeds.

---

## 1. Headline findings

**1. Thermal blooming is not the binding constraint here; turbulence is.**
At 5 kW with a deliberately expanded beam, blooming costs **0.81 percentage
points** of coupling efficiency and *lowers* peak irradiance (8.82 → 8.26
W/cm²) by spreading the beam. Turbulence alone drives peak from 8.82 to
**13.28 W/cm²**, breaching the ceiling, and collapses PV string-mismatch from
0.577 to 0.454. The distortion number is **N_D = 0.53** — weak-blooming
regime. Peak temperature rise is 0.67 mK. *A project premised on blooming
compensation at these parameters would be solving the wrong problem.*

**2. The link as specified cannot meet its own damage ceiling.** Uncompensated,
**48% of test atmospheres breach 10 W/cm²** — before any control is applied. A
power derate sweep (n=16) shows compliance is a power problem, not a control
problem:

| P_tx | η | peak mean | peak p95 | breach rate | captured |
|---|---|---|---|---|---|
| 5.00 kW | 62.3% | 11.72 | 14.92 | 75% | 3114 W |
| 4.00 kW | 62.6% | 9.38 | 11.96 | 38% | 2503 W |
| 3.50 kW | 62.7% | 8.20 | 10.53 | 19% | 2195 W |
| **3.00 kW** | 62.9% | 7.02 | 9.08 | **0%** | 1886 W |

**Recommendation: derate to ~3 kW, or enlarge the array.**

**3. A flat-top transmit profile is the largest single lever, and it is
passive.** Super-Gaussian order m=6 versus a Gaussian: efficiency 56.2% →
**62.0%**, string-mismatch 0.438 → 0.560, peak 12.73 → 10.68 W/cm². That
exceeds what adaptive optics delivers and costs nothing per engagement.

**4. The cooperative beacon must be an extended, reciprocity-matched emitter —
a hardware requirement, not a simulation detail.** Measured against true path
aberration (re-measured after the beacon bugfix):

| beacon w₀ | correlation | regression slope | verdict |
|---|---|---|---|
| 5 mm | 0.30 | 1.06 | unusable (corr too low) |
| 20 mm | −0.15 | 0.00 | unusable |
| 50 mm | 0.07 | 0.01 | unusable |
| **90 mm** | **0.94** | **0.89** | near-unbiased |
| 150 mm | 0.93 | 1.82 | biased (aperture-clipped) |

A point-like beacon samples a narrow pencil of air at the UAV end while the
17.8 cm beam samples a wide column (the cone effect / focal anisoplanatism),
and scintillates into branch points over 2 km. **Classical phase conjugation
is only viable with an extended ~18 cm beacon**, reciprocity-matched to the
beam's own 30 cm → 17.8 cm geometry.

---

## 2. Validation

Seven gates. Run `python -m sim.validate`.

| Gate | Result | Tolerance |
|---|---|---|
| Vacuum energy conservation (Parseval) | 6.7×10⁻¹⁵ rel. | < 10⁻¹⁰ |
| Gaussian diffraction vs `w(z)=w₀√(1+(z/z_R)²)` | 3.6×10⁻¹⁴ % | < 1 % |
| Grid convergence, N: 512→1024 **at fixed n_z=100** | 0.018 % | < 2 % |
| Step convergence, n_z: 100→200 **at fixed N=1024** | 0.0011 % | < 2 % |
| Max **raw** phase gradient per cell (aliasing) | 0.0040 rad | < π |
| Blooming centroid shift | −2.96 mm, **upwind** | must be < 0 |
| Turbulence r₀ recovery (structure function) | 19.9 % | < 25 % |
| **Return beacon layer order** | `[7,6,5,4,3,2,1,0]` | must be reversed |
| Torch propagator vs NumPy engine | 0.0022 % | < 1 % |

### Bugs caught, and how

**By the gates, during development:**

- *Turbulence PSD units.* The coefficient 0.023 belongs to the phase PSD in
  cyclic spatial frequency; it was being evaluated on angular wavenumber. The
  correct angular coefficient is 0.023·(2π)^(5/3) = 0.4924. Every screen was
  **21.4× too weak in variance** until the structure-function gate caught it.
- *Beacon geometric curvature.* With no atmosphere, the finite-range beacon
  reconstructs as 1.095 rad of pure Noll defocus. Conjugating it would
  defocus the uplink and destroy the delivery spot. Now calibrated out
  against a reference measurement, as a fielded system does.
- *Division by a near-null field.* Reconstructing slopes as `Im(∇u/u)`
  diverges at branch points. Replaced by the intensity-weighted form
  `Im(conj(u)·∇u)` with weight `|u|²` — no division, and a more faithful
  Shack-Hartmann model.

**By independent review, after publication — the gates missed these:**

- *Return-beacon double reversal* (described above). A new gate,
  `gate_beacon_reverse_order`, now tags each screen with a unique marker and
  asserts the order the propagator actually consumes them in, rather than
  re-deriving the index arithmetic (which would simply repeat the bug if the
  derivation were wrong).
- *DM stroke clipping mismatch.* The NumPy mirror clipped at ±40 rad; the
  PyTorch training path did not clamp at all. The network was trained against
  a mirror with unlimited stroke and scored against a clipped one. Both now
  read a single `STROKE_LIMIT_RAD` constant.
- *Convergence test varied two things at once.* The grid-convergence figure
  compared (N=1024, n_z=100) against (N=512, n_z=50), so neither the grid nor
  the step number was isolated. Now an N-series at fixed n_z and an n_z-series
  at fixed N.
- *Phase gradient unwrapped before differencing.* The aliasing check called
  `np.unwrap` first, which removes exactly the >π steps the check exists to
  find. Now raw differences.
- *Non-strict JSON.* Sidecars contained the bare token `Infinity` (a
  collimated beam legitimately has `focal_length = inf`), which strict parsers
  reject. Non-finite floats are now written as the strings `"Infinity"`,
  `"-Infinity"`, `"NaN"`, which still survive `float()` on the way back in.

---

## 3. Controller benchmark — 5 kW

Trained end-to-end by backpropagating through the differentiable propagator;
the network is a residual on the classical conjugate solution, so at
initialisation it *is* phase conjugation. Baseline is a 6-iteration leaky
integrator on beacon slopes, deliberately given noiseless full-resolution
sensing and no loop delay — **stronger than a real system**. Fixed seed 0.

### test (n = 48, in-distribution)

| strategy | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| uncompensated | 62.77% | 2031 ± 219 W | 10.64 | 15.13 | 0.647 | 47.9% |
| AO open-loop | 64.43% | 2080 ± 244 W | 10.48 | 15.36 | 0.645 | 47.9% |
| AO closed-loop | **64.39%** | 2083 ± 239 W | 10.47 | 15.47 | 0.646 | 45.8% |
| **learned** | 62.99% | **2469 ± 374 W** | **10.04** | **12.53** | **0.780** | **43.8%** |

**+18.6% delivered power over closed-loop AO, at a lower mean peak, a much
lower 95th-percentile peak, and a lower breach rate than either baseline.**
Note the learned controller has *worse* raw coupling efficiency (62.99% vs
64.39%): it is not collecting more light, it is distributing what it collects
far more evenly (mismatch 0.780 vs 0.646). For a series-stringed PV array that
is the quantity that matters.

This is a cleaner result than the pre-bugfix version reported, where the
learned controller showed higher η but a *worse* breach rate (54%) than doing
nothing. With a correct return beacon it is better on every safety measure.

### bloom_only (n = 16, held out — turbulence never switched off in training)

| strategy | η | delivered | peak mean | mismatch | breach |
|---|---|---|---|---|---|
| uncompensated | 64.25% | 2351 W | 5.35 | 0.731 | 0% |
| AO closed-loop | 65.48% | 2295 W | 5.50 | 0.701 | 0% |
| **learned** | 64.24% | **2854 W** | 5.48 | **0.889** | **0%** |

**+24.4% over classical AO with zero ceiling violations**, on a regime absent
from training. Classical AO *loses* delivered power here (2295 < 2351): it
improves Strehl while worsening uniformity.

### ood (n = 32: Cn² 5e-15–2e-14, wind 0.8–2 m/s, RH 88–98%)

| strategy | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| uncompensated | 40.39% | 739 W | 25.93 | 44.48 | 0.368 | 100% |
| AO open-loop | 52.72% | 951 W | 32.69 | 47.37 | 0.360 | 100% |
| AO closed-loop | 54.03% | 831 W | 38.30 | 59.15 | 0.307 | 100% |
| learned | 36.48% | 833 W | **22.31** | **33.10** | **0.454** | 100% |

**Everything fails out of distribution.** All strategies breach on every
sample. Classical closed-loop AO is actively harmful — peak 38.3 W/cm² and
mismatch down to 0.307. The learned controller is safest on peak and best on
uniformity but **loses coupling efficiency badly** (36.5% vs 40.4%
uncompensated). No configuration here is viable in these conditions.

### Fair-input ablation: WFS-only (5 kW)

The headline controller receives four ground-truth atmospheric scalars (Cn²,
wind, RH, temperature) that a fielded system would have to estimate. Classical
AO receives none of them. To make the comparison like-for-like, a second
controller was trained on **the 32 wavefront-sensor modes alone** — exactly
what the AO loop sees. Same datasets, same seed, same objective.

| test (n=48) | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| AO closed-loop | 64.39% | 2083 W | 10.47 | 15.47 | 0.646 | 45.8% |
| learned, full input | 62.99% | 2469 W | 10.04 | 12.53 | 0.780 | 43.8% |
| **learned, WFS-only** | 62.07% | **2436 W** | **9.90** | **12.25** | **0.781** | **41.7%** |

| bloom_only (n=16) | η | delivered | peak mean | mismatch | breach |
|---|---|---|---|---|---|
| AO closed-loop | 65.48% | 2295 W | 5.50 | 0.701 | 0% |
| learned, full input | 64.24% | 2854 W | 5.48 | 0.889 | 0% |
| **learned, WFS-only** | **67.89%** | **3036 W** | 6.19 | **0.894** | **0%** |

**Removing the privileged inputs costs 1.3% of delivered power (2469 → 2436
W) and makes the controller marginally safer (43.8% → 41.7% breach).** On the
held-out blooming-only split it is actually *better* (3036 W vs 2854 W) —
fewer inputs, less to overfit to.

This is the single most important ablation in the study. **The learned
controller's advantage does not come from being handed atmospheric state that
the classical baseline lacks.** It comes from what it does with the same
wavefront measurement.

### Objective weighting is not a free parameter

| λ_area | λ_peak | delivered | peak mean | breach |
|---|---|---|---|---|
| 3 | 0 | 2745 W | 14.93 | **100%** |
| 300 | 0 | 2694 W | 12.56 | 96% |
| 300 | 60 | 2498 W | 10.66 | 54% |

*(pre-bugfix figures, retained as the ablation that motivated the final
objective.)* With a weak penalty the network **learned to ignore the damage
ceiling** and bought a headline +33% by cooking the receiver. An
area-averaged overshoot term does not bind, because one hot speckle barely
moves an area mean. A direct peak term is what controls breaches.

### Latency

83,488 parameters, both figures from the **same run** (the 5 kW `safe` model):

| device | mean | p99 | implied ceiling |
|---|---|---|---|
| **CPU** | **151.6 µs** | 328.7 µs | 6.6 kHz |
| GPU (RTX 4050) | 282.4 µs | 374.9 µs | 3.5 kHz |

The GPU is *slower*: a 32-output MLP is kernel-launch-bound, not
compute-bound. This is the **network forward pass only**. A real loop budget
must add WFS integration and readout, centroiding, reconstruction, DM
settling, and the 6.7 µs one-way propagation delay, which together dominate.
The honest claim is that inference is not the bottleneck — not that the loop
runs at 6.6 kHz.

---

## 3b. Compliant operating point (3 kW)

Datasets regenerated and controller retrained at **P_tx = 3000 W** with the
corrected beacon, `λ_area=300, λ_peak=400, peak_margin=0.78`, seed 0.

| test (n=48) | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| uncompensated | 63.35% | 1236 W | 6.47 | 9.56 | 0.651 | **4.2%** |
| AO closed-loop | 64.34% | 1256 W | 6.22 | 9.11 | 0.650 | **2.1%** |
| learned | **71.32%** | **1667 W** | 9.35 | 12.37 | **0.779** | 29.2% |

| bloom_only (n=16) | η | delivered | peak mean | mismatch | breach |
|---|---|---|---|---|---|
| uncompensated | 64.69% | 1432 W | 3.23 | 0.738 | **0%** |
| AO closed-loop | 65.42% | 1390 W | 3.29 | 0.708 | **0%** |
| **learned** | **70.40%** | **1887 W** | 4.99 | **0.894** | **0%** |

| ood (n=32) | η | delivered | peak mean | mismatch | breach |
|---|---|---|---|---|---|
| uncompensated | 45.06% | 521 W | 15.63 | 0.388 | 87.5% |
| AO closed-loop | 54.04% | 628 W | 16.95 | 0.388 | 93.8% |
| learned | 51.68% | 611 W | 17.99 | 0.388 | 100% |

Latency for the 3 kW model: 147.8 µs CPU mean / 316.9 µs p99; 288.1 µs GPU.

### What the 3 kW point shows — read this before quoting it

**Derating works, and it is the control-free fix.** Uncompensated breach falls
from 48% at 5 kW to **4.2%** at 3 kW, and classical AO halves that again to
**2.1%**. On the turbulence-free `bloom_only` split every strategy is at **0%
breach**, and there the learned controller delivers **1887 W vs 1390 W** for
classical AO — **+35.8% with no ceiling violations at all.** That is the one
genuinely clean 0%-breach headline in this study, and it is restricted to the
no-turbulence regime.

**On the full test split the learned controller spends the derate margin.** It
buys +32.7% delivered power (1667 W vs 1256 W) by pushing peak from 6.2 to
9.4 W/cm², taking breach from 2.1% to 29.2%. It is doing what it was asked to
— maximise delivered power subject to a penalty — and the headroom created by
derating is the resource it spends.

Three attempts to suppress this failed (pre-bugfix figures; the pattern is
unchanged after the fix):

| peak penalty | λ_peak | breach | delivered |
|---|---|---|---|
| max-based | 60 | 33% | 1647 W |
| max-based | 600 | 31% | 1653 W |
| top-k, margin 0.78 | 400 | 29% | 1653 W |

A 10× weight increase moved breach by 2 points. Replacing `max()` — whose
gradient touches exactly one pixel, letting the optimiser relocate a hot spot
rather than remove it — with a dense mean-of-top-2% penalty moved it 2 more.
Delivered power stayed pinned at ~1650 W throughout. **That is not a tuning
problem.** Delivering ~33% more power into a fixed 707 cm² aperture
necessarily raises irradiance; the controller raises the dim cells (mismatch
0.651 → 0.779, which is what the objective rewards) and the hot tail rises
with them.

**Conclusion: at 3 kW you can have ceiling compliance or the AI gain, not
both.** The compliant configuration is classical AO at 2.1% breach and
~1256 W. If the learned controller's +33% is wanted at ≤4% breach, the fix is
more receiver area or a lower power still — not a better loss function.

**OOD remains unviable at 3 kW**: 88–100% breach for every strategy.

---

## 4. Honesty disclosures

**Absorption coefficient is a parametrised fit, and it scales blooming
linearly.** `α_abs = 2.0×10⁻⁵ + 5.0×10⁻⁶·w` m⁻¹ (w = absolute humidity in
g/m³) is constructed to give 0.10 km⁻¹ at 25 °C / 70% RH. It is **not** a
HITRAN line-by-line calculation. Published values at 1064 nm span roughly
0.02–0.2 km⁻¹. Every blooming result carries that uncertainty — about a factor
of two. Sensitivity is quantified rather than hidden: over RH 20→90%,
α 0.043→0.123 km⁻¹, η 63.2→53.2%, N_D 0.23→0.65.

**PV string model is first-order.** Cells are tiled 8×8, each series string
current-limited by its dimmest cell. Ignores bypass diodes, cell I–V curves,
temperature coefficients and partial-shading recovery. A useful relative
indicator, not an electrical prediction.

**DM is modal, not physical.** 32 Zernike modes with a ±40 rad stroke limit
(now enforced identically in NumPy and PyTorch) — no influence functions,
inter-actuator coupling, hysteresis or temporal response. Optimistic on
spatial fidelity: a real 32-channel device would have fitting error within the
mode set.

**Blooming model.** Steady-state, isobaric, pure-convection. Neglects thermal
conduction, buoyancy, the full Navier–Stokes response including the acoustic
transient, kinetic cooling, aerosol heating, and turbulent mixing of the
thermal wake.

**Separate model per operating point.** Transmit power is not a network input;
the 5 kW and 3 kW controllers are trained independently.

**AO baseline is deliberately optimistic.** Noiseless full-resolution slopes,
no loop delay, no anisoplanatism between beacon and beam path, no DM lag.

**No temporal prediction.** Every result is a single frozen atmosphere with no
time axis. The published neural-AO literature competes on predicting the
atmosphere one or two frames ahead to defeat loop delay; this controller does
not attempt that, which is the largest methodological gap in the study.

**Not modelled at all:** aerosol scattering detail, platform jitter and
tracking error, PV electrical/thermal response, laser-safety hazard zones,
cloud and precipitation.

---

## 5. Compute and reproduction

NumPy/SciPy reference engine + PyTorch 2.11 (CUDA 12.8) differentiable mirror.
Hardware: RTX 4050 Laptop (6 GB), i7-13650HX, 16 GB RAM.
Validation suite ≈2 min. Dataset generation 288 samples ≈5 min.
Training 40 epochs ≈11 min. Evaluation (96 samples, 6-iteration closed loops)
≈6 min. Blender 5.2.1 headless, Cycles/OptiX: hero frame ≈18 s.

```bash
python -m sim.validate                       # seven gates
python -m ai.physics_torch                   # torch vs numpy cross-check

# 5 kW headline
python -m ai.controller --generate --train --evaluate \
       --lambda-ceiling 300 --lambda-peak 60 --tag safe --seed 0

# 5 kW fair-input ablation (reuses the same datasets)
python -m ai.controller --train --evaluate --wfs-only \
       --lambda-ceiling 300 --lambda-peak 60 --tag safe_wfs_only --seed 0

# 3 kW compliant operating point
python -m ai.controller --generate --train --evaluate --power 3000 \
       --ds-tag _3kw --lambda-ceiling 300 --lambda-peak 400 \
       --peak-margin 0.78 --tag safe_3kw_topk --seed 0

python -m ai.export_case --split test --tag safe
python make_figures.py
blender --background --python blender/render_scene.py -- --split test
```

The trained weights (`data/controller_safe*.pt`, ~340 KB each) **are
committed**, so the AI results can be replayed with `--evaluate` alone, with
no dataset regeneration or retraining. Generated `.npy` / `.npz` arrays are
not committed; their `.json` provenance sidecars are, so the exact
configuration behind every figure is in the repository.

Training is seeded (`--seed 0`) but not bit-reproducible: cuDNN kernel
selection is nondeterministic, so expect small run-to-run variation in the
third significant figure.
