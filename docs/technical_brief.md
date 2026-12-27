# Ground-to-UAV Optical Power Beaming at 2 km
## Atmospheric compensation study — technical brief

**System under study.** 5 kW CW, 1064 nm Yb-fiber source, 30 cm beam director,
2 km horizontal path in humid air, delivering to a 30 cm circular PV array
(707 cm²) on a UAV. Hard constraint: **10 W/cm² peak irradiance** at the
receiver; target 3–5 W/cm² average. Cooperative 1550 nm beacon, ground
Shack-Hartmann sensor, 32-mode deformable mirror.

**Maturity: TRL 2–3.** This is a validated wave-optics study, not hardware.

---

## 1. Headline findings

**1. Thermal blooming is not the binding constraint here; turbulence is.**
At 5 kW with a deliberately expanded beam, blooming costs **0.81 percentage
points** of coupling efficiency and *lowers* peak irradiance (8.82 → 8.26
W/cm²) by spreading the beam. Turbulence alone drives peak from 8.82 to
**13.28 W/cm²**, breaching the ceiling, and collapses PV string-mismatch from
0.577 to 0.454. The distortion number is **N_D = 0.53** — weak-blooming regime.
Peak temperature rise is 0.67 mK.

The reason is structural: the beam is already expanded to 17.8 cm to respect
the damage ceiling, and blooming is essentially extra defocus. Adding defocus
to an already-defocused beam does little. *A project premised on blooming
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

**Recommendation: derate to ~3 kW, or enlarge the array.** No controller in
this study makes 5 kW reliably compliant.

**3. A flat-top transmit profile is the largest single lever, and it is
passive.** Super-Gaussian order m=6 versus a Gaussian: efficiency 56.2% →
**62.0%**, string-mismatch 0.438 → 0.560, peak 12.73 → 10.68 W/cm². That
exceeds what adaptive optics delivers, costs nothing per engagement, and
should be baselined before any control investment.

**4. The cooperative beacon must be an extended, reciprocity-matched emitter —
a hardware requirement, not a simulation detail.** Measured against true path
aberration:

| beacon w₀ | correlation | regression slope | verdict |
|---|---|---|---|
| 5 mm | −0.09 | −0.08 | unusable |
| 20 mm | −0.08 | −0.02 | unusable |
| 50 mm | 0.07 | 0.00 | unusable |
| **90 mm** | **0.94** | **0.94** | near-unbiased |
| 150 mm | 0.92 | 1.85 | biased (aperture-clipped) |

A point-like beacon samples a narrow pencil of air at the UAV end while the
17.8 cm beam samples a wide column (the cone effect / focal anisoplanatism),
and scintillates into branch points over 2 km. **Classical phase conjugation
is worthless without a ~18 cm beacon aperture.** The matched choice is the
reverse of the beam's own 30 cm → 17.8 cm geometry.

---

## 2. Validation

No downstream result is trusted until these pass. Run `python -m sim.validate`.

| Gate | Result | Tolerance |
|---|---|---|
| Vacuum energy conservation (Parseval) | 6.7×10⁻¹⁵ rel. | < 10⁻¹⁰ |
| Gaussian diffraction vs `w(z)=w₀√(1+(z/z_R)²)` | 3.6×10⁻¹⁴ % | < 1 % |
| Grid convergence, N: 512→1024 | 0.020 % | < 2 % |
| Step convergence, n_z: 100→200 | 0.0011 % | < 2 % |
| Max phase gradient per cell (aliasing) | 0.008 rad | < π |
| Blooming centroid shift | −2.96 mm, **upwind** | must be < 0 |
| Turbulence r₀ recovery (structure function) | 0.950 m vs 0.792 m (19.9%) | < 25 % |
| Torch propagator vs NumPy engine | 0.0022 % worst | < 1 % |

**Two real bugs were caught by these gates and are worth recording.**

- *Turbulence PSD units.* The coefficient 0.023 belongs to the phase PSD in
  cyclic spatial frequency; it was being evaluated on angular wavenumber. The
  correct angular coefficient is 0.023·(2π)^(5/3) = 0.4924. Every screen was
  **21.4× too weak in variance** until the structure-function gate caught it.
- *Beacon geometric curvature.* With no atmosphere, the finite-range beacon
  reconstructs as 1.095 rad of pure Noll defocus. Conjugating it would defocus
  the uplink and destroy the delivery spot. Now calibrated out against a
  reference measurement, as a fielded system does.

A third numerical defect — reconstructing slopes as `Im(∇u/u)`, which diverges
at branch points — was replaced by the intensity-weighted form
`Im(conj(u)·∇u)` with weight `|u|²`, which has no division and is also the
more faithful Shack-Hartmann model.

---

## 3. Controller benchmark

Trained end-to-end by backpropagating through the differentiable propagator;
the network is a residual on the classical conjugate solution, so at
initialisation it *is* phase conjugation. Baseline is a 6-iteration leaky
integrator on beacon slopes, deliberately given noiseless full-resolution
sensing and no loop delay — **stronger than a real system**, which is the
honest direction to err.

### test (n = 48, in-distribution)

| strategy | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| uncompensated | 62.77% | 2031 W | 10.64 | 15.13 | 0.647 | 48% |
| AO open-loop | 64.34% | 2066 W | 10.62 | 16.05 | 0.642 | 48% |
| AO closed-loop | 64.30% | 2067 W | 10.64 | 16.18 | 0.642 | 48% |
| **learned** | **64.83%** | **2498 W** | 10.66 | **13.64** | **0.768** | 54% |

The learned controller delivers **+21% over closed-loop AO** at the same mean
peak and a *lower* 95th-percentile peak. The gain comes from **uniformity**
(mismatch 0.768 vs 0.642), not from concentrating power — which matters,
because concentration is what the ceiling forbids.

### bloom_only (n = 16, held out — turbulence never seen off in training)

| strategy | η | delivered | peak | mismatch | breach |
|---|---|---|---|---|---|
| uncompensated | 64.25% | 2351 W | 5.35 | 0.731 | 0% |
| AO closed-loop | 65.48% | 2295 W | 5.50 | 0.701 | 0% |
| **learned** | 65.46% | **2900 W** | 5.96 | **0.886** | 0% |

Generalises: +26% over AO on a regime absent from training. Note classical AO
*loses* delivered power here (2295 < 2351) — it improves Strehl while
worsening uniformity.

### ood (n = 32, out of distribution: Cn² 5×10⁻¹⁵–2×10⁻¹⁴, wind 0.8–2 m/s, RH 88–98%)

| strategy | η | delivered | peak mean | mismatch | breach |
|---|---|---|---|---|---|
| uncompensated | 40.39% | 739 W | 25.93 | 0.368 | 100% |
| AO closed-loop | 52.17% | 742 W | 39.44 | 0.285 | 100% |
| learned | 35.89% | 840 W | **21.97** | **0.469** | 100% |

**Everything fails out of distribution.** All strategies breach on every
sample. Classical closed-loop AO is actively harmful — it raises peak to 39.44
W/cm² and drops mismatch to 0.285 while delivering no more power than doing
nothing. The learned controller degrades most gracefully on peak and
uniformity but **loses coupling efficiency** (35.9% vs 40.4% uncompensated).
No configuration here is viable in these conditions.

### Objective weighting is not a free parameter

| λ_area | λ_peak | delivered | peak mean | breach |
|---|---|---|---|---|
| 3 | 0 | 2745 W | 14.93 | **100%** |
| 300 | 0 | 2694 W | 12.56 | 96% |
| 300 | 60 | 2498 W | 10.66 | 54% |

With a weak penalty the network **learned to ignore the damage ceiling** and
bought a headline +33% by cooking the receiver. An area-averaged overshoot term
does not bind, because one hot speckle barely moves an area mean. A direct peak
term is what controls breaches. The first two rows are reported deliberately:
*the apparent win was an artefact of the loss function.*

### Latency

83,488 parameters. **CPU: 186 µs mean, 427 µs p99 → 5.3 kHz ceiling.**
GPU: 429 µs — slower, because a 32-output MLP is kernel-launch-bound, not
compute-bound. This is the **network forward pass only**. A real loop budget
must add WFS integration and readout, centroiding, reconstruction, DM
settling, and the 6.7 µs one-way propagation delay; those typically dominate.
The honest claim is that inference is *not* the bottleneck, not that the loop
runs at 5 kHz.

---

## 3b. Compliant operating point (3 kW)

The derate sweep in §1 says 5 kW cannot meet the ceiling. The whole pipeline
was therefore re-run from scratch at **P_tx = 3000 W** — fresh datasets, fresh
training, same `safe` objective weights and same held-out splits. Separate
model per operating point; transmit power is not a network input.

### test (n = 48)

| strategy | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| uncompensated | 63.35% | 1236 W | 6.47 | 9.56 | 0.651 | **4%** |
| AO open-loop | 64.27% | 1245 W | 6.32 | 9.60 | 0.645 | **4%** |
| AO closed-loop | 64.25% | 1247 W | 6.31 | 9.60 | 0.646 | **4%** |
| learned | **71.29%** | **1653 W** | 9.41 | 12.56 | **0.772** | 29% |

### bloom_only (n = 16, held out)

| strategy | η | delivered | peak mean | mismatch | breach |
|---|---|---|---|---|---|
| uncompensated | 64.69% | 1432 W | 3.23 | 0.738 | **0%** |
| AO closed-loop | 65.42% | 1390 W | 3.29 | 0.708 | **0%** |
| learned | **70.75%** | **1893 W** | 5.09 | **0.892** | **0%** |

### ood (n = 32)

| strategy | η | delivered | peak mean | mismatch | breach |
|---|---|---|---|---|---|
| uncompensated | 45.06% | 521 W | 15.63 | 0.388 | 88% |
| AO closed-loop | 52.43% | 525 W | 18.97 | 0.335 | 97% |
| learned | 51.46% | 614 W | 19.70 | 0.397 | 100% |

Latency for the 3 kW model: 213 µs mean, 478 µs p99 → 4.7 kHz.

### What the 3 kW point actually shows — read this before quoting it

**Derating works, and it is the control-free fix.** Uncompensated breach falls
from 48% at 5 kW to **4%** at 3 kW, and classical AO holds that while adding
~1% efficiency. On the turbulence-free `bloom_only` split **every strategy is
at 0% breach**, and there the learned controller delivers **1893 W vs 1390 W**
for classical AO — **+36% with no ceiling violations at all.** That is the one
genuinely clean 0%-breach headline in this study, and it is restricted to the
no-turbulence regime.

**On the full test split the learned controller spends the derate margin.** It
buys +32% delivered power (1653 W vs 1247 W) by pushing peak from 6.3 to 9.4
W/cm², taking breach from 4% to 29%. It is doing exactly what it was asked to
— maximise delivered power subject to a penalty — and the headroom created by
derating is the resource it spends.

**Three attempts to suppress this failed, and the failure is informative:**

| peak penalty | λ_peak | breach | peak mean | delivered |
|---|---|---|---|---|
| max-based | 60 | 33% | 9.63 | 1647 W |
| max-based | 600 | 31% | 9.51 | 1653 W |
| top-k, margin 0.78 | 400 | 29% | 9.41 | 1653 W |

A 10× weight increase moved breach by 2 points. Replacing `max()` — whose
gradient touches exactly one pixel, letting the optimiser relocate a hot spot
rather than remove it — with a dense mean-of-top-2% penalty moved it 2 more.
Delivered power stayed pinned at ~1650 W throughout. **That is not a tuning
problem.** Delivering 32% more power into a fixed 707 cm² aperture necessarily
raises irradiance; the controller raises the dim cells (mismatch 0.651 →
0.772, which is what the objective rewards) and the hot tail rises with them.
Peak-to-average goes from 2.41 to 3.11.

**Conclusion: at 3 kW you can have ceiling compliance or the AI gain, not
both.** The compliant configuration is uncompensated or classical AO at 4%
breach and ~1245 W. If the learned controller's +32% is wanted at ≤4% breach,
the fix is more receiver area or a lower power still — not a better loss
function. A further derate to ~2.2 kW would give the controller the same
headroom to spend while keeping the absolute peak under 10 W/cm²; that run is
not in this brief.

**OOD remains unviable at 3 kW.** Breach is 88–100% for every strategy. Lower
power helps the magnitude (peak 25.9 → 15.6 W/cm² uncompensated) but not the
conclusion.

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

**DM is modal, not physical.** 32 Zernike modes with a stroke limit — no
influence functions, inter-actuator coupling, hysteresis or temporal response.
Optimistic on spatial fidelity: a real 32-channel device would have fitting
error within the mode set. Mode count is the right first-order limit (Noll
residual at J=32, D/r₀=2.3 is ≈0.058 rad², fitting Strehl ≈0.94).

**Blooming model.** Steady-state, isobaric, pure-convection. Neglects thermal
conduction, buoyancy, the full Navier–Stokes response including the acoustic
transient, kinetic cooling, aerosol heating, and turbulent mixing of the
thermal wake. Steady state assumes the wind has swept the beam channel clear
at least once (≈70 ms at 5 m/s).

**Separate model per operating point.** Transmit power is not a network
input; the 5 kW and 3 kW controllers are trained independently. A single
power-conditioned controller was not attempted.

**AO baseline is deliberately optimistic.** Noiseless full-resolution slopes,
no loop delay, no anisoplanatism between beacon and beam path, no DM lag.

**Not modelled at all:** aerosol scattering detail, platform jitter and
tracking error, PV electrical/thermal response, laser-safety hazard zones,
cloud and precipitation, and any closed-loop temporal dynamics (every result
is a single frozen atmosphere, not a time series).

---

## 5. Compute and reproduction

NumPy/SciPy reference engine + PyTorch 2.11 (CUDA 12.8) differentiable mirror.
Hardware used: RTX 4050 Laptop (6 GB), i7-13650HX, 16 GB RAM.
Validation suite ≈3 min. Dataset generation 288 samples ≈5 min.
Training 40 epochs ≈11 min. Evaluation (96 samples, 6-iteration closed loops)
≈6 min. Blender 5.2.1 headless, Cycles/OptiX: hero frame ≈17 s.

```
python -m sim.validate                      # all gates
python -m ai.controller --generate --train --evaluate \
       --lambda-ceiling 300 --lambda-peak 60 --tag safe          # 5 kW
python -m ai.controller --generate --train --evaluate --power 3000 \
       --ds-tag _3kw --lambda-ceiling 300 --lambda-peak 400 \
       --peak-margin 0.78 --tag safe_3kw_topk                    # 3 kW
python -m ai.export_case --split test --tag safe
python make_figures.py
blender --background --python blender/render_scene.py -- --split test
```

Every `.npy` ships with a `.json` sidecar recording the full config that
produced it. `/blender` computes no physics; every luminous element in the
render is a direct texture mapping of a simulated irradiance array, with the
axis scale factors stated in the image.
