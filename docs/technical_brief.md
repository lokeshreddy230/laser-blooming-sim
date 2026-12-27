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
>
> A second independent replay of that commit confirmed the fix, all gates and
> the WFS-only result, and prompted the fixed-input diagnostic in §3 — which
> shows that most of the learned controller's power gain comes from a
> **static** learned beam shape rather than live adaptation. No retraining was
> needed for that round; the checkpoints are unchanged.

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
power derate sweep (n=16, uncompensated) shows the breach rate is driven by
power, not control:

| P_tx | η | peak mean | peak p95 | breach rate | captured |
|---|---|---|---|---|---|
| 5.00 kW | 62.3% | 11.72 | 14.92 | 75% | 3114 W |
| 4.00 kW | 62.6% | 9.38 | 11.96 | 38% | 2503 W |
| 3.50 kW | 62.7% | 8.20 | 10.53 | 19% | 2195 W |
| **3.00 kW** | 62.9% | 7.02 | 9.08 | **0%** | 1886 W |

**Recommendation: derate toward ~3 kW, or enlarge the array.** Caution: the
0% at 3 kW comes from 16 samples. The full 48-sample test at 3 kW (§3b) gives
**2/48** uncompensated and **1/48** with classical AO — low, but not zero. A
lower power or a larger array is needed for a guaranteed margin.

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

### Peak irradiance is more grid-sensitive than coupling efficiency

The convergence gate shows coupling efficiency stable to <0.02% between N=512
and N=1024 — an aperture-integrated quantity. The damage-ceiling metric is a
**single-pixel peak**, set by one turbulent speckle, and it is much more
sensitive to sampling. The controller benchmark runs at N=256; rescoring the
same 48 test atmospheres at N=512 (n_z fixed, screens Fourier-upsampled so no
new turbulence content is added; `python -m ai.grid_peak_sensitivity`):

| strategy | \|Δpeak\| median | p90 | max | \|Δη\| max | breaches 256 | breaches 512 | flips |
|---|---|---|---|---|---|---|---|
| uncompensated | 0.06 | 0.30 | 0.44 | 0.07 pt | 23/48 | 22/48 | 1 |
| AO closed-loop | 0.12 | 0.39 | 0.70 | 0.06 pt | 22/48 | 24/48 | 2 |
| learned | 0.13 | 0.33 | 0.55 | 0.07 pt | 21/48 | 24/48 | 3 |

(Δpeak in W/cm².) Coupling efficiency barely moves, but individual speckle
peaks shift by typically 0.1 and up to 0.7 W/cm², with a slight upward bias at
the finer grid as sharper speckle is resolved. Peaks that sit within a few
tenths of 10 W/cm² change classification: **1–3 borderline samples per
strategy out of 48**. Every flip in the table is within 0.4 W/cm² of the
ceiling.

**Consequence:** breach counts that differ between strategies by one or two
samples carry no ranking information — at N=512 the 5 kW test order reverses
from learned < AO < uncompensated to uncompensated < AO = learned. The tail
statistics are robust: p95 is 12.53 → 12.85 (learned) vs 15.47 → 15.70 (AO)
W/cm², a gap of 2.94 → 2.85, and mean peak keeps its order. Read every breach
comparison in this document in that light, including the 1/48 vs 2/48
difference at 3 kW.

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

**+18.6% delivered power over closed-loop AO, at a lower mean peak and a much
lower 95th-percentile peak.** The breach counts (21/48 learned, 22/48 AO,
23/48 uncompensated) are *not* evidence of a safety ranking: they differ by
one or two samples, which is inside both the binomial noise and the
grid-resolution sensitivity measured in §2 — at N=512 the order reverses. The
p95 reduction (12.53 vs 15.47 W/cm²) survives that check.
Note the learned controller has *worse* raw coupling efficiency (62.99% vs
64.39%): it is not collecting more light, it is distributing what it collects
far more evenly (mismatch 0.780 vs 0.646). For a series-stringed PV array that
is the quantity that matters.

This is a cleaner result than the pre-bugfix version reported, where the
learned controller showed higher η but a *worse* breach rate (54%) than doing
nothing. With a correct return beacon its tail behaviour is clearly better
than either baseline; its breach count is statistically indistinguishable
from theirs.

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
W) with no loss of tail suppression (p95 12.25 vs 12.53 W/cm²); the breach
count moves by one sample (21 → 20 of 48), which is within noise.** On the
held-out blooming-only split it is actually *better* (3036 W vs 2854 W) —
fewer inputs, less to overfit to.

This is the single most important ablation in the study. **The learned
controller's advantage does not come from being handed atmospheric state that
the classical baseline lacks.** It comes from what it does with the same
wavefront measurement — and the next diagnostic shows how little of that is
actually "live".

### Fixed-input vs changing-input diagnostic: where the gain comes from

A learned controller can beat classical AO by learning **one good static
correction** that helps on average, or by **adapting** to each atmosphere.
Each saved controller was re-evaluated three ways on the same 48 test
atmospheres, with no retraining (`python -m ai.input_freeze_diagnostic`, CPU):

- **static** — every input frozen at its training mean, so the network emits
  *one fixed command* for every atmosphere
- **shape + conj** — live classical conjugation plus that frozen learned term
- **live** — the controller as trained

| WFS-only, test (n=48) | delivered | η | peak mean | peak p95 | mismatch | breaches |
|---|---|---|---|---|---|---|
| uncompensated | 2031 W | 62.77% | 10.64 | 15.13 | 0.647 | 23/48 |
| static | **2485 W** | 65.72% | 10.95 | 15.30 | 0.756 | 26/48 |
| shape + conj | 2488 W | 65.84% | 10.87 | 15.63 | 0.755 | 26/48 |
| live | 2436 W | 62.07% | **9.90** | **12.25** | **0.781** | **20/48** |

| full input, test (n=48) | delivered | η | peak mean | peak p95 | mismatch | breaches |
|---|---|---|---|---|---|---|
| uncompensated | 2031 W | 62.77% | 10.64 | 15.13 | 0.647 | 23/48 |
| static | 2422 W | 63.93% | 10.31 | 14.77 | 0.757 | 22/48 |
| shape + conj | 2425 W | 64.03% | 10.12 | 14.44 | 0.757 | **18/48** |
| live | **2469 W** | 62.99% | **10.05** | **12.53** | **0.780** | 21/48 |

**Static learned beam shaping drives the power-score gain.** A single frozen
command recovers 89% of the live controller's gain over uncompensated for the
full-input model (+391 of +438 W), and *more* than all of it for WFS-only
(+454 W static vs +405 W live). The mismatch improvement (0.647 → 0.757) is
almost entirely static. That is a beam-*design* improvement over the m=6
flat-top, and in principle it needs no network at runtime — a fixed DM offset
or phase plate would deliver it.

**Live adaptation suppresses the hot tail.** Going from the frozen command to
the live controller cuts the 95th-percentile peak from **15.30 → 12.25
W/cm²** (WFS-only) and **14.77 → 12.53** (full input), and lowers mean peak in
both. For WFS-only it also cuts breaches **26/48 → 20/48**, and costs ~49 W
of delivered power to do so. Static shaping *on its own* is slightly less safe
than doing nothing (26/48 vs 23/48).

Two cautions. First, **breach counts at n=48 are noisy**: the binomial
standard error is about ±3.4 counts, so differences of 3–6 are roughly 1–2σ.
For the full-input model the counts are not even monotone — shape + conj has
the fewest (18/48). The p95 reduction is the robust result: it is large and
appears consistently in both models. Second, live classical conjugation adds
essentially nothing on top of the static shape (+3 W), consistent with the
~1% classical AO gain seen throughout.

**What this changes about the headline.** The "+18.6% over AO" result is real,
but most of it would survive with the network replaced by a constant. The
honest decomposition is: *learned static shaping* buys the power; *live
learned adaptation* buys tail safety. A fielded system could take the first
half as a fixed optic and spend its runtime budget only on the second.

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

## 3b. Reduced-power test (3 kW)

Datasets regenerated and controller retrained at **P_tx = 3000 W** with the
corrected beacon, `λ_area=300, λ_peak=400, peak_margin=0.78`, seed 0.

| test (n=48) | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| uncompensated | 63.35% | 1236 W | 6.47 | 9.56 | 0.651 | 4.2% (2/48) |
| AO closed-loop | 64.34% | 1256 W | 6.22 | 9.11 | 0.650 | 2.1% (1/48) |
| learned | **71.32%** | **1667 W** | 9.35 | 12.37 | **0.779** | 29.2% (14/48) |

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

### What the 3 kW test shows — read this before quoting it

This is a **reduced-power test, not a demonstration of compliance**: every
in-distribution strategy still breaches the ceiling on at least one test
atmosphere.

**Derating helps a great deal, without any control.** Uncompensated breach
falls from 48% at 5 kW to **4.2% (2/48)** at 3 kW, and classical AO lowers
that to **2.1% (1/48)**. On the turbulence-free `bloom_only` split every strategy is at **0%
breach**, and there the learned controller delivers **1887 W vs 1390 W** for
classical AO — **+35.8% with no ceiling violations at all.** That is the one
genuinely clean 0%-breach headline in this study, and it is restricted to the
no-turbulence regime.

**On the full test split the learned controller spends the derate margin.** It
buys +32.7% delivered power (1667 W vs 1256 W) by pushing peak from 6.2 to
9.4 W/cm², taking breaches from **1/48 to 14/48**. It is doing what it was asked to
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

**Conclusion: at 3 kW you can have a low breach rate or the AI gain, not
both.** The safest configuration tested is classical AO at 1/48 breaches and
~1256 W — still not zero. If the learned controller's +33% is wanted at a
comparably low breach rate, the fix is more receiver area or a lower power
still — not a better loss function.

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

**Breach counts are borderline-sensitive.** The ceiling test is a threshold
on a single-pixel peak. Grid resolution alone moves 1–3 of 48 samples across
it (§2), so the benchmark's breach rates carry roughly ±2 samples of sampling
uncertainty on top of binomial noise. Coupling efficiency, delivered power and
p95 peak are not affected at a level that changes any conclusion.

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

# 3 kW reduced-power test
python -m ai.controller --generate --train --evaluate --power 3000 \
       --ds-tag _3kw --lambda-ceiling 300 --lambda-peak 400 \
       --peak-margin 0.78 --tag safe_3kw_topk --seed 0

python -m ai.export_case --split test --tag safe
python make_figures.py
blender --background --python blender/render_scene.py -- --split test
```

The trained weights (`data/controller_safe*.pt`, ~340 KB each) **are
committed**, so the AI results can be replayed with `--evaluate` alone — no
retraining. On a fresh clone the evaluation datasets are not present (they
are gitignored); `--evaluate` regenerates any missing split automatically, at
the power and dataset suffix recorded in the checkpoint, using the same fixed
seeds as the published runs:

```bash
python -m ai.controller --evaluate --tag safe            # 5 kW
python -m ai.controller --evaluate --tag safe_wfs_only   # fair-input ablation
python -m ai.controller --evaluate --tag safe_3kw_topk   # 3 kW, no flags needed
python -m ai.input_freeze_diagnostic                     # fixed vs live inputs
python -m ai.grid_peak_sensitivity                       # 256 vs 512 peak shifts
```

A replay writes `docs/module2_replay_<tag>.json` and never overwrites the
archived `module2_results_<tag>.json`, which holds the 40-epoch training
history. The two diagnostics behave the same way: `ai.input_freeze_diagnostic`
and `ai.grid_peak_sensitivity` write `*_replay.json` (gitignored) and only
replace their committed archive JSON when given `--overwrite-archive`. On a
machine without CUDA, `latency_gpu` is recorded as unavailable rather than
filled with a second CPU timing.

Cached datasets are checked before reuse: the stored power label and the
measured transmit power must both match the request, and the sample count,
seed and turbulence flag must match the split definition. A mismatch is
rejected rather than silently regenerated over. Files that predate a field
are accepted with an explicit warning; a missing turbulence flag is inferred
from the phase screens, which are exact zeros when turbulence is off. Generated `.npy` / `.npz` arrays are
not committed; their `.json` provenance sidecars are, so the exact
configuration behind every figure is in the repository.

Training is seeded (`--seed 0`) but not bit-reproducible: cuDNN kernel
selection is nondeterministic, so expect small run-to-run variation in the
third significant figure.
