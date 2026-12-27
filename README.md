# laser-blooming-sim

### Atmospheric compensation for ground-to-UAV optical power beaming at 2 km

![status](https://img.shields.io/badge/maturity-TRL%202--3-blue)
![physics](https://img.shields.io/badge/validation-6%2F6%20gates%20pass-brightgreen)
![engine](https://img.shields.io/badge/engine-split--step%20Fourier-lightgrey)
![ml](https://img.shields.io/badge/PyTorch-differentiable%20physics-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-green)

A physics-first wave-optics study of **thermal blooming and Kolmogorov
turbulence** on a 5 kW, 1064 nm beam delivering power to a 30 cm photovoltaic
array on a UAV 2 km away — and of whether a learned adaptive-optics controller
beats a conventional one.

![hero](figures/blender_hero_annotated.png)

> **Ground rule, enforced throughout:** the physics is real; Blender is only a
> renderer. Every luminous element above is a direct texture mapping of a
> simulated irradiance `.npy` array produced by `/sim`. No artistic glow, no
> hand-tuned distortion. The axis scale factors are printed in the frame.

---

## Headline findings

**1 · Thermal blooming is not the binding constraint — turbulence is.**
At 5 kW with a deliberately expanded beam, blooming costs **0.81 percentage
points** of coupling efficiency and actually *lowers* peak irradiance
(8.82 → 8.26 W/cm²) by spreading the beam. Turbulence alone drives peak to
**13.28 W/cm²**, breaching the PV damage ceiling. Distortion number
**N_D = 0.53** — the weak-blooming regime. *A project premised on blooming
compensation at these parameters would be solving the wrong problem.*

**2 · A flat-top transmit profile is the biggest single lever, and it is free.**
Super-Gaussian order *m*=6 versus a Gaussian: efficiency **56.2% → 62.0%**,
string-mismatch 0.438 → 0.560, peak 12.73 → 10.68 W/cm². That beats what
adaptive optics delivers, and costs nothing per engagement.

**3 · The cooperative beacon must be an extended ~18 cm emitter — a hardware
requirement, not a modelling detail.** A point-like beacon samples a narrow
pencil of air at the UAV end while the beam samples a wide column (the cone
effect), and scintillates into branch points over 2 km:

| beacon w₀ | 5 mm | 20 mm | 50 mm | **90 mm** | 150 mm |
|---|---|---|---|---|---|
| correlation with true aberration | −0.09 | −0.08 | 0.07 | **0.94** | 0.92 |
| regression slope | −0.08 | −0.02 | 0.00 | **0.94** | 1.85 |

**Classical phase conjugation is worthless below ~90 mm beacon waist.**

**4 · The link cannot meet its own damage ceiling at 5 kW, and derating forces
a trade.** Uncompensated, **48% of atmospheres breach 10 W/cm² before any
control is applied**. Derating to 3 kW cuts that to **4%** — but the learned
controller then spends the recovered margin, taking +32% delivered power at
29% breach. **At 3 kW you can have compliance or the AI gain, not both.**

---

## Receiver plane: the three-way comparison

![receiver planes](figures/receiver_planes_test.png)

Same atmosphere, three controllers. The learned controller is the **only one
under the ceiling** (9.64 vs 11.02 and 11.37 W/cm²) *and* has the best
uniformity — because it trades peak for fill, which is what the objective
rewards and what the PV array needs.

---

## Benchmark

![benchmarks](figures/benchmarks_safe.png)

### 5 kW — test split (n = 48)

| strategy | η | delivered | peak mean | peak p95 | mismatch | breach |
|---|---|---|---|---|---|---|
| uncompensated | 62.77% | 2031 W | 10.64 | 15.13 | 0.647 | 48% |
| AO closed-loop | 64.30% | 2067 W | 10.64 | 16.18 | 0.642 | 48% |
| **learned** | **64.83%** | **2498 W** | 10.66 | **13.64** | **0.768** | 54% |

**+21% over a deliberately strong classical baseline**, at the same mean peak
and a *lower* 95th percentile. The gain comes from uniformity, not from
concentrating power.

### 3 kW — the compliant operating point

| split | strategy | η | delivered | breach |
|---|---|---|---|---|
| test | uncompensated | 63.35% | 1236 W | **4%** |
| test | AO closed-loop | 64.25% | 1247 W | **4%** |
| test | learned | 71.29% | 1653 W | 29% |
| bloom_only | AO closed-loop | 65.42% | 1390 W | **0%** |
| bloom_only | **learned** | **70.75%** | **1893 W** | **0%** |

The one clean 0%-breach headline: **+36% over classical AO with zero ceiling
violations** — in the turbulence-free regime.

### Out of distribution, everything fails

At Cn² 5e-15–2e-14 with 0.8–2 m/s wind, **88–100% of samples breach for every
strategy**, and classical closed-loop AO is actively harmful (peak 39.4 W/cm²,
mismatch 0.285, no more power than doing nothing).

### Inference latency

**186 µs mean / 427 µs p99 on CPU → 5.3 kHz ceiling** (83,488 parameters).
GPU is *slower* at 429 µs: a 32-output MLP is kernel-launch-bound, not
compute-bound. This is the **network forward pass only** — a real loop budget
is dominated by WFS readout, reconstruction and DM settling.

---

## Validation

| Gate | Result | Tolerance |
|---|---|---|
| Vacuum energy conservation (Parseval) | 6.7×10⁻¹⁵ | < 10⁻¹⁰ |
| Gaussian diffraction vs analytic `w(z)` | 3.6×10⁻¹⁴ % | < 1 % |
| Grid convergence, N: 512→1024 | 0.020 % | < 2 % |
| Step convergence, n_z: 100→200 | 0.0011 % | < 2 % |
| Blooming centroid shift | −2.96 mm, **upwind** | must be < 0 |
| Turbulence r₀ recovery | 19.9 % | < 25 % |
| Torch engine vs NumPy reference | 0.0022 % | < 1 % |

**Two real bugs were caught by these gates**, which is the point of having
them: the von Kármán PSD coefficient was being applied in angular wavenumber
when it belongs to cyclic frequency (every screen **21.4× too weak**), and the
finite-range beacon contributed **1.095 rad of uncalibrated defocus** that
would have defocused the uplink.

---

## A negative result, published

The first controller showed **+33% delivered power** — while breaching the
damage ceiling on **100% of test samples**. The ceiling penalty was too weak
to bind, so the network bought power by cooking the receiver.

| λ_area | λ_peak | delivered | peak | breach |
|---|---|---|---|---|
| 3 | 0 | 2745 W | 14.93 | **100%** |
| 300 | 0 | 2694 W | 12.56 | 96% |
| 300 | 60 | 2498 W | 10.66 | 54% |

An area-averaged overshoot term does not bind — one hot speckle barely moves
an area mean. The failed models and their results are kept in the repository.
Details in [`docs/technical_brief.md`](docs/technical_brief.md).

---

## Documentation

- **[`docs/technical_brief.md`](docs/technical_brief.md)** — full engineering
  brief: findings, all gates, benchmark tables at both operating points, the
  objective-weighting ablation, and every honesty disclosure (α_abs fit
  uncertainty ≈ ×2, first-order PV string model, modal-DM idealisation,
  deliberately optimistic AO baseline, unmodelled physics).
- **[`docs/literature_comparison.md`](docs/literature_comparison.md)** —
  honest comparison against DARPA PRAD (800 W / 8.6 km, 2025), PowerLight
  PTROL-UAS (~1 kW to a K1000ULE, 2026), NRL's dual-use beaming/C-UAS laser
  (2026) and the neural-AO literature, plus a scorecard and what separates
  this from TRL 4.
- **[`CLAUDE.md`](CLAUDE.md)** — architecture and the ground rules the code is
  held to.

---

## Layout

```
sim/      physics, NumPy/SciPy only, no ML      ai/        PyTorch controller
  constants.py   air properties, absorption       zernike.py      Noll basis + 32-actuator DM
  grid.py        grid, apodisation, sampling      physics_torch.py differentiable propagator
  source.py      super-Gaussian + focus solver    baseline.py     beacon phase conjugation
  turbulence.py  von Karman screens               dataset.py      conditions + WFS measurements
  blooming.py    convective source term           controller.py   MLP, training, evaluation
  propagation.py split-step Fourier engine        export_case.py  representative-case export
  metrics.py     coupling, uniformity, ceiling
  validate.py    the six gates                  blender/   render_scene.py (reads .npy only)
```

`/sim` never imports `/ai`, so the physics stays validatable in isolation.
`/blender` computes nothing.

---

## Reproduction

```bash
pip install -r requirements.txt
```

```bash
# 1. Validation gates (~3 min) and the torch/NumPy cross-check
python -m sim.validate
python -m ai.physics_torch

# 2. 5 kW: datasets (~5 min), training (~11 min), evaluation (~6 min)
python -m ai.controller --generate --train --evaluate \
       --lambda-ceiling 300 --lambda-peak 60 --tag safe

# 3. 3 kW compliant operating point
python -m ai.controller --generate --train --evaluate --power 3000 \
       --ds-tag _3kw --lambda-ceiling 300 --lambda-peak 400 \
       --peak-margin 0.78 --tag safe_3kw_topk

# 4. Export the representative case through the VALIDATED NumPy engine
python -m ai.export_case --split test --tag safe

# 5. Figures
python make_figures.py

# 6. Headless Blender (hero still + MP4 sweep)
blender --background --python blender/render_scene.py -- --split test
```

Generated `.npy` / `.npz` / `.pt` artefacts are gitignored; the `.json`
provenance sidecars are committed, so the exact configuration behind every
figure is in the repository even though the arrays are not.

Produced on an RTX 4050 Laptop (6 GB), i7-13650HX, 16 GB RAM, Blender 5.2.1
LTS with Cycles/OptiX.

---

## Honest limitations

This is **TRL 2–3**: a validated simulation, not hardware. There is no optical
bench, no deformable mirror, no wavefront sensor and no PV cell anywhere in
this work. The absorption coefficient is a parametrised fit that scales the
entire blooming result linearly. The controller has **no temporal prediction**,
which is where the published neural-AO literature actually competes. Every
result is a single frozen atmosphere with no time axis.

See [`docs/literature_comparison.md`](docs/literature_comparison.md) for the
full scorecard and the five concrete steps to TRL 4.

## License

MIT — see [`LICENSE`](LICENSE).
