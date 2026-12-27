# Where this study sits against the state of the art

**Scope note.** Internal figures reflect the post-bugfix results (return-beacon
layer ordering corrected after independent review). Every external claim below
was checked against public sources in December 2026 and the sources are listed at the end. Where reporting is
company-sourced or lacks independent technical verification, that is stated.
Figures that were *not* confirmed are marked as such rather than quoted.

---

## 1. Field and hardware benchmarks

### DARPA POWER / PRAD — the distance record (May 2025)

DARPA's Persistent Optical Wireless Energy Relay programme, via the Power
Receiver Array Demo, delivered **more than 800 W over 8.6 km** in a 30-second
transmission at White Sands Missile Range. The previous reported record was
230 W at 1.7 km. End-to-end optical-in to electrical-out efficiency exceeded
**20% at shorter ranges** (efficiency was not the objective of the record
attempt). The receiver uses a compact entrance aperture and a parabolic mirror
that scatters light onto an array of PV cells. Both emitter and receiver were
ground-based.

> **Against this work.** PRAD is a real beam through real air with real
> photovoltaics. This study is a simulation at 2 km with no hardware. PRAD's
> 800 W over 8.6 km is a *delivered electrical* figure; our ~1.2–2.5 kW
> "delivered" numbers are an optical proxy derated by a first-order string
> model, and are not electrical measurements. The two are not comparable as
> stated, and should never be placed in the same column.

### PowerLight Technologies PTROL-UAS — kilowatt-class to a flying UAV (April 2026)

Kraus Hamdani Aerospace and PowerLight demonstrated power beaming to a
**K1000ULE at up to 5,000 ft** at Shaw AFB, hosted by the AFCENT Battle Lab,
delivering **close to 1 kW**. The airborne receiver weighs roughly **six
pounds** and uses laser power converters feeding the onboard batteries; the
ground transmitter uses high-precision optical tracking on a cooperative
target. Coverage is largely company-sourced; flight-duration figures and
independent technical verification were not found.

> **Against this work.** This is the closest real analogue to our scenario —
> cooperative ground-to-UAV, kilowatt class, tracked optically. Two things it
> exposes. First, our 30 cm / 707 cm² receiver is far larger than a 6 lb
> airborne unit; a realistic flight-weight receiver would be smaller, which
> makes our irradiance ceiling problem *harder*, not easier. Second, PTROL-UAS
> works at ~1.5 km slant range with no adaptive optics reported at all —
> consistent with our own finding that at these powers turbulence and blooming
> are manageable without AO, and that AO buys ~1% efficiency.

### NRL dual-use power-beaming / counter-UAS laser (17 June 2026)

NRL, with Boeing and the Army's DEVCOM Ground Vehicle Systems Center,
field-tested a **trailer-mounted laser** (an already-fielded USMC system) that
beamed power across an airfield to receivers paired with high-efficiency solar
cells and mobile vehicle power generation, then **transitioned without delay
to engage a simulated aerial target**. Unlike the desert record attempts, this
ran in **wind, snow and real atmospheric interference**, which NRL framed as
the data needed to move toward operational use.

> **Against this work.** Directly relevant for two reasons. (1) It is the only
> benchmark here that tests *adverse* atmosphere, which is exactly where our
> OOD split says everything fails — our 88–100% ceiling breach at Cn² ≥ 5e-15
> with 0.8–2 m/s wind is the regime NRL is actually instrumenting. (2) It is
> explicitly **dual-use**: the same aperture that beams power is a
> counter-UAS weapon. That is a programmatic fact about this field, and worth
> stating plainly in any proposal, because the hardware is shared even when
> the application is not.

---

## 2. Academic literature

**Physics-informed and self-supervised wavefront sensing (2026).** Recent work
embeds a differentiable forward optical model inside a U-Net to map intensity
to Zernike coefficients without paired training data, and uses physics-driven
self-supervision for non-modulated pyramid wavefront sensing.

> **Against this work.** Our differentiable split-step propagator with
> end-to-end gradient training is the same family of idea and is the strongest
> methodological element here. The difference is direction: those papers use
> the physics model to *sense* a wavefront; we use it to *optimise a control
> objective* that is not Strehl. We did not implement a learned sensor — ours
> is a classical slope reconstructor.

**Predictive / open-loop neural wavefront control.** ConvLSTM-UNet with a
physics-consistent spectral loss targets AO loop delay in free-space optical
links; HAG-Net applies a hybrid attention graph network to spatiotemporal
prediction; EfficientNetV2-S backbones are proposed for low-latency WFS-less
AO. A well-known 2020 LSTM study predicts open-loop slopes one frame ahead in
a simulated 150 Hz system (19.9–40.0 nm RMS residual for two-frame latency).

> **Against this work, and this is the clearest gap.** The entire published
> value of neural AO is **temporal prediction** — anticipating the atmosphere
> one or two frames ahead to defeat loop delay. **Our controller does none of
> that.** Every result in this repository is a single frozen atmosphere with
> no time axis, so our 152 µs latency figure, while real, is answering a
> question nobody in the field is struggling with. Inference speed was never
> the bottleneck; prediction horizon is. A fair reviewer will raise this first.

**SPIE Optical Power Delivery II (Proc. SPIE 13889, 20–21 Jan 2026, San
Francisco; ed. B. Jalali).** Sessions include space-based OWPT architectures,
laser-driven optical harvesting, and limiting efficiencies of photovoltaic
laser converters under laser illumination. The 2025 volume included work from
Fraunhofer ISE on a single photonic power converter serving as receiver for
both power and data.

> **Against this work.** Our PV model is the weakest link relative to this
> community. We use an 8×8 tiling with a per-string minimum-current rule and
> no I–V curve, no bypass diodes, no temperature coefficient. The OWPT
> literature models converter efficiency limits properly. Our 10 W/cm² ceiling
> and 3–5 W/cm² target are plausible CPV numbers but are *assumptions*, not
> derived from a cell datasheet.

---

## 3. Project scorecard

Scored against what a competent reviewer in this field would expect, not
against a beginner's project.

| # | Dimension | Score | Justification |
|---|---|---|---|
| a | **Physics & numerical validation** | **8 / 10** | Six gates pass: energy 6.7e-15, analytic Gaussian 3.6e-14 %, grid/step convergence 0.02 %/0.001 %, upwind centroid, r0 recovery 19.9 %. An independent PyTorch engine agrees with the NumPy reference to 0.0022 %. Two genuine bugs were caught *by the gates* (von Kármán PSD off by (2π)^(5/3) = 21.4× in variance; 1.095 rad of uncalibrated beacon curvature). **Held back by:** no cross-check against an established wave-optics code (WaveTrain, ATMOSPHERE, HCIPy); α_abs is a parametrised fit, not HITRAN; no experimental data anywhere; no temporal dimension. |
| b | **AI architecture & inference speed** | **6 / 10** | Training end-to-end through a differentiable propagator is the right approach and is better than regressing onto offline-optimiser labels. The residual-on-classical design is a good honesty device: if the network learned nothing, the architecture would show it. 152 µs CPU / 6.6 kHz is comfortable. A WFS-only ablation shows the gain does not depend on privileged atmospheric inputs. **Held back by:** a fixed-input diagnostic shows most of the delivered-power gain is a *static* learned beam shape that a constant command reproduces — live adaptation contributes tail-peak suppression, not power; the architecture is an unremarkable 83 k-parameter MLP; **no temporal prediction at all**, which is the entire point of neural AO in the literature; one model per power level; no RL, no recurrence, no uncertainty estimate. |
| c | **Engineering honesty & systems insight** | **9 / 10** | The study repeatedly contradicts its own premise and says so: blooming turns out not to be the binding constraint; the link cannot meet its own ceiling at 5 kW; the first controller's +33 % headline was an artefact of a weak penalty and is published as a negative result with the ablation; the beacon aperture requirement was discovered, not assumed; three failed attempts to constrain the 3 kW controller are reported with the structural reason they failed. **Held back by:** several of these should have surfaced in design review rather than after a training run. |
| d | **Data-driven visualization & provenance** | **8 / 10** | Every `.npy` ships a `.json` sidecar with the full config. `/blender` computes no physics and reads only `/sim` output; the axis scale factors are printed in the render; there is no artistic glow. Exported cases are replayed through the *validated* NumPy engine, not the torch mirror. **Held back by:** no CI, no automated check that committed figures match current data, binaries excluded from the repo so figures cannot be regenerated byte-identically without a full re-run. |
| e | **Hardware / field readiness** | **1 / 10** | No optical bench, no deformable mirror, no wavefront sensor, no PV cell, no measurement of any kind. The only hardware claim in the repository is the beacon-aperture requirement, which is itself a simulation result. This is an honest 1, not a modest 3. |

### Overall, by purpose

| Purpose | Score | Reasoning |
|---|---|---|
| **TRL 2–3 grant / incubator proposal** | **7.5 / 10** | Strong for its stated maturity. The validation discipline and the willingness to publish findings that undercut the pitch are exactly what a technical reviewer wants, and the derate and beacon findings are actionable engineering output. Loses points because the AI contribution is thin relative to published work: after the beacon fix the learned controller does beat classical AO on the test split, but most of that gain is a static learned beam shape rather than live adaptation, which weakens the case for a runtime neural controller specifically. |
| **Peer-reviewed paper** | **4.5 / 10** | Not publishable as-is. No novel method (differentiable-physics AO training is established), no experimental validation, no comparison against a reference wave-optics code, and no temporal prediction — which is where the field is. The negative results are interesting but a venue would want them attached to a new method or real data. |
| **Technical portfolio project** | **9 / 10** | Excellent. It demonstrates wave-optics competence, a real validation culture, differentiable-physics ML, clean provenance, and — rarest of all — the discipline to find and publish its own failure modes instead of a flattering number. |

### What separates this from TRL 4

TRL 4 is **component validation in a laboratory environment**. Concretely, the
following do not exist here and would be required:

1. **A tabletop optical bench**: real source, real deformable mirror, real
   Shack-Hartmann, over a folded path with a hot-air or rotating-phase-plate
   turbulence generator.
2. **Measured versus predicted**: Strehl and aperture-coupling efficiency
   measured on that bench and compared against this simulation's prediction
   for the same conditions. Until a prediction is falsified or confirmed
   against hardware, every number here is a model output.
3. **A real closed loop with real latency**: end-to-end measured loop delay
   (sensor integration → readout → reconstruction → DM settle), which is the
   quantity that decides whether temporal prediction is needed. Our 152 µs is
   one small term in that budget.
4. **A PV cell under genuinely non-uniform illumination**, with measured I–V
   and the actual damage threshold — replacing the assumed 10 W/cm² ceiling
   and the first-order string-mismatch model.
5. **Absorption measured, not fitted**: a transmissometer reading on the real
   path, or at minimum a HITRAN line-by-line calculation, to replace the
   parametrised α_abs that scales the entire blooming result linearly.

Items 2 and 5 are the cheapest and would move the credibility of this work
more than any additional modelling.

---

## Sources

- [DARPA's wireless laser power relay sets new distance record — New Atlas](https://newatlas.com/military/darpa-sets-new-records-sending-power-without-wires/)
- [DARPA program sets distance record for power beaming — CHIPS, DON CIO](https://www.doncio.navy.mil/chips/ArticleDetails.aspx?ID=19272)
- [DARPA Sends Energy Wirelessly Over 8.6 Kilometers — IFLScience](https://www.iflscience.com/darpa-sends-energy-wirelessly-over-86-kilometers-setting-a-new-world-record-79631)
- [NRL Scientists Recognized by DARPA for Record-Breaking Optical Power Beaming Demonstration — U.S. NRL](https://www.nrl.navy.mil/Media/News/Article/4235820/naval-research-laboratory-scientists-recognized-by-darpa-for-record-breaking-op/)
- [Kraus Hamdani Aerospace Demonstrates Wireless Power Beaming to K1000ULE at Shaw AFB — DroneLife](https://dronelife.com/2026/04/22/kraus-hamdani-aerospace-demonstrates-wireless-power-beaming-to-k1000ule-at-shaw-afb/)
- [PowerLight Technologies Unveils Laser Power Beaming System for DoD UAS — PowerLight](https://powerlighttech.com/press-release-laser-power-beaming-uas/)
- [K1000ULE UAS Maintains Continuous ISR Coverage Using Ground-to-Air Laser Power Link — sUAS News](https://www.suasnews.com/2026/04/k1000ule-uas-maintains-continuous-isr-coverage-using-ground-to-air-laser-power-link/)
- [NRL Demonstrates Dual-Use Laser System for Power Beaming and Counter-UAS Operations — U.S. NRL](https://www.nrl.navy.mil/Media/News/Article/4518270/nrl-demonstrates-dual-use-laser-system-for-power-beaming-and-counter-uas-operat/)
- [U.S. NRL demonstrates dual-use laser system — Defence Industry Europe](https://defence-industry.eu/u-s-naval-research-laboratory-demonstrates-dual-use-laser-system-for-remote-power-beaming-and-counter-uas-missions-in-field-conditions/)
- [Physics-informed deep learning for accurate and efficient wavefront sensing in adaptive optics](https://www.researchgate.net/publication/398167921_Physics-informed_deep_learning_for_accurate_and_efficient_wavefront_sensing_in_adaptive_optics)
- [Physics-driven self-supervised learning for non-modulated pyramid wavefront sensing — PubMed](https://pubmed.ncbi.nlm.nih.gov/42066150/)
- [Physics-Regularized ConvLSTM-UNet for Real-Time Wavefront Prediction in Free-Space Optical Communication — SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6269365)
- [Hybrid attention graph neural network for dynamic spatiotemporal wavefront prediction — ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0030399225003184)
- [Wavefront prediction using artificial neural networks for open-loop Adaptive Optics — arXiv](https://arxiv.org/pdf/2005.14078)
- [Wavefront Prediction for Adaptive Optics Without Wavefront Sensing Based on EfficientNetV2-S — Photonics](https://doi.org/10.3390/photonics13020144)
- [SPIE Optical Power Delivery II proceedings front matter (Proc. SPIE 13889)](https://www.proceedings.com/content/085/085251webtoc.pdf)
- [Design and characterization of multijunction photovoltaic devices for optical wireless power transmission — SPIE Digital Library](https://remotesensing.spiedigitallibrary.org/conference-proceedings-of-spie/12881/1288108/Design-and-characterization-of-multijunction-photovoltaic-devices-for-optical-wireless/10.1117/12.3003183.full)
