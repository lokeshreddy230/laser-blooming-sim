# laser-blooming-sim

Open-source research simulation of **ground-to-UAV optical power beaming** at 2 km
range, studying convective thermal blooming and Kolmogorov turbulence, and training
an adaptive-optics controller to maximise power coupled into the UAV's photovoltaic
receiver.

## System under study

| Parameter | Value |
|---|---|
| Transmit power | 5 kW CW |
| Wavelength | 1064 nm (Yb-fiber source) |
| Range | 2000 m, horizontal, ground-to-UAV |
| Receiver | 30 cm circular PV array (707 cm^2), +/-15 deg acceptance half-angle |
| Beacon | 1550 nm co-located at receiver centre, ground Shack-Hartmann WFS |
| Peak irradiance ceiling | **10 W/cm^2** (hard constraint) |
| Target average irradiance | 3-5 W/cm^2 across the aperture |
| Deformable mirror | 32 actuators, driven as Zernike modes |

## The objective is NOT "maximise peak irradiance"

This is the single most important thing about this project and it drives every
design decision in `/sim/metrics.py` and `/ai/controller.py`.

The system maximises **coupling efficiency** `eta = P_captured / P_tx`, the fraction
of transmitted power landing inside the 30 cm aperture, **subject to**:

1. a hard ceiling of 10 W/cm^2 peak irradiance anywhere in the receiver plane
   (above this, CPV cells risk thermal runaway and delamination), and
2. a **uniformity** penalty, because series-connected PV strings are current-limited
   by their least-illuminated cell -- a hot spot does not just waste power, it
   throttles the whole string.

A diffraction-limited focus is a *failure mode* here, not a goal. From a 30 cm
director at 2 km the diffraction-limited spot is ~6.8 mm, roughly 35 kW/cm^2 --
about 3500x over the ceiling. The beam must be deliberately expanded to fill the
receiver. Working back from the ceiling, a Gaussian with w = 17.8 cm at the
receiver sits exactly at 10 W/cm^2 peak and captures 75.7% of 5 kW, giving
5.3 W/cm^2 average. That leaves no headroom for blooming-induced hot spots, which
is why a super-Gaussian (flat-top) transmit profile is supported and preferred.

## Non-negotiable ground rule

**The physics is real; Blender is only a renderer.**

Every number shown comes from `/sim`, which solves the paraxial wave equation by
split-step Fourier propagation with a physically-derived blooming source term.
`/blender` reads `.npy` arrays produced by `/sim` and does nothing but display them.
No artistic beam glow, no hand-tuned "looks right" distortion. If a quantity was not
computed, it is not shown.

## Layout

```
laser-blooming-sim/
  CLAUDE.md
  sim/                 physics (NumPy/SciPy only, no ML)
    constants.py       physical constants, air properties, absorption model
    grid.py            transverse grid, apodisation, sampling checks
    source.py          Gaussian / super-Gaussian transmit field, focus solver
    turbulence.py      von Karman phase screens (+ subharmonics)
    blooming.py        steady-state convective thermal blooming source term
    propagation.py     split-step Fourier engine; CLI entry point
    metrics.py         coupling efficiency, peak irradiance, uniformity, centroid
    validate.py        energy / analytic Gaussian / convergence checks
  ai/                  controller (PyTorch)
    zernike.py         Zernike basis + 32-actuator DM model
    baseline.py        conventional AO: phase conjugation + leaky integrator
    dataset.py         training-set generation by calling /sim
    controller.py      network, training, evaluation, latency benchmark
  blender/
    render_scene.py    bpy scene builder, headless --render-anim
  data/                .npy field/intensity cubes + .json provenance sidecars
  figures/             matplotlib output
  docs/                technical brief
```

## Conventions

- Arrays are indexed `[iy, ix]`; `x` is the **crosswind** axis, wind blows toward `+x`.
- Fields are complex128 scalar (paraxial, linearly polarised, monochromatic).
- `|U|^2` is irradiance in **W/m^2**; report receiver-plane values in **W/cm^2**.
- Lengths in metres, power in watts, temperature in kelvin.
- Every `.npy` gets a `.json` sidecar recording the full config that produced it.
  Never ship an array without its provenance.

## Validation gates

No module is "done" until these pass, and `validate.py` must run them all:

1. **Vacuum energy conservation** to <1e-10 relative (Parseval, apodisation off).
2. **Gaussian diffraction** matches `w(z) = w0*sqrt(1+(z/zR)^2)` to <1%.
3. **Grid and step convergence**: coupling efficiency stable to a stated tolerance
   as `N` and `n_z` double.
4. **Blooming signature**: the receiver-plane spot is crescent-shaped and its
   centroid shifts **into** the wind (toward `-x`). This is the published
   qualitative signature; if it does not appear, the model is wrong.

## Honesty requirements for the brief

`docs/technical_brief.md` must state plainly:

- which numbers are first-principles and which are parametrised fits;
- the **absorption coefficient's provenance and uncertainty** -- it scales the
  entire blooming magnitude linearly, published values at 1064 nm for humid air
  span roughly 0.02-0.2 km^-1, and this is the first number a reviewer will attack;
- that the AI controller is benchmarked against **conventional phase conjugation**,
  not against "no correction";
- inference latency per frame, and the control-loop bandwidth it implies;
- held-out test conditions the model never saw in training;
- what is NOT modelled: aerosol scattering/heating detail, full Navier-Stokes
  hydrodynamics, kinetic cooling, platform jitter, PV cell electrical response,
  beacon anisoplanatism, and eye-safety hazard zones.
