"""Split-step Fourier propagation of a paraxial beam through humid air.

Symmetric (Strang) splitting, one slab at a time:

    half vacuum diffraction  ->  phase screens  ->  extinction  ->  half diffraction

Evaluating the blooming source term on the mid-slab irradiance (i.e. after the
first half-diffraction) makes the scheme second-order accurate in dz rather
than first-order.

Carrier convention: the field `u` is the slowly varying envelope of
U = u * exp(i k z), so the vacuum transfer function is

    H(dz) = exp(-i * k_perp^2 * dz / (2k))

CLI
---
    python -m sim.propagation --case compensated --save
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from .blooming import blooming_phase, diagnostics as bloom_diagnostics, \
    distortion_number
from .constants import Atmosphere
from .grid import Grid
from .metrics import ReceiverSpec, receiver_metrics, summarise
from .source import make_transmit_field, solve_focus_for_spot, \
    gaussian_width_after_lens
from .turbulence import phase_screen, screen_r0

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BeamConfig:
    wavelength: float = 1064e-9
    power: float = 5000.0               # W, 5 kW CW
    w0: float = 0.10                    # m, 1/e^2 amplitude radius at director
    sg_order: int = 2                   # 2 = Gaussian; higher = flat-top
    tx_aperture: float = 0.30           # m, director clear aperture
    target_spot_w: float | None = 0.178  # m at receiver; None = use focal_length
    focal_length: float = np.inf


@dataclass
class SimConfig:
    grid_n: int = 512
    grid_size: float = 1.2              # m
    range_m: float = 2000.0
    n_z: int = 100
    n_screens: int = 20

    beam: BeamConfig = field(default_factory=BeamConfig)
    atmosphere: Atmosphere = field(default_factory=Atmosphere)
    receiver: ReceiverSpec = field(default_factory=ReceiverSpec)

    enable_blooming: bool = True
    enable_turbulence: bool = True
    enable_extinction: bool = True
    apodize: bool = True

    effective_wind: float | None = None  # None -> atmosphere.wind_speed
    seed: int = 1234
    n_slices: int = 64                   # intensity planes recorded for Blender

    def to_dict(self) -> dict:
        d = asdict(self)
        d["atmosphere_derived"] = self.atmosphere.summary(
            self.beam.wavelength, self.range_m)
        return d


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def propagate(config: SimConfig,
              correction_phase: np.ndarray | None = None,
              record_slices: bool = True,
              verbose: bool = False,
              external_screens: tuple[np.ndarray, list[int]] | None = None
              ) -> dict:
    """Propagate the transmit field to the receiver plane.

    `correction_phase` is a pre-compensation phase (radians) applied at the
    transmit aperture -- this is where both the conventional AO baseline and
    the learned controller inject their correction.

    `external_screens` supplies a (screens, step_indices) pair instead of
    generating turbulence from `config.seed`. This lets /ai replay the exact
    atmospheric realisation a controller was evaluated on through the
    VALIDATED NumPy engine, so the arrays handed to /blender come from the
    reference implementation rather than the torch mirror.
    """
    t_start = time.perf_counter()

    grid = Grid(n=config.grid_n, size=config.grid_size)
    beam = config.beam
    atm = config.atmosphere
    k = 2.0 * np.pi / beam.wavelength
    dz = config.range_m / config.n_z

    # -- transmit field --------------------------------------------------
    focal_length = beam.focal_length
    if beam.target_spot_w is not None:
        focal_length = solve_focus_for_spot(
            beam.w0, beam.target_spot_w, config.range_m, beam.wavelength)

    u = make_transmit_field(grid, beam.wavelength, beam.power, beam.w0,
                            order=beam.sg_order,
                            aperture_diameter=beam.tx_aperture,
                            focal_length=focal_length)
    p_tx = grid.total_power(u)

    if correction_phase is not None:
        if correction_phase.shape != (grid.n, grid.n):
            raise ValueError("correction_phase shape does not match the grid")
        u = u * np.exp(1j * correction_phase)

    # -- precomputed operators -------------------------------------------
    half_step = np.exp(-1j * grid.k_perp_sq * (0.5 * dz) / (2.0 * k))
    extinction = (np.exp(-0.5 * atm.alpha_total() * dz)
                  if config.enable_extinction else 1.0)
    apod = (grid.super_gaussian_absorber() if config.apodize
            else np.ones((grid.n, grid.n)))

    # -- turbulence screens ----------------------------------------------
    screens: dict[int, np.ndarray] = {}
    r0_screen = np.inf
    if external_screens is not None:
        ext_screens, ext_steps = external_screens
        if ext_screens.shape[-2:] != (grid.n, grid.n):
            raise ValueError("external screens do not match the grid")
        screens = {int(st): ext_screens[i].astype(np.float64)
                   for i, st in enumerate(ext_steps)}
        r0_screen = screen_r0(atm.cn2, beam.wavelength,
                              config.range_m / max(1, len(ext_steps)))
    elif config.enable_turbulence and atm.cn2 > 0.0:
        rng = np.random.default_rng(config.seed)
        dz_screen = config.range_m / config.n_screens
        r0_screen = screen_r0(atm.cn2, beam.wavelength, dz_screen)
        stride = max(1, config.n_z // config.n_screens)
        for i in range(config.n_screens):
            step_index = min(i * stride, config.n_z - 1)
            screens[step_index] = phase_screen(
                grid, r0_screen, atm.outer_scale, rng=rng)

    # -- slice recording --------------------------------------------------
    slice_steps: set[int] = set()
    if record_slices and config.n_slices > 0:
        slice_steps = set(np.linspace(0, config.n_z - 1, config.n_slices)
                          .astype(int).tolist())
    slices: list[np.ndarray] = []
    slice_z: list[float] = []

    peak_bloom_phase = 0.0
    peak_delta_t = 0.0
    max_phase_step = 0.0

    # -- march ------------------------------------------------------------
    for step in range(config.n_z):
        u = np.fft.ifft2(np.fft.fft2(u) * half_step)

        phase_total = np.zeros((grid.n, grid.n), dtype=float)

        if config.enable_blooming:
            irradiance = np.abs(u) ** 2
            phi_b = blooming_phase(grid, irradiance, atm, beam.wavelength, dz,
                                   config.effective_wind)
            phase_total += phi_b
            peak_bloom_phase = max(peak_bloom_phase, float(np.abs(phi_b).max()))
            d = bloom_diagnostics(grid, irradiance, atm, beam.wavelength, dz,
                                  config.effective_wind)
            peak_delta_t = max(peak_delta_t, d["peak_delta_T_K"])

        if step in screens:
            phase_total += screens[step]

        if phase_total.any():
            max_phase_step = max(
                max_phase_step, grid.max_phase_gradient_step(phase_total))
            u = u * np.exp(1j * phase_total)

        if config.enable_extinction:
            u = u * extinction

        u = np.fft.ifft2(np.fft.fft2(u) * half_step)

        if config.apodize:
            u = u * apod

        if step in slice_steps:
            slices.append((np.abs(u) ** 2).astype(np.float32))
            slice_z.append((step + 1) * dz)

        if verbose and (step + 1) % max(1, config.n_z // 10) == 0:
            print(f"    step {step + 1:4d}/{config.n_z}  "
                  f"P = {grid.total_power(u) / 1000:.3f} kW")

    # -- results -----------------------------------------------------------
    metrics = receiver_metrics(grid, u, p_tx, config.receiver)

    w_analytic = gaussian_width_after_lens(
        beam.w0, 0.0 if not np.isfinite(focal_length) else 1.0 / focal_length,
        config.range_m, beam.wavelength)

    n_d = distortion_number(beam.power, config.range_m, beam.w0, atm,
                            beam.wavelength, config.effective_wind)

    return {
        "field": u,
        "grid": grid,
        "config": config,
        "metrics": metrics,
        "slices": np.asarray(slices) if slices else None,
        "slice_z": slice_z,
        "diagnostics": {
            "focal_length_m": float(focal_length),
            "vacuum_spot_w_m": w_analytic,
            "r0_per_screen_m": float(r0_screen),
            "r0_whole_path_m": float(
                atm.fried_parameter(beam.wavelength, config.range_m)),
            "D_over_r0": float(
                beam.tx_aperture
                / atm.fried_parameter(beam.wavelength, config.range_m)),
            "distortion_number_ND": n_d,
            "peak_blooming_phase_per_slab_rad": peak_bloom_phase,
            "total_blooming_phase_estimate_rad":
                peak_bloom_phase * config.n_z,
            "peak_delta_T_K": peak_delta_t,
            "max_phase_gradient_per_cell_rad": max_phase_step,
            "dz_m": dz,
            "fresnel_sampling_ratio":
                grid.fresnel_sampling_ratio(beam.wavelength, dz),
            "runtime_s": time.perf_counter() - t_start,
        },
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _json_safe(obj):
    """Recursively replace non-finite floats so the output is STRICT JSON.

    json.dumps writes inf as the bare token `Infinity`, which is valid
    JavaScript but NOT valid JSON: strict parsers (Rust serde_json, Go
    encoding/json, jq --strict, many JS validators) reject the whole file.
    A collimated beam legitimately has focal_length = inf, so this is a real
    case, not a corner one. Non-finite values become the strings "Infinity",
    "-Infinity" and "NaN", which survive float() on the way back in.
    """
    import math
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "Infinity" if f > 0 else "-Infinity"
        return f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def save_result(result: dict, name: str, directory: Path = DATA_DIR) -> Path:
    """Write intensity slices as .npy with a .json provenance sidecar.

    Never ship an array without the config that produced it.
    """
    directory.mkdir(parents=True, exist_ok=True)
    grid: Grid = result["grid"]

    npy_path = directory / f"{name}_slices.npy"
    if result["slices"] is not None:
        np.save(npy_path, result["slices"])

    receiver_path = directory / f"{name}_receiver.npy"
    np.save(receiver_path, (np.abs(result["field"]) ** 2).astype(np.float32))

    sidecar = {
        "name": name,
        "config": result["config"].to_dict(),
        "metrics": result["metrics"],
        "diagnostics": result["diagnostics"],
        "slice_z_m": result["slice_z"],
        "grid": grid.describe(result["config"].beam.wavelength,
                              result["diagnostics"]["dz_m"]),
        "arrays": {
            "slices": npy_path.name if result["slices"] is not None else None,
            "receiver_plane": receiver_path.name,
            "units": "W/m^2",
            "axis_order": "[slice, iy, ix]",
            "extent_m": [-grid.size / 2, grid.size / 2,
                         -grid.size / 2, grid.size / 2],
        },
    }
    json_path = directory / f"{name}.json"
    json_path.write_text(json.dumps(_json_safe(sidecar), indent=2,
                                    default=str, allow_nan=False))
    return json_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _case(name: str) -> SimConfig:
    cfg = SimConfig()
    if name == "vacuum":
        cfg.enable_blooming = False
        cfg.enable_turbulence = False
        cfg.enable_extinction = False
    elif name == "turbulence_only":
        cfg.enable_blooming = False
    elif name == "blooming_only":
        cfg.enable_turbulence = False
    elif name == "uncompensated":
        pass
    else:
        raise SystemExit(f"unknown case: {name}")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="uncompensated",
                    choices=["vacuum", "turbulence_only", "blooming_only",
                             "uncompensated"])
    ap.add_argument("--n", type=int, default=None, help="grid points")
    ap.add_argument("--nz", type=int, default=None, help="propagation steps")
    ap.add_argument("--flat-top", type=int, default=None,
                    help="super-Gaussian order (2 = Gaussian)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = _case(args.case)
    if args.n:
        cfg.grid_n = args.n
    if args.nz:
        cfg.n_z = args.nz
    if args.flat_top:
        cfg.beam.sg_order = args.flat_top

    print(f"case: {args.case}")
    result = propagate(cfg, verbose=args.verbose)

    print("\nreceiver plane:")
    print(summarise(result["metrics"]))
    print("\ndiagnostics:")
    for key, value in result["diagnostics"].items():
        if isinstance(value, float):
            print(f"  {key:42s} {value:12.5g}")
        else:
            print(f"  {key:42s} {value}")

    if args.save:
        path = save_result(result, args.case)
        print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
