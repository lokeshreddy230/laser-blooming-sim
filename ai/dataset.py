"""Training-condition sampling and open-loop wavefront measurements.

Each sample is one atmospheric realisation: a set of scalar conditions (Cn^2,
wind, humidity, temperature), a frozen stack of turbulence phase screens, and
the open-loop Shack-Hartmann measurement a real system would have at the
instant the loop closes.

Both the classical baseline and the learned controller are handed the SAME
open-loop measurement, so the comparison is about what each does with identical
information rather than about who gets better sensing.

Splits
------
train / test  drawn from the same distribution; `test` is never trained on.
ood           out-of-distribution stress: stronger turbulence, higher humidity,
              lower wind (weaker convective clearing, so worse blooming).
bloom_only    held-out diagnostic with turbulence switched off entirely, a
              regime the network never sees in training.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from sim.constants import Atmosphere
from sim.grid import Grid
from sim.source import make_transmit_field, solve_focus_for_spot
from sim.turbulence import phase_screen, screen_r0

from .baseline import (BEACON_WAVELENGTH, SlopeReconstructor,
                       _beacon_pupil_field, beacon_reference,
                       uplink_with_bloom_record)
from .physics_torch import TorchPropagator, TorchSetup
from .zernike import DeformableMirror

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

WAVELENGTH = 1064e-9
POWER = 5000.0
RANGE_M = 2000.0
TX_APERTURE = 0.30
TX_W0 = 0.10
TARGET_SPOT_W = 0.178

# Feature order is fixed and must match controller.py.
FEATURE_NAMES = ["log10_cn2", "wind_speed", "relative_humidity",
                 "temperature_k"]


@dataclass
class SamplingRanges:
    """Uniform (or log-uniform for Cn^2) sampling bounds."""

    log10_cn2: tuple[float, float] = (-15.6, -14.5)
    wind_speed: tuple[float, float] = (2.0, 10.0)
    relative_humidity: tuple[float, float] = (0.30, 0.85)
    temperature_k: tuple[float, float] = (288.0, 308.0)

    def sample(self, rng: np.random.Generator) -> dict:
        return {
            "log10_cn2": rng.uniform(*self.log10_cn2),
            "wind_speed": rng.uniform(*self.wind_speed),
            "relative_humidity": rng.uniform(*self.relative_humidity),
            "temperature_k": rng.uniform(*self.temperature_k),
        }


IN_DIST = SamplingRanges()

# Harder than anything in training: ~3-20x stronger turbulence, near-saturated
# humidity (more absorption) and weak wind (less convective clearing).
OOD = SamplingRanges(
    log10_cn2=(-14.3, -13.7),
    wind_speed=(0.8, 2.0),
    relative_humidity=(0.88, 0.98),
    temperature_k=(300.0, 312.0),
)


def build_transmit_field(grid: Grid, sg_order: int,
                         power: float = POWER) -> tuple[np.ndarray, float]:
    """Clean transmit field (no DM) and its total power.

    `power` is a parameter rather than a constant because the compliant
    operating point (3 kW) and the nominal one (5 kW) are both benchmarked.
    Note the blooming coefficient is independent of power -- it is per unit
    irradiance -- so the power dependence enters correctly through the field
    amplitude alone, with no refit.
    """
    f = solve_focus_for_spot(TX_W0, TARGET_SPOT_W, RANGE_M, WAVELENGTH)
    u0 = make_transmit_field(grid, WAVELENGTH, power, TX_W0, order=sg_order,
                             aperture_diameter=TX_APERTURE, focal_length=f)
    return u0, grid.total_power(u0)


def atmosphere_from(cond: dict) -> Atmosphere:
    return Atmosphere(
        temperature_k=cond["temperature_k"],
        relative_humidity=cond["relative_humidity"],
        wind_speed=cond["wind_speed"],
        cn2=10.0 ** cond["log10_cn2"],
    )


def derived_coefficients(atm: Atmosphere, dz: float) -> tuple[float, float]:
    """(bloom_coeff, per-half-slab amplitude extinction)."""
    k = 2.0 * np.pi / WAVELENGTH
    bloom = (k * atm.dn_dt(WAVELENGTH) * atm.alpha_absorb()
             / (atm.rho_cp() * atm.wind_speed))
    ext = float(np.exp(-0.5 * atm.alpha_total() * dz))
    return float(bloom), ext


def make_screens(grid: Grid, atm: Atmosphere, n_screens: int, n_z: int,
                 rng: np.random.Generator
                 ) -> tuple[np.ndarray, list[int]]:
    dz_screen = RANGE_M / n_screens
    r0 = screen_r0(atm.cn2, WAVELENGTH, dz_screen)
    stride = max(1, n_z // n_screens)
    steps, screens = [], []
    for i in range(n_screens):
        steps.append(min(i * stride, n_z - 1))
        screens.append(phase_screen(grid, r0, atm.outer_scale, rng=rng))
    return np.stack(screens).astype(np.float32), steps


def generate(n_samples: int, ranges: SamplingRanges, seed: int,
             setup: TorchSetup, sg_order: int = 6, n_screens: int = 8,
             turbulence: bool = True, power: float = POWER,
             verbose: bool = True) -> dict:
    """Build a sample set, including the open-loop beacon measurement."""
    prop = TorchPropagator(setup)
    beacon_setup = TorchSetup(**{**asdict(setup),
                                 "wavelength": BEACON_WAVELENGTH})
    beacon_prop = TorchPropagator(beacon_setup)

    grid = Grid(n=setup.grid_n, size=setup.grid_size)
    dm = DeformableMirror(setup.grid_n, setup.grid_size, TX_APERTURE)
    recon = SlopeReconstructor(dm, prop.dx)

    u0_clean, p_tx = build_transmit_field(grid, sg_order, power)
    u0_t = torch.from_numpy(u0_clean.astype(np.complex64))\
        .unsqueeze(0).to(prop.device)

    rng = np.random.default_rng(seed)
    feats, screens_all, wfs_all, meta = [], [], [], []
    scale = BEACON_WAVELENGTH / WAVELENGTH

    # Calibrate out the beacon's own geometric curvature once; see
    # baseline.beacon_reference for why this is not optional.
    default_steps = [min(i * max(1, setup.n_z // n_screens), setup.n_z - 1)
                     for i in range(n_screens)]
    reference = beacon_reference(beacon_prop, setup.grid_n, prop.dx,
                                 n_screens, default_steps, dm, recon)

    for i in range(n_samples):
        cond = ranges.sample(rng)
        atm = atmosphere_from(cond)
        bloom, ext = derived_coefficients(atm, prop.dz)

        if turbulence:
            screens, steps = make_screens(grid, atm, n_screens, setup.n_z, rng)
        else:
            screens = np.zeros((n_screens, setup.grid_n, setup.grid_n),
                               dtype=np.float32)
            steps = list(range(0, setup.n_z,
                               max(1, setup.n_z // n_screens)))[:n_screens]

        sc_t = torch.from_numpy(screens).unsqueeze(0).to(prop.device)
        ext_t = torch.tensor([ext], dtype=torch.float32, device=prop.device)

        # Open-loop: uncompensated uplink sets the thermal channel the beacon
        # will see. This is exactly the information available at loop closure.
        _, bloom_opd = uplink_with_bloom_record(
            prop, u0_t, sc_t, bloom, ext_t, steps)
        pupil = _beacon_pupil_field(beacon_prop, setup.grid_n, prop.dx,
                                    screens, steps, bloom_opd)
        wfs = (recon.reconstruct(pupil, prop.dx) - reference) * scale

        feats.append([cond["log10_cn2"], cond["wind_speed"],
                      cond["relative_humidity"], cond["temperature_k"]])
        screens_all.append(screens.astype(np.float16))
        wfs_all.append(wfs.astype(np.float32))
        meta.append({**cond, "bloom_coeff": bloom, "extinction_half": ext,
                     "r0_path_m": atm.fried_parameter(WAVELENGTH, RANGE_M),
                     "alpha_absorb_per_km": atm.alpha_absorb() * 1000.0,
                     "screen_steps": steps})

        if verbose and (i + 1) % max(1, n_samples // 8) == 0:
            print(f"    generated {i + 1}/{n_samples}")

    return {
        "features": np.asarray(feats, dtype=np.float32),
        "wfs": np.stack(wfs_all),
        "screens": np.stack(screens_all),
        "screen_steps": meta[0]["screen_steps"],
        "bloom_coeff": np.asarray([m["bloom_coeff"] for m in meta],
                                  dtype=np.float32),
        "extinction_half": np.asarray([m["extinction_half"] for m in meta],
                                      dtype=np.float32),
        "p_tx": float(p_tx),
        "power_W": float(power),
        "sg_order": sg_order,
        "meta": meta,
        "u0_clean": u0_clean,
    }


def feature_stats(features: np.ndarray, wfs: np.ndarray) -> dict:
    """Normalisation statistics, computed on the TRAINING split only."""
    return {
        "feat_mean": features.mean(axis=0),
        "feat_std": features.std(axis=0) + 1e-8,
        "wfs_mean": wfs.mean(axis=0),
        "wfs_std": wfs.std(axis=0) + 1e-8,
    }


def save(bundle: dict, name: str, directory: Path = DATA_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npz"
    np.savez_compressed(
        path,
        features=bundle["features"], wfs=bundle["wfs"],
        screens=bundle["screens"],
        screen_steps=np.asarray(bundle["screen_steps"]),
        bloom_coeff=bundle["bloom_coeff"],
        extinction_half=bundle["extinction_half"],
        p_tx=np.asarray([bundle["p_tx"]]),
        sg_order=np.asarray([bundle["sg_order"]]),
        u0_clean=bundle["u0_clean"],
    )
    return path


def load(name: str, directory: Path = DATA_DIR) -> dict:
    d = np.load(directory / f"{name}.npz")
    return {
        "features": d["features"], "wfs": d["wfs"], "screens": d["screens"],
        "screen_steps": d["screen_steps"].tolist(),
        "bloom_coeff": d["bloom_coeff"],
        "extinction_half": d["extinction_half"],
        "p_tx": float(d["p_tx"][0]), "sg_order": int(d["sg_order"][0]),
        "u0_clean": d["u0_clean"],
    }
