"""Steady-state convective thermal blooming.

Physical model
--------------
A beam deposits heat at a volumetric rate `alpha_abs * I` (W/m^3). A crosswind
of speed `v` blowing toward +x sweeps that heat downwind. In the steady state,
neglecting conduction and treating the flow as incompressible and isobaric, the
energy balance in each z-plane is

    rho * cp * v * dT/dx = alpha_abs * I(x, y)

so the temperature rise at a point is the heat picked up by a parcel of air on
its way in from upwind:

    dT(x, y) = (alpha_abs / (rho * cp * v)) * INTEGRAL_{-inf}^{x} I(x', y) dx'

Warmer air is less dense and therefore less refractive (dn/dT < 0), so the
accumulated index change is

    dn = (dn/dT) * dT                  [negative, largest in magnitude downwind]

and the phase imposed on the beam crossing a slab of thickness dz is

    phi = k * dn * dz                  [negative, steepest downwind]

Why the beam bends INTO the wind
--------------------------------
Phase decreases monotonically with x, so the local ray angle
theta_x = (1/k) dphi/dx is negative: rays steer toward -x, upwind. Combined with
the self-defocusing of the index depression, this produces the crescent-shaped
spot that is the published signature of thermal blooming. If a simulation does
not reproduce it, the simulation is wrong. `validate.py` asserts it.

Each z-plane is independent in this model -- the heat at plane z depends only on
the irradiance at plane z -- so marching forward in z is exact and needs no
global iteration. That is a consequence of neglecting axial conduction and
axial flow, which is the standard weak-to-moderate blooming approximation.

What is NOT modelled
--------------------
Thermal conduction, natural convection, the full Navier-Stokes response
(including the acoustic transient before steady state is reached), kinetic
cooling, aerosol heating and vaporisation, and turbulent mixing of the thermal
wake. Steady state also assumes the wind has swept the beam channel clear at
least once: the fill time is roughly (beam diameter / v), about 70 ms for a
0.35 m beam at 5 m/s, which is short compared with a beaming engagement but not
instantaneous.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .constants import Atmosphere
from .grid import Grid


def temperature_rise(grid: Grid, irradiance: np.ndarray,
                     atmosphere: Atmosphere,
                     effective_wind: float | None = None) -> np.ndarray:
    """Steady-state temperature rise field dT(x, y) in kelvin.

    `effective_wind` lets the caller fold beam slew into the transverse flow:
    a beam tracking a moving UAV sweeps through the air even in still
    conditions. Falls back to `atmosphere.wind_speed`.
    """
    v = effective_wind if effective_wind is not None else atmosphere.wind_speed
    if v <= 0.0:
        raise ValueError(
            "effective wind speed must be > 0; the steady-state convective "
            "model has no zero-wind limit (that regime needs conduction and "
            "buoyancy, which this model omits)")

    # Cumulative integral of irradiance along +x (axis 1), from the upwind edge.
    integral = cumulative_trapezoid(irradiance, dx=grid.dx, axis=1, initial=0.0)

    return (atmosphere.alpha_absorb() / (atmosphere.rho_cp() * v)) * integral


def blooming_phase(grid: Grid, irradiance: np.ndarray,
                   atmosphere: Atmosphere, wavelength: float, dz: float,
                   effective_wind: float | None = None) -> np.ndarray:
    """Phase screen in radians imposed by blooming across a slab of thickness dz.

    Returns a NEGATIVE-going screen whose gradient points upwind.
    """
    d_t = temperature_rise(grid, irradiance, atmosphere, effective_wind)
    dn = atmosphere.dn_dt(wavelength) * d_t          # negative
    k = 2.0 * np.pi / wavelength
    return k * dn * dz


def distortion_number(power: float, path_length: float, beam_radius: float,
                      atmosphere: Atmosphere, wavelength: float,
                      effective_wind: float | None = None) -> float:
    """Dimensionless blooming severity N_D (Smith, Proc. IEEE 65, 1977).

        N_D = 4*sqrt(2) * alpha * P * L^2 * |dn/dT|
              / (pi * rho * cp * v * a^3 * n0)

    Conventions for N_D differ between authors by O(1) factors, so compare
    only against the same convention. As a rule of thumb in THIS convention,
    N_D below ~1 is weak blooming, and above ~10 adaptive optics starts to
    suffer phase compensation instability.
    """
    v = (effective_wind if effective_wind is not None
         else atmosphere.wind_speed)
    return float(
        4.0 * np.sqrt(2.0) * atmosphere.alpha_absorb() * power
        * path_length ** 2 * abs(atmosphere.dn_dt(wavelength))
        / (np.pi * atmosphere.rho_cp() * v * beam_radius ** 3
           * atmosphere.n0(wavelength))
    )


def diagnostics(grid: Grid, irradiance: np.ndarray, atmosphere: Atmosphere,
                wavelength: float, dz: float,
                effective_wind: float | None = None) -> dict:
    """Peak temperature rise and phase for a single slab, for run logging."""
    d_t = temperature_rise(grid, irradiance, atmosphere, effective_wind)
    phi = blooming_phase(grid, irradiance, atmosphere, wavelength, dz,
                         effective_wind)
    return {
        "peak_delta_T_K": float(d_t.max()),
        "peak_delta_n": float(atmosphere.dn_dt(wavelength) * d_t.max()),
        "peak_abs_phase_rad": float(np.abs(phi).max()),
        "slab_dz_m": dz,
    }
