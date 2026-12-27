"""Transmit-aperture field synthesis and focus solving.

For power beaming the transmitter must deliberately NOT focus to a
diffraction-limited spot. From a 0.30 m director at 2 km the diffraction-limited
waist is ~6.8 mm, which at 5 kW is ~35 kW/cm^2 -- roughly 3500x the 10 W/cm^2
PV damage ceiling. The beam is instead expanded so that it fills the 30 cm
receiver with an irradiance the cells can survive.

`solve_focus_for_spot` finds the (generally negative, i.e. diverging) lens power
that puts a chosen spot size on the receiver.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .grid import Grid


# ---------------------------------------------------------------------------
# Analytic Gaussian propagation (used for focus solving and for validation)
# ---------------------------------------------------------------------------

def rayleigh_range(w0: float, wavelength: float) -> float:
    return np.pi * w0 * w0 / wavelength


def gaussian_width_after_lens(w0: float, inv_f: float, z: float,
                              wavelength: float) -> float:
    """1/e^2 amplitude radius at distance z, for a waist w0 at a thin lens.

    Complex-q formalism. `inv_f` is 1/f, so that a collimated beam is inv_f=0
    and no infinity ever has to be represented.
    """
    z_r = rayleigh_range(w0, wavelength)
    denom = inv_f * inv_f + 1.0 / (z_r * z_r)
    a = -inv_f / denom
    b = (1.0 / z_r) / denom
    return float(np.sqrt(wavelength * ((z + a) ** 2 + b * b) / (np.pi * b)))


def solve_focus_for_spot(w0: float, w_target: float, z: float,
                         wavelength: float) -> float:
    """Return the focal length f (metres) giving `w_target` at range `z`.

    Chooses the EXPANDING solution (diverging lens, f < 0) rather than the
    converging one, because for beaming we want the beam to grow into the
    receiver aperture, not come to a waist short of it and then diverge.

    Returns np.inf if the collimated beam already exceeds the target.
    """
    z_r = rayleigh_range(w0, wavelength)
    w_collimated = gaussian_width_after_lens(w0, 0.0, z, wavelength)
    if w_collimated >= w_target:
        return np.inf

    def residual(inv_f: float) -> float:
        return gaussian_width_after_lens(w0, inv_f, z, wavelength) - w_target

    # Diverging branch: inv_f < 0. Expand the bracket until it straddles zero.
    lo, hi = -1.0 / (0.05 * z), -1e-12
    for _ in range(80):
        if residual(lo) > 0.0:
            break
        lo *= 1.6
    else:
        raise RuntimeError("could not bracket a diverging focus solution")

    inv_f = brentq(residual, lo, hi, xtol=1e-16, rtol=1e-14, maxiter=300)
    return 1.0 / inv_f


# ---------------------------------------------------------------------------
# Field synthesis
# ---------------------------------------------------------------------------

def super_gaussian_field(grid: Grid, w0: float, power: float,
                         order: int = 2,
                         aperture_diameter: float | None = None
                         ) -> np.ndarray:
    """Transmit field, normalised to carry exactly `power` watts on the grid.

    `order=2` is an ordinary Gaussian (intensity exp(-2 r^2 / w0^2)).
    Higher even orders approach a flat top, which for beaming buys headroom
    against both the peak-irradiance ceiling and the uniformity penalty:
    a Gaussian sized to fill a 30 cm receiver sits right at 10 W/cm^2 peak
    with zero margin for blooming-induced hot spots.

    `aperture_diameter` hard-clips the field at the physical director aperture.
    Normalisation happens AFTER clipping, so `power` is the power that actually
    leaves the telescope.
    """
    if order < 2 or order % 2 != 0:
        raise ValueError("super-Gaussian order must be an even integer >= 2")

    amplitude = np.exp(-((grid.rr / w0) ** order))
    if aperture_diameter is not None:
        amplitude = amplitude * grid.circular_mask(aperture_diameter)

    current = grid.total_power(amplitude)
    if current <= 0.0:
        raise ValueError("transmit field has zero power; check w0 vs grid.size")
    return amplitude * np.sqrt(power / current)


def lens_phase(grid: Grid, wavelength: float, focal_length: float) -> np.ndarray:
    """Thin-lens phase screen exp(i*phi) factor, returned as phi in radians.

    Sign convention: a POSITIVE focal length converges the beam, which for the
    exp(+i k z) carrier used by `propagation.py` means phi = -k r^2 / (2 f).
    """
    if not np.isfinite(focal_length):
        return np.zeros_like(grid.rr)
    k = 2.0 * np.pi / wavelength
    return -k * grid.rr ** 2 / (2.0 * focal_length)


def make_transmit_field(grid: Grid, wavelength: float, power: float,
                        w0: float, order: int = 2,
                        aperture_diameter: float | None = None,
                        focal_length: float = np.inf) -> np.ndarray:
    """Complex transmit field: super-Gaussian amplitude times lens phase."""
    amp = super_gaussian_field(grid, w0, power, order, aperture_diameter)
    phi = lens_phase(grid, wavelength, focal_length)
    return amp * np.exp(1j * phi)
