"""Transverse computational grid, apodisation, and sampling diagnostics.

Index convention used everywhere in this project:

    field[iy, ix]       axis 0 = y (vertical), axis 1 = x (crosswind)

The wind blows toward +x. Thermal blooming therefore deflects the beam toward
-x (into the wind), because the air is hottest and least refractive downwind.
Getting this convention wrong silently flips the validation signature, so it is
asserted in validate.py rather than trusted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    """Square transverse grid of N x N points spanning `size` metres."""

    n: int = 512
    size: float = 1.2           # m, full width of the window

    def __post_init__(self) -> None:
        if self.n % 2 != 0:
            raise ValueError("grid.n must be even (FFT symmetry assumptions)")
        self.dx = self.size / self.n

        # Centred coordinates. Using (arange - n/2) puts a sample exactly at 0
        # for even n, which keeps the on-axis value well defined.
        c = (np.arange(self.n) - self.n // 2) * self.dx
        self.x = c
        self.y = c
        self.xx, self.yy = np.meshgrid(c, c, indexing="xy")   # xx[iy, ix]
        self.rr = np.hypot(self.xx, self.yy)

        # Angular spatial frequencies (rad/m), FFT-ordered to match np.fft.fft2.
        kx = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.dx)
        self.kx, self.ky = np.meshgrid(kx, kx, indexing="xy")
        self.k_perp_sq = self.kx ** 2 + self.ky ** 2

    # -- areas and integrals ------------------------------------------------

    @property
    def cell_area(self) -> float:
        return self.dx * self.dx

    def integrate(self, field2d: np.ndarray) -> float:
        """Integrate a real 2-D field over the window (midpoint rule)."""
        return float(np.sum(field2d) * self.cell_area)

    def total_power(self, u: np.ndarray) -> float:
        """Total power in watts for a field whose |u|^2 is W/m^2."""
        return self.integrate(np.abs(u) ** 2)

    # -- masks --------------------------------------------------------------

    def circular_mask(self, diameter: float,
                      center: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """Boolean mask of a centred circular aperture."""
        r = np.hypot(self.xx - center[0], self.yy - center[1])
        return r <= (0.5 * diameter)

    def super_gaussian_absorber(self, fraction: float = 0.82,
                                order: int = 16) -> np.ndarray:
        """Soft absorbing boundary to suppress FFT wrap-around.

        Returns a multiplicative mask that is ~1 over the central `fraction`
        of the window and rolls smoothly to 0 at the edge. A hard aperture
        would ring; a super-Gaussian of order 16 is effectively flat-topped
        while remaining smooth on the grid scale.

        This mask destroys energy on purpose. Energy-conservation validation
        must therefore run with apodisation DISABLED.
        """
        r_edge = fraction * 0.5 * self.size
        return np.exp(-(self.rr / r_edge) ** order)

    # -- sampling diagnostics ----------------------------------------------

    def max_phase_gradient_step(self, phase: np.ndarray) -> float:
        """Largest phase change between adjacent cells, in radians.

        The split-step method silently aliases once this exceeds pi. Checking
        it is cheap and catches an under-resolved lens or phase screen before
        it quietly corrupts a whole run.
        """
        # RAW differences, deliberately NOT unwrapped. The whole point is to
        # detect cell-to-cell phase steps above pi, which is exactly what
        # np.unwrap would silently remove -- unwrapping first guarantees the
        # check passes and makes it useless. These arrays hold accumulated
        # (already continuous) phase, not wrapped phase, so no unwrap is
        # warranted in the first place.
        dphi_x = np.abs(np.diff(phase, axis=1))
        dphi_y = np.abs(np.diff(phase, axis=0))
        return float(max(dphi_x.max(initial=0.0), dphi_y.max(initial=0.0)))

    def fresnel_sampling_ratio(self, wavelength: float, dz: float) -> float:
        """N * dx^2 / (lambda * dz).

        The transfer function exp(-i k_perp^2 dz / 2k) is adequately sampled
        when this is comfortably above 1. For split-step with small dz it is
        always large; the quantity exists so the run log can prove it.
        """
        return (self.n * self.dx ** 2) / (wavelength * dz)

    def describe(self, wavelength: float = 1064e-9,
                 dz: float = 20.0) -> dict:
        return {
            "n": self.n,
            "size_m": self.size,
            "dx_mm": self.dx * 1e3,
            "nyquist_spatial_freq_cyc_per_m": 0.5 / self.dx,
            "fresnel_sampling_ratio": self.fresnel_sampling_ratio(wavelength, dz),
        }
