"""Zernike polynomial basis and the 32-actuator deformable mirror model.

The DM is modelled as a modal device: it reproduces an arbitrary combination of
the first 32 non-piston Zernike modes (Noll indices j = 2..33) across the
transmit aperture, subject to a stroke limit. Piston is excluded because it is
unobservable and does nothing to the far field.

Idealisation, stated plainly for the brief: a real 32-actuator DM has discrete
influence functions, inter-actuator coupling, hysteresis and a finite temporal
response. A modal DM with 32 Zernikes is optimistic about spatial fidelity --
it has no fitting error within its mode set, whereas a real 32-channel device
would. Mode count is the right first-order limit, though: Noll's residual for
J = 32 at D/r0 = 2.3 is about 0.058 rad^2, i.e. a fitting Strehl near 0.94, so
the mode set is not the binding constraint at this turbulence strength.
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial

import numpy as np

N_MODES_DEFAULT = 32
FIRST_NOLL = 2          # skip piston

# Single source of truth for the mirror's stroke, in radians of surface phase.
# BOTH the NumPy DeformableMirror and the PyTorch path in ai/controller.py
# must clamp to this same bound: they previously disagreed (NumPy clipped at
# 40 rad, torch did not clamp at all), so the controller could be trained
# against a mirror with unlimited stroke and then evaluated against a clipped
# one.
STROKE_LIMIT_RAD = 40.0


def noll_to_nm(j: int) -> tuple[int, int]:
    """Convert a 1-based Noll index to (radial order n, azimuthal order m)."""
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n = 0
    j1 = j - 1
    while j1 > n:
        n += 1
        j1 -= n
    m = (-1) ** j * ((n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2))
    return n, m


def radial_polynomial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    """R_n^|m|(rho) on the unit disc."""
    m = abs(m)
    out = np.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = ((-1) ** k * factorial(n - k)
             / (factorial(k)
                * factorial((n + m) // 2 - k)
                * factorial((n - m) // 2 - k)))
        out = out + c * rho ** (n - 2 * k)
    return out


def zernike(j: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Noll-normalised Zernike Z_j, unit variance over the unit disc."""
    n, m = noll_to_nm(j)
    r = radial_polynomial(n, m, rho)
    if m == 0:
        return np.sqrt(n + 1) * r
    if m > 0:
        return np.sqrt(2 * (n + 1)) * r * np.cos(m * theta)
    return np.sqrt(2 * (n + 1)) * r * np.sin(abs(m) * theta)


@lru_cache(maxsize=16)
def _basis_cached(grid_n: int, grid_size: float, aperture_diameter: float,
                  n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (basis[n_modes, N, N], aperture_mask[N, N])."""
    dx = grid_size / grid_n
    c = (np.arange(grid_n) - grid_n // 2) * dx
    xx, yy = np.meshgrid(c, c, indexing="xy")
    r_ap = 0.5 * aperture_diameter

    rho = np.hypot(xx, yy) / r_ap
    theta = np.arctan2(yy, xx)
    mask = rho <= 1.0

    basis = np.zeros((n_modes, grid_n, grid_n), dtype=np.float64)
    rho_safe = np.where(mask, rho, 0.0)
    for i in range(n_modes):
        z = zernike(FIRST_NOLL + i, rho_safe, theta)
        basis[i] = np.where(mask, z, 0.0)
    return basis, mask


def zernike_basis(grid_n: int, grid_size: float,
                  aperture_diameter: float = 0.30,
                  n_modes: int = N_MODES_DEFAULT
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Cached Zernike basis cube and the circular aperture mask."""
    b, m = _basis_cached(grid_n, grid_size, aperture_diameter, n_modes)
    return b.copy(), m.copy()


class DeformableMirror:
    """Modal DM: converts 32 Zernike coefficients (radians) into a phase screen."""

    def __init__(self, grid_n: int, grid_size: float,
                 aperture_diameter: float = 0.30,
                 n_modes: int = N_MODES_DEFAULT,
                 stroke_limit_rad: float = STROKE_LIMIT_RAD):
        self.n_modes = n_modes
        self.stroke_limit_rad = stroke_limit_rad
        self.basis, self.mask = zernike_basis(
            grid_n, grid_size, aperture_diameter, n_modes)
        # Per-mode inner products, for projecting a measured wavefront onto
        # the basis. The Noll basis is orthonormal on the continuous disc but
        # only approximately so once sampled on a square grid, so we use the
        # discrete norms rather than assuming unity.
        self.norms = np.einsum("mij,mij->m", self.basis, self.basis)

    def phase(self, coefficients: np.ndarray) -> np.ndarray:
        """Phase screen in radians from modal coefficients."""
        a = np.asarray(coefficients, dtype=np.float64).ravel()
        if a.size != self.n_modes:
            raise ValueError(f"expected {self.n_modes} coefficients, got {a.size}")
        screen = np.einsum("m,mij->ij", a, self.basis)
        if self.stroke_limit_rad is not None:
            screen = np.clip(screen, -self.stroke_limit_rad,
                             self.stroke_limit_rad)
        return screen

    def project(self, phase_map: np.ndarray) -> np.ndarray:
        """Least-squares projection of a phase map onto the DM's mode set.

        This is what makes the DM a real constraint: whatever the wavefront
        sensor measures, the mirror can only reproduce its projection onto
        32 modes. The residual is the fitting error.
        """
        masked = np.where(self.mask, phase_map, 0.0)
        masked = masked - masked[self.mask].mean()      # drop piston
        return np.einsum("mij,ij->m", self.basis, masked) / self.norms

    def fitting_residual(self, phase_map: np.ndarray) -> float:
        """RMS phase (rad) left over after the DM does its best. Diagnostic."""
        a = self.project(phase_map)
        residual = np.where(self.mask, phase_map, 0.0) - self.phase(a)
        return float(residual[self.mask].std())
