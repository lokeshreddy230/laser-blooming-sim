"""Von Karman atmospheric phase screens with subharmonic low-frequency content.

The FFT screen method systematically under-represents spatial frequencies below
2*pi/(N*dx), because the grid simply cannot hold them. On a 1.2 m window with a
10 m outer scale that missing content is substantial -- it is most of the tilt
and low-order aberration, which is exactly what an adaptive optics system has to
correct. Subharmonics (Lane et al. 1992; Johansson & Gavel 1994) add it back on
successively coarser 3x3 grids.

Reference: Schmidt, "Numerical Simulation of Optical Wave Propagation with
Examples in MATLAB" (SPIE, 2010), ch. 9.
"""

from __future__ import annotations

import numpy as np

from .grid import Grid


# The familiar 0.023 coefficient belongs to the phase PSD expressed in CYCLIC
# spatial frequency f (cycles/m). This project works throughout in ANGULAR
# wavenumber kappa = 2*pi*f (rad/m), because that is what `grid.k_perp_sq`
# holds and what the Fresnel propagator uses. Changing variables,
#
#     Phi(kappa) = Phi(f) / (2*pi)^2   with f = kappa / (2*pi)
#                = 0.023 * (2*pi)^(5/3) * r0^(-5/3) * kappa^(-11/3)
#
# so the correct angular-domain coefficient is 0.023 * (2*pi)^(5/3) = 0.4924,
# the familiar 0.49 quoted by Hardy and others. Using 0.023 with angular
# wavenumbers makes every screen 21.4x too weak in variance -- which is
# exactly what the structure-function gate caught.
VON_KARMAN_COEFF_ANGULAR = 0.023 * (2.0 * np.pi) ** (5.0 / 3.0)


def von_karman_psd(k_perp_sq: np.ndarray, r0: float,
                   outer_scale: float = 10.0,
                   inner_scale: float = 1e-3) -> np.ndarray:
    """Phase power spectral density Phi_phi(kappa), units rad^2 m^2.

    Phi = 0.4924 r0^(-5/3) (kappa^2 + kappa0^2)^(-11/6) exp(-kappa^2/kappam^2)

    `kappa` is ANGULAR wavenumber in rad/m (see the coefficient note above).
    The kappa0 term tames the Kolmogorov divergence at low frequency (outer
    scale); the exponential rolls off above the inner scale.
    """
    kappa0_sq = (2.0 * np.pi / outer_scale) ** 2
    kappa_m = 5.92 / inner_scale
    return (VON_KARMAN_COEFF_ANGULAR * r0 ** (-5.0 / 3.0)
            * (k_perp_sq + kappa0_sq) ** (-11.0 / 6.0)
            * np.exp(-k_perp_sq / (kappa_m * kappa_m)))


def screen_r0(cn2: float, wavelength: float, dz: float) -> float:
    """Fried parameter for a single slab of thickness dz with constant Cn^2."""
    if cn2 <= 0.0 or dz <= 0.0:
        return np.inf
    k = 2.0 * np.pi / wavelength
    return (0.423 * k * k * cn2 * dz) ** (-3.0 / 5.0)


def _subharmonics(grid: Grid, r0: float, outer_scale: float,
                  inner_scale: float, rng: np.random.Generator,
                  n_levels: int = 3) -> np.ndarray:
    """Low-frequency content below the FFT grid's fundamental frequency."""
    phase = np.zeros((grid.n, grid.n), dtype=float)

    for p in range(1, n_levels + 1):
        dk = 2.0 * np.pi / (3.0 ** p * grid.n * grid.dx)
        for m in (-1, 0, 1):
            for n in (-1, 0, 1):
                if m == 0 and n == 0:
                    continue
                kx = m * dk
                ky = n * dk
                k_sq = kx * kx + ky * ky
                psd = von_karman_psd(np.array(k_sq), r0,
                                     outer_scale, inner_scale)
                amp = np.sqrt(float(psd)) * dk
                c = (rng.standard_normal() + 1j * rng.standard_normal()) * amp
                phase += np.real(c * np.exp(1j * (kx * grid.xx
                                                  + ky * grid.yy)))

    return phase - phase.mean()


def phase_screen(grid: Grid, r0: float, outer_scale: float = 10.0,
                 inner_scale: float = 1e-3,
                 rng: np.random.Generator | None = None,
                 subharmonic_levels: int = 3) -> np.ndarray:
    """Generate one von Karman phase screen in radians.

    `r0` is the Fried parameter FOR THIS SLAB, not for the whole path. Use
    `screen_r0(cn2, wavelength, dz)` to get it.
    """
    if not np.isfinite(r0):
        return np.zeros((grid.n, grid.n), dtype=float)
    rng = rng or np.random.default_rng()

    dk = 2.0 * np.pi / (grid.n * grid.dx)
    psd = von_karman_psd(grid.k_perp_sq, r0, outer_scale, inner_scale)
    psd = np.where(np.isfinite(psd), psd, 0.0)
    psd[0, 0] = 0.0                       # kill piston / DC divergence

    noise = (rng.standard_normal((grid.n, grid.n))
             + 1j * rng.standard_normal((grid.n, grid.n)))
    cn = noise * np.sqrt(psd) * dk

    high = np.real(np.fft.ifft2(cn) * grid.n * grid.n)
    low = _subharmonics(grid, r0, outer_scale, inner_scale, rng,
                        subharmonic_levels)

    screen = high + low
    return screen - screen.mean()         # remove piston; it is unobservable


def structure_function_check(grid: Grid, screen: np.ndarray,
                             max_separation: float | None = None) -> dict:
    """Empirical phase structure function vs the Kolmogorov 6.88 (r/r0)^5/3 law.

    Returns the best-fit r0 recovered from the screen, which should match the
    r0 it was generated with. Used by validate.py as a statistical check that
    the screen generator is correctly normalised.
    """
    n = grid.n
    max_sep = max_separation or (0.25 * grid.size)
    max_lag = max(1, int(max_sep / grid.dx))

    lags = np.unique(np.logspace(0, np.log10(max_lag), 12).astype(int))
    seps, d_phi = [], []
    for lag in lags:
        diff_x = screen[:, lag:] - screen[:, :n - lag]
        diff_y = screen[lag:, :] - screen[:n - lag, :]
        d = 0.5 * (np.mean(diff_x ** 2) + np.mean(diff_y ** 2))
        seps.append(lag * grid.dx)
        d_phi.append(float(d))

    seps_a = np.asarray(seps)
    d_a = np.asarray(d_phi)

    # D(r) = 6.88 (r/r0)^(5/3)  ->  r0 = r * (6.88 / D)^(3/5)
    with np.errstate(divide="ignore", invalid="ignore"):
        r0_est = seps_a * (6.88 / d_a) ** (3.0 / 5.0)

    valid = np.isfinite(r0_est) & (d_a > 0)
    return {
        "separations_m": seps_a.tolist(),
        "structure_function_rad2": d_a.tolist(),
        "r0_estimates_m": r0_est.tolist(),
        "r0_median_m": float(np.median(r0_est[valid])) if valid.any() else None,
    }
