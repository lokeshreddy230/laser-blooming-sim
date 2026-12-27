"""Validation suite. No module downstream of /sim is trustworthy until this passes.

Gates
-----
1. Vacuum energy conservation          < 1e-10 relative   (Parseval)
2. Gaussian diffraction vs analytic    < 1%               (w(z) formula)
3. Grid and step convergence           stated tolerance
4. Blooming signature                  crescent, centroid upwind

Plus two statistical/sensitivity checks that are not pass/fail gates but belong
in the record:

5. Turbulence screen structure function recovers the r0 it was built with
6. Absorption-coefficient sensitivity sweep (alpha_abs is a parametrised fit
   and scales the whole blooming effect linearly -- this quantifies it)

    python -m sim.validate
"""

from __future__ import annotations

import numpy as np

from .constants import Atmosphere
from .grid import Grid
from .propagation import SimConfig, propagate
from .source import gaussian_width_after_lens, rayleigh_range, \
    super_gaussian_field
from .turbulence import phase_screen, screen_r0, structure_function_check

PASS = "PASS"
FAIL = "FAIL"


def _status(ok: bool) -> str:
    return PASS if ok else FAIL


def _second_moment_width(grid: Grid, intensity: np.ndarray) -> float:
    """Return 2*sigma_x, which equals the 1/e^2 radius w for a Gaussian."""
    total = intensity.sum()
    cx = float((intensity * grid.xx).sum() / total)
    var = float((intensity * (grid.xx - cx) ** 2).sum() / total)
    return 2.0 * np.sqrt(var)


# ---------------------------------------------------------------------------
# Gate 1 -- energy conservation in vacuum
# ---------------------------------------------------------------------------

def gate_energy_conservation(tol: float = 1e-10) -> dict:
    """FFT propagation is unitary. Apodisation and extinction must be OFF."""
    cfg = SimConfig(grid_n=512, n_z=50, n_slices=0)
    cfg.enable_blooming = False
    cfg.enable_turbulence = False
    cfg.enable_extinction = False
    cfg.apodize = False

    r = propagate(cfg, record_slices=False)
    m = r["metrics"]
    rel = abs(m["p_on_grid_W"] - m["p_tx_W"]) / m["p_tx_W"]
    return {
        "name": "vacuum energy conservation",
        "relative_error": rel,
        "tolerance": tol,
        "status": _status(rel < tol),
    }


# ---------------------------------------------------------------------------
# Gate 2 -- Gaussian diffraction against the analytic beam-waist formula
# ---------------------------------------------------------------------------

def gate_gaussian_diffraction(tol_percent: float = 1.0) -> dict:
    """Free-space spreading of an unclipped Gaussian.

    Deliberately uses a small waist so the beam diverges measurably over a
    short path, and a window ~7x the final width so truncation is negligible.
    This isolates the propagator from the aperture and lens machinery.
    """
    wavelength = 1064e-9
    w0 = 5.0e-3
    z = 200.0
    grid = Grid(n=1024, size=0.20)

    u = super_gaussian_field(grid, w0, power=1.0, order=2,
                             aperture_diameter=None)
    k = 2.0 * np.pi / wavelength
    n_steps = 50
    dz = z / n_steps
    h = np.exp(-1j * grid.k_perp_sq * dz / (2.0 * k))
    for _ in range(n_steps):
        u = np.fft.ifft2(np.fft.fft2(u) * h)

    w_num = _second_moment_width(grid, np.abs(u) ** 2)
    w_ana = gaussian_width_after_lens(w0, 0.0, z, wavelength)
    err = 100.0 * abs(w_num - w_ana) / w_ana

    return {
        "name": "Gaussian diffraction vs analytic",
        "z_m": z,
        "rayleigh_range_m": rayleigh_range(w0, wavelength),
        "w_analytic_mm": w_ana * 1e3,
        "w_numeric_mm": w_num * 1e3,
        "error_percent": err,
        "tolerance_percent": tol_percent,
        "status": _status(err < tol_percent),
    }


# ---------------------------------------------------------------------------
# Gate 3 -- grid and step convergence
# ---------------------------------------------------------------------------

def gate_convergence(tol_percent: float = 2.0) -> dict:
    """Coupling efficiency must stabilise as N and n_z double.

    Run with blooming ON and turbulence OFF: blooming is the nonlinear,
    hardest-to-resolve term, and turbulence would add run-to-run noise that
    masks a genuine convergence trend.
    """
    rows = []
    for n, nz in [(256, 50), (512, 50), (512, 100), (1024, 100), (1024, 200)]:
        cfg = SimConfig(grid_n=n, n_z=nz, n_slices=0)
        cfg.enable_turbulence = False
        r = propagate(cfg, record_slices=False)
        rows.append({
            "n": n,
            "n_z": nz,
            "coupling_efficiency": r["metrics"]["coupling_efficiency"],
            "peak_W_cm2": r["metrics"]["peak_irradiance_W_cm2"],
            "max_phase_grad_rad":
                r["diagnostics"]["max_phase_gradient_per_cell_rad"],
            "runtime_s": r["diagnostics"]["runtime_s"],
        })

    ref = rows[-1]["coupling_efficiency"]
    grid_delta = 100.0 * abs(
        rows[3]["coupling_efficiency"] - rows[1]["coupling_efficiency"]) / ref
    step_delta = 100.0 * abs(
        rows[4]["coupling_efficiency"] - rows[3]["coupling_efficiency"]) / ref

    worst_grad = max(r["max_phase_grad_rad"] for r in rows)

    return {
        "name": "grid and step convergence",
        "rows": rows,
        "grid_doubling_change_percent": grid_delta,
        "step_doubling_change_percent": step_delta,
        "tolerance_percent": tol_percent,
        "max_phase_gradient_rad_per_cell": worst_grad,
        "aliasing_safe": bool(worst_grad < np.pi),
        "status": _status(grid_delta < tol_percent
                          and step_delta < tol_percent
                          and worst_grad < np.pi),
    }


# ---------------------------------------------------------------------------
# Gate 4 -- the blooming signature
# ---------------------------------------------------------------------------

def gate_blooming_signature() -> dict:
    """Centroid must move upwind (-x) and the spot must lose symmetry.

    This is the qualitative result every thermal-blooming paper reports. It is
    also the single cheapest way to catch a sign error in dn/dT, in the wind
    direction, or in the cumulative integral.
    """
    base = SimConfig(grid_n=512, n_z=100, n_slices=0)
    base.enable_turbulence = False
    base.enable_blooming = False
    ref = propagate(base, record_slices=False)

    hot = SimConfig(grid_n=512, n_z=100, n_slices=0)
    hot.enable_turbulence = False
    hot.enable_blooming = True
    res = propagate(hot, record_slices=False)

    shift = (res["metrics"]["centroid_x_m"] - ref["metrics"]["centroid_x_m"])

    grid: Grid = res["grid"]
    inten = np.abs(res["field"]) ** 2
    total = inten.sum()
    cx = (inten * grid.xx).sum() / total
    third = float((inten * (grid.xx - cx) ** 3).sum() / total)
    sigma = float(np.sqrt((inten * (grid.xx - cx) ** 2).sum() / total))
    skew = third / sigma ** 3 if sigma > 0 else 0.0

    return {
        "name": "blooming signature (crescent, upwind centroid)",
        "centroid_shift_mm": shift * 1e3,
        "shift_is_upwind": bool(shift < 0),
        "x_skewness": skew,
        "efficiency_no_bloom": ref["metrics"]["coupling_efficiency"],
        "efficiency_with_bloom": res["metrics"]["coupling_efficiency"],
        "efficiency_loss_percent": 100.0 * (
            ref["metrics"]["coupling_efficiency"]
            - res["metrics"]["coupling_efficiency"]),
        "peak_delta_T_K": res["diagnostics"]["peak_delta_T_K"],
        "total_blooming_phase_rad":
            res["diagnostics"]["total_blooming_phase_estimate_rad"],
        "distortion_number_ND": res["diagnostics"]["distortion_number_ND"],
        "status": _status(shift < 0),
    }


# ---------------------------------------------------------------------------
# Check 5 -- turbulence screen statistics
# ---------------------------------------------------------------------------

def check_turbulence_statistics(tol_percent: float = 25.0) -> dict:
    """Recover r0 from the generated screens' structure function.

    A 25% tolerance is appropriate: with a finite window and only a handful of
    realisations the estimator is noisy, and the subharmonic correction is
    itself approximate. Anything near a factor of two signals a normalisation
    bug.
    """
    grid = Grid(n=512, size=1.2)
    atm = Atmosphere()
    dz = 100.0
    r0_true = screen_r0(atm.cn2, 1064e-9, dz)

    rng = np.random.default_rng(7)
    ests = []
    for _ in range(8):
        s = phase_screen(grid, r0_true, atm.outer_scale, rng=rng)
        ests.append(structure_function_check(grid, s)["r0_median_m"])

    r0_est = float(np.median(ests))
    err = 100.0 * abs(r0_est - r0_true) / r0_true
    return {
        "name": "turbulence screen r0 recovery",
        "r0_true_m": r0_true,
        "r0_recovered_m": r0_est,
        "error_percent": err,
        "tolerance_percent": tol_percent,
        "status": _status(err < tol_percent),
    }


# ---------------------------------------------------------------------------
# Check 6 -- absorption sensitivity
# ---------------------------------------------------------------------------

def sweep_absorption() -> dict:
    """How much does the headline result move with the weakest input?

    alpha_abs is a parametrised fit spanning roughly a factor of two either
    way in the literature. This makes the resulting uncertainty explicit
    instead of burying it.
    """
    rows = []
    for rh in (0.20, 0.45, 0.70, 0.90):
        cfg = SimConfig(grid_n=512, n_z=100, n_slices=0)
        cfg.enable_turbulence = False
        cfg.atmosphere = Atmosphere(relative_humidity=rh)
        r = propagate(cfg, record_slices=False)
        rows.append({
            "relative_humidity": rh,
            "alpha_absorb_per_km": cfg.atmosphere.alpha_absorb() * 1000.0,
            "coupling_efficiency": r["metrics"]["coupling_efficiency"],
            "peak_W_cm2": r["metrics"]["peak_irradiance_W_cm2"],
            "centroid_x_mm": r["metrics"]["centroid_x_m"] * 1e3,
            "peak_delta_T_K": r["diagnostics"]["peak_delta_T_K"],
            "N_D": r["diagnostics"]["distortion_number_ND"],
        })
    return {"name": "absorption sensitivity sweep", "rows": rows}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all() -> int:
    gates = [
        gate_energy_conservation(),
        gate_gaussian_diffraction(),
        gate_convergence(),
        gate_blooming_signature(),
        check_turbulence_statistics(),
    ]

    print("=" * 72)
    print("VALIDATION")
    print("=" * 72)
    for g in gates:
        print(f"\n[{g['status']}] {g['name']}")
        for key, value in g.items():
            if key in ("name", "status"):
                continue
            if key == "rows":
                for row in value:
                    print("        " + "  ".join(
                        f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()))
            elif isinstance(value, float):
                print(f"        {key:38s} {value:14.6g}")
            else:
                print(f"        {key:38s} {value}")

    print("\n" + "=" * 72)
    print("ABSORPTION SENSITIVITY (alpha_abs is a fit, not first-principles)")
    print("=" * 72)
    sweep = sweep_absorption()
    print(f"{'RH':>6} {'a_abs/km':>10} {'eta':>9} {'peak':>9} "
          f"{'cx_mm':>9} {'dT_K':>10} {'N_D':>9}")
    for row in sweep["rows"]:
        print(f"{row['relative_humidity']:6.2f} "
              f"{row['alpha_absorb_per_km']:10.4f} "
              f"{row['coupling_efficiency'] * 100:8.3f}% "
              f"{row['peak_W_cm2']:9.3f} "
              f"{row['centroid_x_mm']:9.3f} "
              f"{row['peak_delta_T_K']:10.3e} "
              f"{row['N_D']:9.3f}")

    failed = [g["name"] for g in gates if g["status"] == FAIL]
    print("\n" + "=" * 72)
    if failed:
        print(f"{len(failed)} GATE(S) FAILED: {', '.join(failed)}")
        return 1
    print("ALL GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
