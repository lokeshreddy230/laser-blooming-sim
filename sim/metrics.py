"""Receiver-plane figures of merit for optical power beaming.

The objective of this system is NOT peak irradiance. It is the fraction of
transmitted power captured by a 30 cm PV array, subject to a hard peak-irradiance
ceiling and a uniformity requirement. A tightly focused spot scores terribly
here: it violates the ceiling by orders of magnitude and current-starves every
PV string it does not illuminate.

All irradiances are reported in W/cm^2 because that is the unit CPV datasheets
use for damage thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .grid import Grid

W_PER_M2_TO_W_PER_CM2 = 1.0e-4


@dataclass
class ReceiverSpec:
    """Geometry and limits of the UAV photovoltaic receiver."""

    diameter: float = 0.30              # m
    peak_ceiling_w_cm2: float = 10.0    # hard damage limit
    target_mean_w_cm2: float = 4.0      # middle of the 3-5 W/cm^2 band
    acceptance_half_angle_deg: float = 15.0
    n_strings: int = 8                  # series-wired cell strings across array
    cells_per_string: int = 8

    @property
    def area_m2(self) -> float:
        return np.pi * (0.5 * self.diameter) ** 2

    @property
    def area_cm2(self) -> float:
        return self.area_m2 * 1e4


# ---------------------------------------------------------------------------
# PV string mismatch  (SIMPLIFIED electrical model -- flagged in the brief)
# ---------------------------------------------------------------------------

def string_mismatch_factor(grid: Grid, irradiance_w_m2: np.ndarray,
                           spec: ReceiverSpec) -> float:
    """Electrical derating from non-uniform illumination, in [0, 1].

    Series-connected PV cells are current-limited by their least-illuminated
    member. We tile the array into `n_strings` x `cells_per_string` cells,
    keep the cells whose centres fall inside the circular aperture, and model
    each row as one series string whose current is set by its dimmest cell.

    factor = sum_strings(n_cells * min_cell_irradiance) / sum_cells(irradiance)

    1.0 means perfectly uniform illumination and no mismatch loss. This is a
    first-order model: it ignores bypass diodes, cell I-V curves, temperature
    coefficients and partial-shading recovery. It is a useful relative
    indicator, not an electrical prediction.

    Tiling is done by INTEGER PIXEL BLOCKS on the central square window that
    covers the receiver, not by coordinate comparison. This matters: the torch
    mirror in /ai pools the same way, and a coordinate-based tiling lets a
    single boundary pixel drift between cells, which moves a `min` by over 1%
    and makes the two engines disagree for no physical reason.
    """
    r = 0.5 * spec.diameter
    span = int(round(spec.diameter / grid.dx))
    if span % spec.cells_per_string != 0 or span % spec.n_strings != 0:
        raise ValueError(
            f"receiver spans {span} px, not divisible by "
            f"{spec.n_strings}x{spec.cells_per_string} cells; "
            "adjust grid.n or grid.size")

    lo = grid.n // 2 - span // 2
    sub = irradiance_w_m2[lo:lo + span, lo:lo + span]
    cells = sub.reshape(spec.n_strings, span // spec.n_strings,
                        spec.cells_per_string,
                        span // spec.cells_per_string).mean(axis=(1, 3))

    # Cell centres, to decide which tiles lie inside the circular array.
    idx = (np.arange(spec.cells_per_string) + 0.5)
    cell_c = (idx - spec.cells_per_string / 2) * (spec.diameter
                                                  / spec.cells_per_string)
    cx, cy = np.meshgrid(cell_c, cell_c, indexing="xy")
    inside = np.hypot(cx, cy) <= r

    if not inside.any():
        return 0.0

    big = cells.max() + 1.0
    cells_in = np.where(inside, cells, big)
    string_min = cells_in.min(axis=1)              # per series string
    n_in = inside.sum(axis=1)

    numerator = float(np.sum(string_min * n_in))
    denominator = float(np.sum(cells * inside))
    if denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)


# ---------------------------------------------------------------------------
# Main metric bundle
# ---------------------------------------------------------------------------

def receiver_metrics(grid: Grid, field: np.ndarray, p_tx: float,
                     spec: ReceiverSpec | None = None) -> dict:
    """Compute every receiver-plane figure of merit from a complex field."""
    spec = spec or ReceiverSpec()

    irradiance = np.abs(field) ** 2                 # W/m^2
    irr_cm2 = irradiance * W_PER_M2_TO_W_PER_CM2    # W/cm^2
    mask = grid.circular_mask(spec.diameter)

    p_captured = float(np.sum(irradiance[mask]) * grid.cell_area)
    p_on_grid = grid.total_power(field)

    peak_cm2 = float(irr_cm2[mask].max()) if mask.any() else 0.0
    mean_cm2 = p_captured / spec.area_cm2

    over = irr_cm2[mask] > spec.peak_ceiling_w_cm2
    over_fraction = float(over.mean()) if mask.any() else 0.0

    # Intensity centroid over the whole grid: the blooming signature lives here.
    total = float(np.sum(irradiance))
    if total > 0.0:
        cx = float(np.sum(irradiance * grid.xx) / total)
        cy = float(np.sum(irradiance * grid.yy) / total)
        var_x = float(np.sum(irradiance * (grid.xx - cx) ** 2) / total)
        var_y = float(np.sum(irradiance * (grid.yy - cy) ** 2) / total)
    else:
        cx = cy = var_x = var_y = 0.0

    inside = irr_cm2[mask]
    rms_nonuniformity = (float(inside.std() / inside.mean())
                         if mask.any() and inside.mean() > 0 else 0.0)

    return {
        "coupling_efficiency": p_captured / p_tx if p_tx > 0 else 0.0,
        "p_captured_W": p_captured,
        "p_tx_W": p_tx,
        "p_on_grid_W": p_on_grid,
        "atmospheric_transmission": p_on_grid / p_tx if p_tx > 0 else 0.0,
        "spill_fraction": ((p_on_grid - p_captured) / p_tx) if p_tx > 0 else 0.0,

        "peak_irradiance_W_cm2": peak_cm2,
        "mean_irradiance_W_cm2": mean_cm2,
        "peak_to_average_ratio": (peak_cm2 / mean_cm2) if mean_cm2 > 0 else 0.0,
        "rms_nonuniformity": rms_nonuniformity,
        "ceiling_W_cm2": spec.peak_ceiling_w_cm2,
        "ceiling_violated": bool(peak_cm2 > spec.peak_ceiling_w_cm2),
        "area_fraction_over_ceiling": over_fraction,

        "string_mismatch_factor": string_mismatch_factor(grid, irradiance, spec),

        "centroid_x_m": cx,
        "centroid_y_m": cy,
        "second_moment_width_x_m": float(np.sqrt(var_x)),
        "second_moment_width_y_m": float(np.sqrt(var_y)),
    }


def delivered_electrical_proxy(metrics: dict) -> float:
    """Single scalar the controller can maximise, in watts.

    Captured optical power derated by string mismatch, and zeroed-out in
    proportion to any ceiling violation. This is deliberately NOT peak
    irradiance -- driving peak irradiance up past the ceiling destroys the
    receiver and is penalised here, not rewarded.
    """
    usable = metrics["p_captured_W"] * metrics["string_mismatch_factor"]
    if metrics["ceiling_violated"]:
        excess = metrics["peak_irradiance_W_cm2"] / metrics["ceiling_W_cm2"]
        usable /= excess ** 2
    return float(usable)


def summarise(metrics: dict) -> str:
    """One-screen human-readable report."""
    return "\n".join([
        f"  coupling efficiency   {metrics['coupling_efficiency'] * 100:8.3f} %",
        f"  power captured        {metrics['p_captured_W'] / 1000:8.3f} kW",
        f"  atmos. transmission   {metrics['atmospheric_transmission'] * 100:8.3f} %",
        f"  spill past receiver   {metrics['spill_fraction'] * 100:8.3f} %",
        f"  peak irradiance       {metrics['peak_irradiance_W_cm2']:8.3f} W/cm^2"
        f"   (ceiling {metrics['ceiling_W_cm2']:.1f})",
        f"  mean irradiance       {metrics['mean_irradiance_W_cm2']:8.3f} W/cm^2",
        f"  peak / average        {metrics['peak_to_average_ratio']:8.3f}",
        f"  rms non-uniformity    {metrics['rms_nonuniformity']:8.3f}",
        f"  string mismatch       {metrics['string_mismatch_factor']:8.3f}",
        f"  centroid x            {metrics['centroid_x_m'] * 1e3:8.3f} mm",
        f"  ceiling violated      {str(metrics['ceiling_violated']):>8}",
    ])
