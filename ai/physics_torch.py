"""Differentiable PyTorch mirror of sim/propagation.py.

Why this exists
---------------
The objective the controller must maximise -- captured power, derated by PV
string mismatch, penalised above the 10 W/cm^2 ceiling -- is a functional of
the receiver-plane field. Making the propagator differentiable lets the network
be trained by gradient descent THROUGH the physics, instead of regressing onto
labels produced by an offline optimiser. It also runs batched on the GPU.

This file is a reimplementation and therefore a liability: two propagators can
disagree. `validate_against_numpy()` is a hard gate that cross-checks it
against the validated NumPy engine in /sim. Nothing downstream is trustworthy
unless that gate passes.

Conventions are identical to /sim: field[..., iy, ix], wind toward +x, envelope
of U = u exp(ikz), so H(dz) = exp(-i k_perp^2 dz / 2k).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

W_PER_M2_TO_W_PER_CM2 = 1.0e-4


@dataclass
class TorchSetup:
    """Immutable per-run geometry, precomputed once and reused every step."""

    grid_n: int = 256
    grid_size: float = 1.2
    wavelength: float = 1064e-9
    range_m: float = 2000.0
    n_z: int = 40
    receiver_diameter: float = 0.30
    peak_ceiling_w_cm2: float = 10.0
    n_strings: int = 8
    cells_per_string: int = 8
    device: str = "cuda"
    dtype: torch.dtype = torch.float32


class TorchPropagator:
    """Batched, differentiable split-step Fourier propagator."""

    def __init__(self, setup: TorchSetup):
        self.s = setup
        # is_available() alone is not enough: with a CUDA driver installed but
        # no device visible (CUDA_VISIBLE_DEVICES="", a container or CI runner
        # with no GPU allocated) it returns True while device_count() is 0,
        # and every later .to("cuda") / torch.load fails. Require a device.
        has_gpu = torch.cuda.is_available() and torch.cuda.device_count() > 0
        dev = torch.device(setup.device if has_gpu else "cpu")
        self.device = dev
        n = setup.grid_n
        self.dx = setup.grid_size / n
        self.dz = setup.range_m / setup.n_z
        self.k = 2.0 * np.pi / setup.wavelength
        self.cell_area = self.dx * self.dx

        c = (torch.arange(n, device=dev, dtype=torch.float64)
             - n // 2) * self.dx
        yy, xx = torch.meshgrid(c, c, indexing="ij")     # [iy, ix]
        self.xx = xx
        self.yy = yy
        self.rr = torch.hypot(xx, yy)

        kx = 2.0 * np.pi * torch.fft.fftfreq(n, d=self.dx, device=dev,
                                             dtype=torch.float64)
        kyy, kxx = torch.meshgrid(kx, kx, indexing="ij")
        k_perp_sq = kxx ** 2 + kyy ** 2

        self.half_step = torch.exp(
            -1j * k_perp_sq * (0.5 * self.dz) / (2.0 * self.k)
        ).to(torch.complex64)

        self.apod = torch.exp(
            -(self.rr / (0.82 * 0.5 * setup.grid_size)) ** 16
        ).to(torch.float32)

        self.receiver_mask = (self.rr <= 0.5 * setup.receiver_diameter)

        # Central square window that exactly covers the receiver, for cell
        # tiling. Requires grid_size/receiver_diameter * n to be an integer
        # multiple of the cell count; asserted here rather than hoped for.
        span = int(round(setup.receiver_diameter / self.dx))
        if span % setup.cells_per_string != 0:
            raise ValueError(
                f"receiver spans {span} px, not divisible by "
                f"{setup.cells_per_string} cells; adjust grid_n or grid_size")
        self.span = span
        self.lo = n // 2 - span // 2
        self.hi = self.lo + span
        self.cell_px = span // setup.cells_per_string

        # Which tiled cells have their centre inside the circular array.
        cc = (torch.arange(setup.cells_per_string, device=dev,
                           dtype=torch.float64) + 0.5)
        cell_c = (cc - setup.cells_per_string / 2) * \
            (setup.receiver_diameter / setup.cells_per_string)
        cy, cx = torch.meshgrid(cell_c, cell_c, indexing="ij")
        self.cell_mask = (torch.hypot(cx, cy)
                          <= 0.5 * setup.receiver_diameter)

    # ------------------------------------------------------------------
    # Propagation
    # ------------------------------------------------------------------

    def propagate(self, u0: torch.Tensor, screens: torch.Tensor | None,
                  bloom_coeff: torch.Tensor | None,
                  extinction: torch.Tensor,
                  screen_steps: list[int] | None = None) -> torch.Tensor:
        """Propagate a batch of transmit fields to the receiver plane.

        u0            complex64 [B, N, N]   transmit field, W/m^2 when squared
        screens       float32   [B, S, N, N] turbulence screens, radians
        bloom_coeff   float32   [B]          k * dn/dT * alpha / (rho cp v)
                                             (negative); None disables blooming
        extinction    float32   [B]          amplitude factor per HALF slab
        screen_steps  which z-steps carry a screen
        """
        s = self.s
        u = u0
        b = u.shape[0]
        step_to_screen: dict[int, int] = {}
        if screens is not None and screen_steps is not None:
            step_to_screen = {st: i for i, st in enumerate(screen_steps)}

        ext = extinction.view(b, 1, 1).to(torch.complex64)

        for step in range(s.n_z):
            u = torch.fft.ifft2(torch.fft.fft2(u) * self.half_step)

            phase = None
            if bloom_coeff is not None:
                irr = (u.real ** 2 + u.imag ** 2)
                # cumulative trapezoid along +x (last axis)
                cum = self.dx * (torch.cumsum(irr, dim=-1)
                                 - 0.5 * irr[..., 0:1] - 0.5 * irr)
                phase = bloom_coeff.view(b, 1, 1) * cum * self.dz

            if step in step_to_screen:
                sc = screens[:, step_to_screen[step]]
                phase = sc if phase is None else phase + sc

            if phase is not None:
                u = u * torch.exp(1j * phase.to(torch.float32))

            u = u * ext
            u = torch.fft.ifft2(torch.fft.fft2(u) * self.half_step)
            u = u * self.apod

        return u

    # ------------------------------------------------------------------
    # Receiver-plane metrics (differentiable where it matters)
    # ------------------------------------------------------------------

    def cell_means(self, irradiance: torch.Tensor) -> torch.Tensor:
        """Mean irradiance per PV cell, [B, n_strings, cells_per_string]."""
        sub = irradiance[:, self.lo:self.hi, self.lo:self.hi].unsqueeze(1)
        pooled = F.avg_pool2d(sub, kernel_size=self.cell_px)
        return pooled.squeeze(1)

    def metrics(self, u: torch.Tensor, p_tx: torch.Tensor,
                soft: bool = False, soft_tau: float = 0.05) -> dict:
        """Receiver metrics. `soft` replaces min() with a smooth soft-min.

        The hard min has a gradient that touches one cell per string, which
        makes training jumpy. The soft-min spreads gradient across the dim
        cells while converging to the true min as tau -> 0. Reported numbers
        always use the hard min; only the training loss uses the soft one.
        """
        s = self.s
        irr = (u.real ** 2 + u.imag ** 2)                    # W/m^2
        b = irr.shape[0]

        mask = self.receiver_mask.unsqueeze(0)
        captured = (irr * mask).sum(dim=(-2, -1)) * self.cell_area
        on_grid = irr.sum(dim=(-2, -1)) * self.cell_area

        irr_cm2 = irr * W_PER_M2_TO_W_PER_CM2
        masked_cm2 = torch.where(mask, irr_cm2,
                                 torch.zeros_like(irr_cm2))
        peak_cm2 = masked_cm2.flatten(1).max(dim=1).values

        # Mean of the hottest k pixels. The true max has a gradient that
        # touches exactly ONE pixel per sample, so a max-based penalty lets an
        # optimiser relocate a hot spot instead of removing it -- raising the
        # weight 10x then changes almost nothing. Averaging the top k spreads
        # the gradient over the whole hot tail and actually suppresses it.
        k_top = max(8, int(0.02 * int(mask.sum())))
        topk_cm2 = masked_cm2.flatten(1).topk(k_top, dim=1).values.mean(dim=1)

        cells = self.cell_means(irr)                          # [B, ns, cps]
        cm = self.cell_mask.unsqueeze(0)
        big = cells.max().detach() + 1.0
        cells_in = torch.where(cm, cells, big * torch.ones_like(cells))

        if soft:
            # soft-min over each string: -tau * logsumexp(-x/tau)
            scale = cells_in.mean().detach().clamp(min=1e-12)
            tau = soft_tau * scale
            string_min = -tau * torch.logsumexp(-cells_in / tau, dim=-1)
        else:
            string_min = cells_in.min(dim=-1).values           # [B, ns]

        # cm is already [1, ns, cps]; summing the last axis gives [1, ns].
        n_in = cm.sum(dim=-1).to(cells.dtype).expand(b, -1)    # cells per string
        numer = (string_min * n_in).sum(dim=-1)
        denom = (cells * cm).sum(dim=(-2, -1)).clamp(min=1e-30)
        mismatch = numer / denom

        ceiling = s.peak_ceiling_w_cm2
        over = torch.clamp(masked_cm2 - ceiling, min=0.0)
        over_energy = (over ** 2).sum(dim=(-2, -1)) * self.cell_area

        return {
            "captured_W": captured,
            "on_grid_W": on_grid,
            "coupling_efficiency": captured / p_tx,
            "peak_W_cm2": peak_cm2,
            "topk_peak_W_cm2": topk_cm2,
            "mean_W_cm2": captured / (np.pi * (0.5 * s.receiver_diameter) ** 2
                                      * 1e4),
            "string_mismatch": mismatch,
            "ceiling_overshoot": over_energy,
            "delivered_proxy_W": captured * mismatch,
        }


# ---------------------------------------------------------------------------
# Cross-validation gate against the NumPy engine
# ---------------------------------------------------------------------------

def validate_against_numpy(tol_percent: float = 1.0, verbose: bool = True
                           ) -> dict:
    """Run the same physical case through both engines and compare.

    Uses float32 on the torch side against float64 on the NumPy side, so
    perfect agreement is not expected; a 1% tolerance on coupling efficiency
    is a meaningful check that the two implement the same physics.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from sim.constants import Atmosphere
    from sim.grid import Grid
    from sim.propagation import SimConfig, propagate
    from sim.source import make_transmit_field, solve_focus_for_spot
    from sim.turbulence import phase_screen, screen_r0

    grid_n, n_z, n_screens = 256, 40, 10
    atm = Atmosphere()
    cfg = SimConfig(grid_n=grid_n, n_z=n_z, n_screens=n_screens, n_slices=0,
                    seed=99)
    cfg.beam.sg_order = 6

    np_result = propagate(cfg, record_slices=False)
    np_m = np_result["metrics"]

    # -- rebuild the identical case on the torch side -------------------
    setup = TorchSetup(grid_n=grid_n, n_z=n_z,
                       grid_size=cfg.grid_size, range_m=cfg.range_m)
    prop = TorchPropagator(setup)

    grid = Grid(n=grid_n, size=cfg.grid_size)
    f = solve_focus_for_spot(cfg.beam.w0, cfg.beam.target_spot_w,
                             cfg.range_m, cfg.beam.wavelength)
    u0 = make_transmit_field(grid, cfg.beam.wavelength, cfg.beam.power,
                             cfg.beam.w0, order=cfg.beam.sg_order,
                             aperture_diameter=cfg.beam.tx_aperture,
                             focal_length=f)
    p_tx = grid.total_power(u0)

    rng = np.random.default_rng(cfg.seed)
    dz_screen = cfg.range_m / n_screens
    r0 = screen_r0(atm.cn2, cfg.beam.wavelength, dz_screen)
    stride = max(1, n_z // n_screens)
    steps, screens = [], []
    for i in range(n_screens):
        steps.append(min(i * stride, n_z - 1))
        screens.append(phase_screen(grid, r0, atm.outer_scale, rng=rng))

    dev = prop.device
    u0_t = torch.from_numpy(u0).to(torch.complex64).unsqueeze(0).to(dev)
    sc_t = torch.from_numpy(np.stack(screens)).to(torch.float32)\
        .unsqueeze(0).to(dev)

    k = 2.0 * np.pi / cfg.beam.wavelength
    bloom = k * atm.dn_dt(cfg.beam.wavelength) * atm.alpha_absorb() \
        / (atm.rho_cp() * atm.wind_speed)
    bloom_t = torch.tensor([bloom], dtype=torch.float32, device=dev)
    ext_t = torch.tensor([np.exp(-0.5 * atm.alpha_total() * prop.dz)],
                         dtype=torch.float32, device=dev)
    p_tx_t = torch.tensor([p_tx], dtype=torch.float32, device=dev)

    u = prop.propagate(u0_t, sc_t, bloom_t, ext_t, steps)
    t_m = prop.metrics(u, p_tx_t)

    def pct(a: float, b: float) -> float:
        return 100.0 * abs(a - b) / abs(b) if b != 0 else float("inf")

    comparison = {
        "coupling_efficiency": (float(t_m["coupling_efficiency"][0]),
                                np_m["coupling_efficiency"]),
        "peak_W_cm2": (float(t_m["peak_W_cm2"][0]),
                       np_m["peak_irradiance_W_cm2"]),
        "mean_W_cm2": (float(t_m["mean_W_cm2"][0]),
                       np_m["mean_irradiance_W_cm2"]),
        "string_mismatch": (float(t_m["string_mismatch"][0]),
                            np_m["string_mismatch_factor"]),
    }
    errors = {k2: pct(v[0], v[1]) for k2, v in comparison.items()}
    worst = max(errors.values())

    if verbose:
        print(f"{'quantity':22s} {'torch':>12} {'numpy':>12} {'err %':>9}")
        for key, (tv, nv) in comparison.items():
            print(f"{key:22s} {tv:12.5f} {nv:12.5f} {errors[key]:9.4f}")
        print(f"\nworst error {worst:.4f}%  tolerance {tol_percent}%  "
              f"-> {'PASS' if worst < tol_percent else 'FAIL'}")
        print(f"device: {prop.device}")

    return {
        "name": "torch propagator vs numpy engine",
        "comparison": comparison,
        "errors_percent": errors,
        "worst_error_percent": worst,
        "tolerance_percent": tol_percent,
        "status": "PASS" if worst < tol_percent else "FAIL",
    }


if __name__ == "__main__":
    r = validate_against_numpy()
    raise SystemExit(0 if r["status"] == "PASS" else 1)
