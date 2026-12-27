"""Conventional adaptive optics baseline: beacon phase conjugation.

Architecture
------------
A 1550 nm beacon on the UAV, co-located with the PV array centre, propagates
down through the same atmosphere to the ground telescope. A Shack-Hartmann
sensor measures its wavefront SLOPES, those are reconstructed onto the 32 DM
modes, and the conjugate is applied to the outgoing 1064 nm beam. The loop is a
leaky integrator, which is what essentially every fielded AO system runs.

Three pieces of physics this model takes seriously
--------------------------------------------------
1. **Slope-based sensing, not phase.** A Shack-Hartmann measures local tilt,
   which is why real systems have no 2-pi ambiguity. We measure the wrap-free
   local wavevector Im(grad u / u) and least-squares fit Zernike gradients to
   it. Fitting unwrapped phase instead would quietly cheat around branch points.

2. **Wavelength scaling.** Phase goes as 1/lambda for a given optical path, so
   a path measured at 1550 nm corresponds to (1550/1064) = 1.457x as much phase
   at the beam wavelength. Forgetting this under-corrects by 31%.

3. **Blooming is not reciprocal in the loop sense.** Turbulence is a frozen
   external medium, so conjugation works on it. The thermal channel, by
   contrast, is CREATED by the high-power beam: correcting the beam reshapes
   the heating, which changes what needs correcting. That feedback is the
   origin of phase compensation instability (PCI). The loop below is iterated
   so that this feedback actually happens rather than being assumed away; at
   N_D = 0.53 it should converge, and `history` lets divergence be seen if it
   does not.

Deliberately optimistic
-----------------------
Slopes are measured at full grid resolution with no photon or read noise, and
there is no loop delay, no anisoplanatism between the beacon and the beam path,
and no DM temporal lag. This makes the baseline STRONGER than a real system,
which is the honest direction to err: a learned controller should have to beat
a good classical loop, not a strawman.
"""

from __future__ import annotations

import numpy as np
import torch

from .physics_torch import TorchPropagator, TorchSetup
from .zernike import DeformableMirror

BEACON_WAVELENGTH = 1550e-9

# Beacon emitter waist at the UAV. This is a FIRST-ORDER DESIGN PARAMETER, not
# a detail. A near-point beacon (w0 <= 20 mm) samples a narrow pencil of air at
# the UAV end while the 17.8 cm beam samples a wide column there, so the two
# paths see different turbulence -- the cone effect / focal anisoplanatism. It
# also scintillates heavily over 2 km, filling the pupil with branch points
# where the wavefront is undefined. Measured against the true path aberration:
#
#     beacon w0    correlation    regression slope
#       5 mm         -0.09            -0.08      unusable
#      20 mm         -0.08            -0.02      unusable
#      50 mm          0.07             0.00      unusable
#      90 mm          0.94             0.94      near-unbiased
#     150 mm          0.92             1.85      biased (clipped by aperture)
#
# 90 mm is the reciprocity-matched choice: an 18 cm emitter at the UAV
# diverging to overfill the 30 cm ground aperture is the reverse of the beam
# going 30 cm -> 17.8 cm. Classical phase conjugation is only viable with an
# extended beacon of roughly this size.
BEACON_W0 = 0.09


class SlopeReconstructor:
    """Intensity-weighted least-squares Zernike reconstruction from slopes.

    The local wavefront gradient is Im(grad u / u), but that divides by a field
    which has genuine near-nulls at branch points, where it returns enormous
    spurious slopes. Instead we use the identity

        |u|^2 * grad(phase) = Im(conj(u) * grad u)

    and solve the least-squares problem WEIGHTED by |u|^2. No division occurs
    anywhere, and the weighting is not a numerical trick: a real Shack-Hartmann
    centroids each subaperture's intensity, so dim subapertures genuinely carry
    less information and low-flux ones are discarded outright. An unweighted
    fit would let empty regions of the pupil dominate the reconstruction.
    """

    def __init__(self, dm: DeformableMirror, dx: float,
                 min_flux_fraction: float = 0.01):
        self.dm = dm
        self.mask = dm.mask
        self.min_flux_fraction = min_flux_fraction
        n_modes = dm.n_modes

        gx = np.empty_like(dm.basis)
        gy = np.empty_like(dm.basis)
        for m in range(n_modes):
            gy[m], gx[m] = np.gradient(dm.basis[m], dx, dx)

        sel = self.mask
        self.gx = np.stack([gx[m][sel] for m in range(n_modes)], axis=0)
        self.gy = np.stack([gy[m][sel] for m in range(n_modes)], axis=0)
        self.n_modes = n_modes

    def reconstruct(self, field: np.ndarray, dx: float) -> np.ndarray:
        """Return Zernike coefficients (radians) of the measured wavefront."""
        sel = self.mask
        u = field
        gy_u, gx_u = np.gradient(u, dx, dx)

        intensity = (np.abs(u) ** 2)[sel]
        i_max = intensity.max()
        if i_max <= 0.0:
            return np.zeros(self.n_modes)

        # Weights and weighted slopes must share the SAME normalisation and
        # the SAME flux cut, or the solution is scaled by an arbitrary factor.
        w = intensity / i_max
        keep = w >= self.min_flux_fraction
        w = np.where(keep, w, 0.0)

        # w * d(phase)/dx = Im(conj(u) du/dx) / i_max, with no division by u
        wsx = np.where(keep, np.imag(np.conj(u) * gx_u)[sel] / i_max, 0.0)
        wsy = np.where(keep, np.imag(np.conj(u) * gy_u)[sel] / i_max, 0.0)

        ata = (np.einsum("mp,p,np->mn", self.gx, w, self.gx)
               + np.einsum("mp,p,np->mn", self.gy, w, self.gy))
        atb = self.gx @ wsx + self.gy @ wsy

        # Tikhonov floor so poorly illuminated modes cannot blow up.
        reg = 1e-6 * np.trace(ata) / self.n_modes
        return np.linalg.solve(ata + reg * np.eye(self.n_modes), atb)


def _beacon_pupil_field(beacon_prop: TorchPropagator,
                        grid_n: int, dx: float,
                        screens: np.ndarray, screen_steps: list[int],
                        bloom_opd: np.ndarray | None,
                        beacon_w0: float = BEACON_W0) -> np.ndarray:
    """Propagate the beacon from the UAV down to the ground pupil.

    `screens` are the turbulence screens in UPLINK order; the beacon traverses
    them in reverse. `bloom_opd` is the per-step optical path difference
    (metres) dug by the high-power beam, which the beacon also sees -- scaled
    to 1550 nm inside this function.

    Beacon waist defaults to BEACON_W0; see the note at the top of this module
    for why a point-like beacon does not work here.
    """
    dev = beacon_prop.device
    c = (np.arange(grid_n) - grid_n // 2) * dx
    xx, yy = np.meshgrid(c, c, indexing="xy")
    rr = np.hypot(xx, yy)
    u = np.exp(-(rr / beacon_w0) ** 2).astype(np.complex64)
    u /= np.sqrt((np.abs(u) ** 2).sum() * dx * dx)

    # Downlink step j corresponds to uplink step (n_z - 1 - j), so a screen
    # sitting at uplink step `st` is met at downlink step `n_z - 1 - st`.
    # argsort of those downlink positions ALREADY yields the screen indices in
    # the order the beacon meets them (nearest the UAV first, i.e. 7,6,...,0).
    #
    # BUGFIX: this previously applied an extra [::-1] after the argsort, which
    # reversed an already-reversed list and made the beacon traverse the
    # screens 0,1,...,7 -- the same order as the uplink. The return path was
    # therefore not a return path at all, and every wavefront measurement
    # (both the AO baseline's and the network's input) was taken through the
    # wrong atmosphere. `gate_beacon_reverse_order` in sim/validate.py pins
    # this down so it cannot regress.
    n_z = beacon_prop.s.n_z
    rev_steps = [n_z - 1 - st for st in screen_steps]
    order = np.argsort(rev_steps)
    screens_rev = screens[order].copy()
    steps_rev = sorted(rev_steps)

    k_beacon = 2.0 * np.pi / BEACON_WAVELENGTH
    sc = screens_rev * (1064e-9 / BEACON_WAVELENGTH)   # phase scales as 1/lambda

    sc_t = torch.from_numpy(np.ascontiguousarray(sc)).to(torch.float32)\
        .unsqueeze(0).to(dev)
    u_t = torch.from_numpy(u).to(torch.complex64).unsqueeze(0).to(dev)
    ext_t = torch.ones(1, dtype=torch.float32, device=dev)

    if bloom_opd is not None:
        extra = torch.from_numpy(
            (bloom_opd[::-1] * k_beacon).astype(np.float32)
        ).unsqueeze(0).to(dev)
        u_out = _propagate_with_dense_phase(beacon_prop, u_t, sc_t, steps_rev,
                                           extra, ext_t)
    else:
        u_out = beacon_prop.propagate(u_t, sc_t, None, ext_t, steps_rev)

    return u_out[0].detach().cpu().numpy()


def _propagate_with_dense_phase(prop: TorchPropagator, u: torch.Tensor,
                                screens: torch.Tensor, steps: list[int],
                                dense_phase: torch.Tensor,
                                extinction: torch.Tensor) -> torch.Tensor:
    """Propagate with a precomputed per-step phase screen on every step."""
    s = prop.s
    mapping = {st: i for i, st in enumerate(steps)}
    ext = extinction.view(-1, 1, 1).to(torch.complex64)
    for step in range(s.n_z):
        u = torch.fft.ifft2(torch.fft.fft2(u) * prop.half_step)
        phase = dense_phase[:, step]
        if step in mapping:
            phase = phase + screens[:, mapping[step]]
        u = u * torch.exp(1j * phase.to(torch.float32))
        u = u * ext
        u = torch.fft.ifft2(torch.fft.fft2(u) * prop.half_step)
        u = u * prop.apod
    return u


def uplink_with_bloom_record(prop: TorchPropagator, u0: torch.Tensor,
                             screens: torch.Tensor, bloom_coeff: float,
                             extinction: torch.Tensor,
                             screen_steps: list[int]
                             ) -> tuple[torch.Tensor, np.ndarray]:
    """Uplink propagation that also records the blooming OPD at each step."""
    s = prop.s
    mapping = {st: i for i, st in enumerate(screen_steps)}
    ext = extinction.view(-1, 1, 1).to(torch.complex64)
    k_beam = prop.k
    opd = np.empty((s.n_z, s.grid_n, s.grid_n), dtype=np.float32)

    u = u0
    for step in range(s.n_z):
        u = torch.fft.ifft2(torch.fft.fft2(u) * prop.half_step)

        irr = (u.real ** 2 + u.imag ** 2)
        cum = prop.dx * (torch.cumsum(irr, dim=-1)
                         - 0.5 * irr[..., 0:1] - 0.5 * irr)
        phase = bloom_coeff * cum * prop.dz
        opd[step] = (phase[0] / k_beam).detach().cpu().numpy()

        if step in mapping:
            phase = phase + screens[:, mapping[step]]

        u = u * torch.exp(1j * phase.to(torch.float32))
        u = u * ext
        u = torch.fft.ifft2(torch.fft.fft2(u) * prop.half_step)
        u = u * prop.apod

    return u, opd


def beacon_reference(beacon_prop: TorchPropagator, grid_n: int, dx: float,
                     n_screens: int, screen_steps: list[int],
                     dm: DeformableMirror,
                     reconstructor: SlopeReconstructor) -> np.ndarray:
    """Reconstructed beacon modes with NO atmosphere: the geometric offset.

    The beacon is a finite-range source, so its wavefront arrives at the ground
    pupil with real curvature -- about 1.09 rad of Noll defocus in this geometry,
    with every other mode at zero. That is focal anisoplanatism (the "cone
    effect"), not turbulence, and conjugating it would defocus the uplink and
    destroy the deliberately-sized 17.8 cm delivery spot.

    Every fielded AO system calibrates this out against a reference source.
    Subtracting this vector is that calibration. Without it the AO baseline is
    sabotaged by a constant error and the comparison against a learned
    controller becomes meaningless.
    """
    zero = np.zeros((n_screens, grid_n, grid_n), dtype=np.float32)
    pupil = _beacon_pupil_field(beacon_prop, grid_n, dx, zero, screen_steps,
                                None)
    return reconstructor.reconstruct(pupil, dx)


def phase_conjugation_command(prop: TorchPropagator,
                              beacon_prop: TorchPropagator,
                              u0_clean: np.ndarray,
                              screens: np.ndarray, screen_steps: list[int],
                              bloom_coeff: float,
                              extinction_half: float,
                              dm: DeformableMirror,
                              reconstructor: SlopeReconstructor,
                              n_iter: int = 6, gain: float = 0.6,
                              leak: float = 0.02,
                              include_blooming: bool = True,
                              reference: np.ndarray | None = None
                              ) -> tuple[np.ndarray, list[float]]:
    """Closed-loop leaky integrator on beacon slopes. Returns (coeffs, history).

    `history` holds the RMS of the reconstructed residual each iteration, so a
    diverging loop (PCI) is visible rather than hidden behind a final number.
    """
    dev = prop.device
    dx = prop.dx
    n = prop.s.grid_n
    scale = BEACON_WAVELENGTH / 1064e-9       # measured-at-1550 -> beam phase

    a = np.zeros(dm.n_modes, dtype=np.float64)
    history: list[float] = []

    sc_t = torch.from_numpy(screens).to(torch.float32).unsqueeze(0).to(dev)
    ext_t = torch.tensor([extinction_half], dtype=torch.float32, device=dev)

    for _ in range(n_iter):
        dm_phase = dm.phase(a)
        u0 = (u0_clean * np.exp(1j * dm_phase)).astype(np.complex64)
        u0_t = torch.from_numpy(u0).unsqueeze(0).to(dev)

        bloom_opd = None
        if include_blooming:
            _, bloom_opd = uplink_with_bloom_record(
                prop, u0_t, sc_t, bloom_coeff, ext_t, screen_steps)

        pupil = _beacon_pupil_field(beacon_prop, n, dx, screens, screen_steps,
                                    bloom_opd)

        raw = reconstructor.reconstruct(pupil, dx)
        if reference is not None:
            raw = raw - reference            # remove beacon geometric curvature
        measured = raw * scale
        # The WFS sees the atmosphere only (beacon does not reflect off the DM
        # in this model), so the residual the loop must null is measured + a.
        residual = measured + a
        history.append(float(np.sqrt(np.mean(residual ** 2))))
        a = (1.0 - leak) * a - gain * residual

    return a, history
