"""How sensitive are per-sample PEAK irradiances to grid resolution?

The validation suite shows coupling efficiency converging to <0.02% between
N=512 and N=1024, but that is an aperture-integrated quantity. The ceiling
metric is a single-pixel PEAK, set by one turbulent speckle, and a peak is far
more sensitive to sampling than an integral. This script measures how much
those peaks -- and the ceiling breach classifications they drive -- move when
the controller benchmark's N=256 grid is doubled to N=512.

Only the transverse grid changes: n_z stays at 40, and the 512 screens are
Fourier-upsampled from the stored 256 screens, which adds no spatial frequency
the original lacked. Any shift is therefore a sampling effect, not a different
atmosphere. Commands (Zernike coefficients) are grid-independent; the AO
closed-loop command is computed once at N=256, as in the benchmark.

    python -m ai.grid_peak_sensitivity            # writes the replay file
    python -m ai.grid_peak_sensitivity --overwrite-archive

A normal run writes docs/grid_peak_sensitivity_replay.json (gitignored) and
never touches the committed docs/grid_peak_sensitivity.json, which backs the
grid-sensitivity table in the technical brief. --overwrite-archive replaces
that file deliberately.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import torch

from sim.grid import Grid

from .baseline import (BEACON_WAVELENGTH, SlopeReconstructor,
                       beacon_reference, phase_conjugation_command)
from .controller import ensure_splits, load_checkpoint, run_batch
from .dataset import TX_APERTURE, build_transmit_field, load
from .export_case import _resample_screen
from .physics_torch import TorchPropagator, TorchSetup
from .zernike import DeformableMirror

CEILING = 10.0
DOCS = Path(__file__).resolve().parent.parent / "docs"
ARCHIVE = DOCS / "grid_peak_sensitivity.json"          # backs the brief
REPLAY = DOCS / "grid_peak_sensitivity_replay.json"    # default output


def commands(tag: str, split: str) -> tuple[dict, dict, dict]:
    setup = TorchSetup(grid_n=256, n_z=40)
    prop = TorchPropagator(setup)
    dev = prop.device
    model, stats, meta = load_checkpoint(tag, dev)
    ensure_splits(setup, (split,), meta["power_W"], meta["ds_tag"])
    b = load(f"ds_{split}{meta['ds_tag']}")

    f_n = torch.from_numpy((b["features"] - stats["feat_mean"])
                           / stats["feat_std"]).to(torch.float32).to(dev)
    w_n = torch.from_numpy((b["wfs"] - stats["wfs_mean"])
                           / stats["wfs_std"]).to(torch.float32).to(dev)
    w_r = torch.from_numpy(b["wfs"]).to(torch.float32).to(dev)
    with torch.no_grad():
        learned = model(f_n, w_n, w_r).cpu().numpy()

    dm = DeformableMirror(256, 1.2, TX_APERTURE)
    recon = SlopeReconstructor(dm, prop.dx)
    beacon = TorchPropagator(
        TorchSetup(**{**setup.__dict__, "wavelength": BEACON_WAVELENGTH}))
    ref = beacon_reference(beacon, 256, prop.dx, b["screens"].shape[1],
                           b["screen_steps"], dm, recon)
    ao = np.stack([
        phase_conjugation_command(
            prop, beacon, b["u0_clean"].astype(np.complex64),
            b["screens"][i].astype(np.float32), b["screen_steps"],
            float(b["bloom_coeff"][i]), float(b["extinction_half"][i]),
            dm, recon, n_iter=6, reference=ref)[0]
        for i in range(b["features"].shape[0])])

    n = learned.shape[0]
    return ({"uncompensated": np.zeros((n, dm.n_modes)),
             "ao_closed_loop": ao, "learned": learned}, b, meta)


def score_at(grid_n: int, cmds: dict, b: dict, power: float,
             batch: int = 8) -> dict:
    setup = TorchSetup(grid_n=grid_n, n_z=40)
    prop = TorchPropagator(setup)
    dev = prop.device
    dm = DeformableMirror(grid_n, 1.2, TX_APERTURE)
    basis = torch.from_numpy(dm.basis).to(torch.float32).to(dev)
    u0_np, p_tx = build_transmit_field(Grid(n=grid_n, size=1.2),
                                       b["sg_order"], power)
    u0 = torch.from_numpy(u0_np.astype(np.complex64)).unsqueeze(0).to(dev)

    screens = b["screens"].astype(np.float64)
    if grid_n != screens.shape[-1]:
        screens = np.stack([np.stack([_resample_screen(s, grid_n)
                                      for s in sample])
                            for sample in screens])
    screens = screens.astype(np.float32)

    out = {}
    n = screens.shape[0]
    for key, c in cmds.items():
        peaks, etas = [], []
        for s0 in range(0, n, batch):
            sl = slice(s0, min(n, s0 + batch))
            k = sl.stop - sl.start
            with torch.no_grad():
                m = run_batch(
                    prop, u0.expand(k, -1, -1), basis,
                    torch.from_numpy(c[sl]).to(torch.float32).to(dev),
                    torch.from_numpy(screens[sl]).to(dev),
                    b["screen_steps"],
                    torch.from_numpy(b["bloom_coeff"][sl]).to(dev),
                    torch.from_numpy(b["extinction_half"][sl]).to(dev),
                    torch.full((k,), p_tx, device=dev))
            peaks += m["peak_W_cm2"].cpu().tolist()
            etas += m["coupling_efficiency"].cpu().tolist()
        out[key] = {"peak": np.asarray(peaks), "eta": np.asarray(etas)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overwrite-archive", action="store_true",
                    help="replace the committed docs/grid_peak_sensitivity."
                         "json instead of writing the replay file")
    args = ap.parse_args()

    cmds, b, meta = commands("safe", "test")
    lo = score_at(256, cmds, b, meta["power_W"])
    hi = score_at(512, cmds, b, meta["power_W"])

    report = {"tag": "safe", "split": "test", "n_z": 40,
              "grids": [256, 512], "strategies": {}}
    print(f"{'strategy':16s} {'|dpeak| mean':>12} {'median':>7} {'p90':>6} "
          f"{'max':>6} {'|d eta| max':>11} {'breach 256':>10} "
          f"{'breach 512':>10} {'flips':>5}")
    for key in cmds:
        dp = hi[key]["peak"] - lo[key]["peak"]
        ad = np.abs(dp)
        de = np.abs(hi[key]["eta"] - lo[key]["eta"])
        b_lo = lo[key]["peak"] > CEILING
        b_hi = hi[key]["peak"] > CEILING
        flips = [{"sample": int(i),
                  "peak_256": float(lo[key]["peak"][i]),
                  "peak_512": float(hi[key]["peak"][i])}
                 for i in np.flatnonzero(b_lo != b_hi)]
        report["strategies"][key] = {
            "abs_dpeak_mean": float(ad.mean()),
            "abs_dpeak_median": float(np.median(ad)),
            "abs_dpeak_p90": float(np.percentile(ad, 90)),
            "abs_dpeak_max": float(ad.max()),
            "dpeak_mean_signed": float(dp.mean()),
            "abs_deta_max": float(de.max()),
            "breaches_256": int(b_lo.sum()),
            "breaches_512": int(b_hi.sum()),
            "peak_mean_256": float(lo[key]["peak"].mean()),
            "peak_mean_512": float(hi[key]["peak"].mean()),
            "peak_p95_256": float(np.percentile(lo[key]["peak"], 95)),
            "peak_p95_512": float(np.percentile(hi[key]["peak"], 95)),
            "classification_flips": flips,
        }
        print(f"{key:16s} {ad.mean():12.3f} {np.median(ad):7.3f} "
              f"{np.percentile(ad, 90):6.3f} {ad.max():6.3f} "
              f"{de.max() * 100:10.3f}% {int(b_lo.sum()):>7d}/48 "
              f"{int(b_hi.sum()):>7d}/48 {len(flips):>5d}")
        for f in flips:
            print(f"    flip: sample {f['sample']:2d}  "
                  f"{f['peak_256']:.3f} -> {f['peak_512']:.3f} W/cm^2")

    print(f"\n{'strategy':16s} {'peak mean 256':>13} {'512':>7} "
          f"{'p95 256':>8} {'512':>7}")
    for key, r in report["strategies"].items():
        print(f"{key:16s} {r['peak_mean_256']:13.2f} {r['peak_mean_512']:7.2f} "
              f"{r['peak_p95_256']:8.2f} {r['peak_p95_512']:7.2f}")
    out = ARCHIVE if args.overwrite_archive else REPLAY
    report["archive"] = bool(args.overwrite_archive)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
