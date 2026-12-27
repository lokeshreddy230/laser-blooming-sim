"""Export one representative atmospheric case for visualisation.

Picks a sample where the three strategies differ in an interpretable way, then
replays each through the VALIDATED NumPy engine in /sim -- not the torch mirror
-- recording 64 intensity slices along the 2 km path plus the receiver plane.
Each array gets a .json provenance sidecar, per the CLAUDE.md ground rule that
no array ships without the config that produced it.

/blender reads only what this script writes.

    python -m ai.export_case --split test --tag constrained
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim.constants import Atmosphere
from sim.grid import Grid
from sim.metrics import ReceiverSpec, receiver_metrics, summarise
from sim.propagation import (BeamConfig, SimConfig, _json_safe,
                             propagate, save_result)

from .baseline import (BEACON_WAVELENGTH, SlopeReconstructor,
                       beacon_reference, phase_conjugation_command)
from .controller import ZernikeController, ensure_splits, load_checkpoint
from .dataset import (DATA_DIR, FEATURE_NAMES, TARGET_SPOT_W, TX_APERTURE,
                      TX_W0, load)
from .physics_torch import TorchPropagator, TorchSetup
from .zernike import DeformableMirror

STRATEGIES = ["uncompensated", "ao_closed_loop", "learned"]


def _sim_config(meta_cn2: float, cond: dict, grid_n: int, n_z: int,
                n_screens: int, sg_order: int, power: float) -> SimConfig:
    cfg = SimConfig(grid_n=grid_n, grid_size=1.2, n_z=n_z,
                    n_screens=n_screens, n_slices=64)
    # `power` is passed explicitly. BeamConfig defaults to 5 kW, and leaving
    # it out made a 3 kW model's exported case run the NumPy engine at 5 kW.
    cfg.beam = BeamConfig(w0=TX_W0, sg_order=sg_order, power=power,
                          tx_aperture=TX_APERTURE,
                          target_spot_w=TARGET_SPOT_W)
    cfg.atmosphere = Atmosphere(
        temperature_k=cond["temperature_k"],
        relative_humidity=cond["relative_humidity"],
        wind_speed=cond["wind_speed"],
        cn2=meta_cn2,
    )
    return cfg


def choose_sample(split: str, tag: str) -> tuple[int, dict]:
    """Score every sample and pick the clearest three-way contrast.

    Wanted: uncompensated breaches the ceiling, closed-loop AO improves
    delivered power, and the learned controller delivers more still while
    staying under the ceiling. If no sample satisfies all three, the best
    partial match is returned and the shortfall reported honestly.
    """
    setup = TorchSetup(grid_n=256, n_z=40)
    prop = TorchPropagator(setup)
    dev = prop.device

    # Input width (wfs_only), transmit power and dataset suffix all come from
    # the checkpoint. Previously this built a 36-input model regardless, which
    # cannot load safe_wfs_only (32 inputs), and loaded the 5 kW dataset
    # regardless, which evaluated safe_3kw_topk against the wrong power.
    model, stats, meta = load_checkpoint(tag, dev)
    ensure_splits(setup, (split,), meta["power_W"], meta["ds_tag"])
    bundle = load(f"ds_{split}{meta['ds_tag']}")

    dm = DeformableMirror(256, 1.2, TX_APERTURE)
    basis = torch.from_numpy(dm.basis).to(torch.float32).to(dev)
    recon = SlopeReconstructor(dm, prop.dx)
    beacon_prop = TorchPropagator(
        TorchSetup(**{**setup.__dict__, "wavelength": BEACON_WAVELENGTH}))
    reference = beacon_reference(beacon_prop, 256, prop.dx,
                                 bundle["screens"].shape[1],
                                 bundle["screen_steps"], dm, recon)

    feats, wfs = bundle["features"], bundle["wfs"]
    f_t = torch.from_numpy((feats - stats["feat_mean"]) / stats["feat_std"])\
        .to(torch.float32).to(dev)
    w_n = torch.from_numpy((wfs - stats["wfs_mean"]) / stats["wfs_std"])\
        .to(torch.float32).to(dev)
    w_r = torch.from_numpy(wfs).to(torch.float32).to(dev)
    with torch.no_grad():
        ai_cmd = model(f_t, w_n, w_r).cpu().numpy()

    from .controller import run_batch
    u0 = torch.from_numpy(bundle["u0_clean"].astype(np.complex64))\
        .unsqueeze(0).to(dev)
    p_tx = float(bundle["p_tx"])

    best, best_score = None, -np.inf
    for i in range(feats.shape[0]):
        sc = torch.from_numpy(bundle["screens"][i:i + 1].astype(np.float32))\
            .to(dev)
        bl = torch.from_numpy(bundle["bloom_coeff"][i:i + 1]).to(dev)
        ex = torch.from_numpy(bundle["extinction_half"][i:i + 1]).to(dev)
        ptx1 = torch.full((1,), p_tx, device=dev)

        a_cl, _ = phase_conjugation_command(
            prop, beacon_prop, bundle["u0_clean"].astype(np.complex64),
            bundle["screens"][i].astype(np.float32), bundle["screen_steps"],
            float(bundle["bloom_coeff"][i]),
            float(bundle["extinction_half"][i]), dm, recon,
            n_iter=6, reference=reference)

        cmds = {"uncompensated": np.zeros(dm.n_modes),
                "ao_closed_loop": a_cl,
                "learned": ai_cmd[i].astype(np.float64)}
        got = {}
        for key, a in cmds.items():
            with torch.no_grad():
                c = torch.from_numpy(a).to(torch.float32).unsqueeze(0).to(dev)
                m = run_batch(prop, u0, basis, c, sc, bundle["screen_steps"],
                              bl, ex, ptx1)
            got[key] = {"peak": float(m["peak_W_cm2"][0]),
                        "delivered": float(m["captured_W"][0]
                                           * m["string_mismatch"][0]),
                        "eta": float(m["coupling_efficiency"][0])}

        score = 0.0
        score += 2.0 if got["uncompensated"]["peak"] > 10.0 else 0.0
        score += 2.0 if got["learned"]["peak"] <= 10.0 else 0.0
        score += 1.0 if (got["ao_closed_loop"]["delivered"]
                         > got["uncompensated"]["delivered"]) else 0.0
        score += 1.0 if (got["learned"]["delivered"]
                         > got["ao_closed_loop"]["delivered"]) else 0.0
        score += 0.3 * (got["learned"]["delivered"]
                        - got["uncompensated"]["delivered"]) / 1000.0

        if score > best_score:
            best_score, best = score, {"index": i, "metrics": got,
                                       "commands": cmds, "score": score}

    best["max_score"] = 6.0
    best["meta"] = meta
    best["bundle"] = bundle
    best["dm"] = dm
    return best["index"], best


def export(split: str = "test", tag: str = "constrained",
           grid_n: int = 512, n_z: int = 100) -> dict:
    idx, chosen = choose_sample(split, tag)
    bundle = chosen["bundle"]
    dm_small = chosen["dm"]

    print(f"selected sample {idx} from '{split}' "
          f"(contrast score {chosen['score']:.2f}/{chosen['max_score']})")
    for k, v in chosen["metrics"].items():
        flag = "  OVER CEILING" if v["peak"] > 10.0 else ""
        print(f"  {k:16s} eta={v['eta'] * 100:6.2f}%  "
              f"delivered={v['delivered']:7.1f} W  "
              f"peak={v['peak']:6.2f} W/cm^2{flag}")

    # Conditions for this sample
    feats = bundle["features"][idx]
    cond = dict(zip(FEATURE_NAMES, feats.tolist()))
    meta = chosen["meta"]
    cfg = _sim_config(10.0 ** cond["log10_cn2"], cond, grid_n, n_z,
                      bundle["screens"].shape[1], bundle["sg_order"],
                      meta["power_W"])
    # The default model keeps the plain case_<split>_* names that README,
    # make_figures.py and the Blender scene read. Any other tag gets its own
    # prefix, so exporting e.g. safe_3kw_topk cannot overwrite those files.
    prefix = f"case_{split}" if tag == "safe" else f"case_{split}_{tag}"

    # The stored screens are on the 256 grid the controller trained on.
    # Re-render them at the export resolution by Fourier zero-padding, which
    # preserves the spatial spectrum exactly rather than interpolating.
    screens_small = bundle["screens"][idx].astype(np.float64)
    screens = np.stack([_resample_screen(s, grid_n) for s in screens_small])
    steps_small = bundle["screen_steps"]
    steps = [int(round(s * n_z / 40)) for s in steps_small]

    grid = Grid(n=grid_n, size=1.2)
    dm_big = DeformableMirror(grid_n, 1.2, TX_APERTURE)

    out: dict[str, dict] = {}
    for name in STRATEGIES:
        a = chosen["commands"][name]
        correction = dm_big.phase(a)
        r = propagate(cfg, correction_phase=correction, record_slices=True,
                      external_screens=(screens, steps))
        path = save_result(r, f"{prefix}_{name}")
        out[name] = {"metrics": r["metrics"],
                     "diagnostics": r["diagnostics"],
                     "sidecar": str(path)}
        print(f"\n[{name}] (NumPy reference engine, N={grid_n}, n_z={n_z})")
        print(summarise(r["metrics"]))

    manifest = {
        "split": split, "sample_index": idx, "tag": tag,
        "conditions": cond,
        "grid_n": grid_n, "n_z": n_z, "n_slices": 64,
        "receiver_diameter_m": ReceiverSpec().diameter,
        "peak_ceiling_W_cm2": ReceiverSpec().peak_ceiling_w_cm2,
        "strategies": {k: v["metrics"] for k, v in out.items()},
        "selection_score": chosen["score"],
        "arrays": {k: f"{prefix}_{k}" for k in STRATEGIES},
        "model": {"wfs_only": meta["wfs_only"],
                  "power_W": meta["power_W"], "ds_tag": meta["ds_tag"]},
        "selection_note": ("Selected to illustrate a three-way contrast "
                           "(highest score on the criteria in "
                           "choose_sample). Illustrative, not typical: see "
                           "docs/module2_results_<tag>.json for the "
                           "distribution."),
    }
    mpath = DATA_DIR / f"{prefix}_manifest.json"
    mpath.write_text(json.dumps(_json_safe(manifest), indent=2,
                                default=str, allow_nan=False))
    print(f"\nwrote {mpath}")
    return manifest


def _resample_screen(screen: np.ndarray, n_out: int) -> np.ndarray:
    """Resample a phase screen to n_out x n_out by Fourier zero-padding.

    Zero-padding in the frequency domain is exact band-limited interpolation:
    it adds no spatial frequencies the original screen did not contain, which
    bilinear interpolation would (as aliasing) and which would change r0.
    """
    n_in = screen.shape[0]
    if n_in == n_out:
        return screen
    f = np.fft.fftshift(np.fft.fft2(screen))
    out = np.zeros((n_out, n_out), dtype=complex)
    if n_out > n_in:
        lo = (n_out - n_in) // 2
        out[lo:lo + n_in, lo:lo + n_in] = f
    else:
        lo = (n_in - n_out) // 2
        out = f[lo:lo + n_out, lo:lo + n_out]
    scale = (n_out / n_in) ** 2
    return np.real(np.fft.ifft2(np.fft.ifftshift(out))) * scale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=["test", "ood"])
    ap.add_argument("--tag", default="constrained")
    ap.add_argument("--grid-n", type=int, default=512)
    ap.add_argument("--nz", type=int, default=100)
    args = ap.parse_args()
    export(args.split, args.tag, args.grid_n, args.nz)


if __name__ == "__main__":
    main()
