"""Fixed-input vs changing-input diagnostic: where does the learned gain come from?

A learned controller can beat classical AO for two very different reasons:

  * STATIC beam shaping -- it has learned one good correction that helps on
    average, and would help just as much if applied blindly to every
    atmosphere. That is a design improvement, not adaptive optics.
  * LIVE adaptation -- it reads the current wavefront and responds to it.

This script separates them by evaluating each saved controller three ways on
the same test atmospheres:

  live        a = -wfs_live + delta(inputs_live)       the controller as trained
  static      a = -wfs_mean + delta(inputs_mean)       every input frozen at its
                                                       training mean: one fixed
                                                       command for all samples
  shape+conj  a = -wfs_live + delta(inputs_mean)       live classical conjugation
                                                       plus the frozen learned
                                                       shaping term

"Training mean" is the normalisation centre stored in the checkpoint, so the
normalised network inputs are exactly zero in the frozen arms.

Evaluation only, no training. Runs on CPU by default:

    python -m ai.input_freeze_diagnostic                 # safe and safe_wfs_only
    python -m ai.input_freeze_diagnostic --device cuda

On a fresh clone the datasets are absent (gitignored); any missing split is
regenerated at the power and suffix recorded in each checkpoint, with the
published seeds. A normal run writes docs/input_freeze_diagnostic_replay.json
and never touches the committed docs/input_freeze_diagnostic.json, which backs
the numbers in the technical brief. Pass --overwrite-archive to replace that file
deliberately (--write-archive is accepted as an alias).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .controller import ensure_splits, load_checkpoint, run_batch
from .dataset import TX_APERTURE, load
from .physics_torch import TorchPropagator, TorchSetup
from .zernike import DeformableMirror

CEILING = 10.0
DOCS = Path(__file__).resolve().parent.parent / "docs"
ARCHIVE = DOCS / "input_freeze_diagnostic.json"          # backs the brief
REPLAY = DOCS / "input_freeze_diagnostic_replay.json"    # default output


def commands(model, stats, bundle, device) -> dict[str, np.ndarray]:
    feats, wfs = bundle["features"], bundle["wfs"]
    n = feats.shape[0]
    f_n = torch.from_numpy((feats - stats["feat_mean"]) / stats["feat_std"])\
        .to(torch.float32).to(device)
    w_n = torch.from_numpy((wfs - stats["wfs_mean"]) / stats["wfs_std"])\
        .to(torch.float32).to(device)
    w_raw = torch.from_numpy(wfs).to(torch.float32).to(device)

    zeros_f = torch.zeros_like(f_n)       # normalised inputs at training mean
    zeros_w = torch.zeros_like(w_n)
    w_mean = torch.from_numpy(np.broadcast_to(stats["wfs_mean"], wfs.shape)
                              .copy()).to(torch.float32).to(device)

    with torch.no_grad():
        live = model(f_n, w_n, w_raw)
        static = model(zeros_f, zeros_w, w_mean)
        shape_conj = model(zeros_f, zeros_w, w_raw)

    return {
        "uncompensated": np.zeros((n, model.n_modes)),
        "static": static.cpu().numpy(),
        "shape_plus_conj": shape_conj.cpu().numpy(),
        "live": live.cpu().numpy(),
    }


def score(prop, basis, bundle, cmds: np.ndarray, device,
          batch: int = 8) -> dict:
    n = cmds.shape[0]
    u0 = torch.from_numpy(bundle["u0_clean"].astype(np.complex64))\
        .unsqueeze(0).to(device)
    p_tx = float(bundle["p_tx"])
    peaks, deliv, eta, mism = [], [], [], []
    for s in range(0, n, batch):
        idx = slice(s, min(n, s + batch))
        b = idx.stop - idx.start
        sc = torch.from_numpy(bundle["screens"][idx].astype(np.float32))\
            .to(device)
        bl = torch.from_numpy(bundle["bloom_coeff"][idx]).to(device)
        ex = torch.from_numpy(bundle["extinction_half"][idx]).to(device)
        c = torch.from_numpy(cmds[idx]).to(torch.float32).to(device)
        with torch.no_grad():
            m = run_batch(prop, u0.expand(b, -1, -1), basis, c, sc,
                          bundle["screen_steps"], bl, ex,
                          torch.full((b,), p_tx, device=device))
        peaks += m["peak_W_cm2"].cpu().tolist()
        deliv += (m["captured_W"] * m["string_mismatch"]).cpu().tolist()
        eta += m["coupling_efficiency"].cpu().tolist()
        mism += m["string_mismatch"].cpu().tolist()
    peaks = np.asarray(peaks)
    return {
        "n": n,
        "delivered_W_mean": float(np.mean(deliv)),
        "eta_mean": float(np.mean(eta)),
        "peak_mean": float(peaks.mean()),
        "peak_p95": float(np.percentile(peaks, 95)),
        "mismatch_mean": float(np.mean(mism)),
        "breaches": int((peaks > CEILING).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tags", nargs="+", default=["safe", "safe_wfs_only"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    # --overwrite-archive matches ai/grid_peak_sensitivity.py; --write-archive
    # is kept as an alias so earlier instructions still work.
    ap.add_argument("--overwrite-archive", "--write-archive",
                    dest="write_archive", action="store_true",
                    help="overwrite the committed docs/input_freeze_"
                         "diagnostic.json instead of writing the replay file")
    args = ap.parse_args()

    setup = TorchSetup(grid_n=256, n_z=40, device=args.device)
    prop = TorchPropagator(setup)
    dev = prop.device
    dm = DeformableMirror(256, 1.2, TX_APERTURE)
    basis = torch.from_numpy(dm.basis).to(torch.float32).to(dev)

    results = {"split": args.split, "device": str(dev), "models": {}}
    for tag in args.tags:
        model, stats, meta = load_checkpoint(tag, dev)
        ensure_splits(setup, (args.split,), meta["power_W"], meta["ds_tag"])
        bundle = load(f"ds_{args.split}{meta['ds_tag']}")
        cmds = commands(model, stats, bundle, dev)
        rows = {arm: score(prop, basis, bundle, c, dev)
                for arm, c in cmds.items()}
        results["models"][tag] = {"meta": meta, "arms": rows}

        print(f"\n=== {tag}  ({args.split}, n={bundle['features'].shape[0]}, "
              f"{meta['power_W']:.0f} W, wfs_only={meta['wfs_only']}) ===")
        print(f"{'arm':18s} {'deliv W':>9} {'eta %':>7} {'peak':>7} "
              f"{'p95':>7} {'mism':>7} {'breach':>8}")
        for arm, r in rows.items():
            print(f"{arm:18s} {r['delivered_W_mean']:9.1f} "
                  f"{r['eta_mean'] * 100:7.2f} {r['peak_mean']:7.2f} "
                  f"{r['peak_p95']:7.2f} {r['mismatch_mean']:7.3f} "
                  f"{r['breaches']:>4d}/{r['n']}")

    out = ARCHIVE if args.write_archive else REPLAY
    results["archive"] = bool(args.write_archive)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
