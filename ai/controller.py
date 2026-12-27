"""Learned adaptive-optics controller, trained end-to-end through the physics.

Design
------
The network is a RESIDUAL on top of the classical solution:

    a = -wfs + delta,     delta = MLP(conditions, wfs)

with the output layer initialised near zero, so at step 0 the controller IS
open-loop phase conjugation. Training can then only teach it where conjugation
is the wrong answer. Two reasons this matters:

1. It makes the comparison interpretable. If delta stays near zero, the honest
   conclusion is "AO is already optimal here and the network adds nothing" --
   and the architecture will say so rather than hiding it.
2. Phase conjugation maximises Strehl, i.e. it concentrates the beam. That is
   NOT the objective here: concentrating light drives peak irradiance toward
   the 10 W/cm^2 PV damage ceiling and current-starves the outer strings. The
   residual is where the network can learn to trade peak for fill.

Training maximises the same quantity the system is actually judged on --
captured power times string-mismatch derating, penalised above the ceiling --
by backpropagating through the split-step propagator in ai/physics_torch.py.

    python -m ai.controller --generate --train --evaluate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sim.grid import Grid

from .baseline import (BEACON_WAVELENGTH, SlopeReconstructor,
                       beacon_reference, phase_conjugation_command)
from .dataset import (DATA_DIR, FEATURE_NAMES, IN_DIST, OOD, TX_APERTURE,
                      verify,
                      generate, load, save, feature_stats)
from .physics_torch import TorchPropagator, TorchSetup
from .zernike import (DeformableMirror, N_MODES_DEFAULT,
                      STROKE_LIMIT_RAD)

MODEL_PATH = DATA_DIR / "controller.pt"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "docs" / "module2_results.json"


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class ZernikeController(nn.Module):
    """MLP mapping (atmospheric conditions, WFS modes) -> DM modal command."""

    def __init__(self, n_features: int = 4, n_modes: int = N_MODES_DEFAULT,
                 hidden: int = 256, residual_scale: float = 5.0,
                 wfs_only: bool = False):
        super().__init__()
        self.n_modes = n_modes
        self.residual_scale = residual_scale
        # wfs_only drops the ground-truth atmospheric scalars (Cn2, wind, RH,
        # temperature) from the input, leaving only the 32 wavefront-sensor
        # modes -- exactly what the classical AO loop sees. Without it the
        # network is handed state a fielded system would have to estimate,
        # and the comparison is not like for like.
        self.wfs_only = wfs_only
        in_dim = n_modes if wfs_only else n_features + n_modes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_modes),
        )
        # Start as pure phase conjugation.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats_n: torch.Tensor, wfs_n: torch.Tensor,
                wfs_raw: torch.Tensor) -> torch.Tensor:
        x = wfs_n if self.wfs_only else torch.cat([feats_n, wfs_n], dim=-1)
        delta = self.net(x)
        return -wfs_raw + self.residual_scale * torch.tanh(delta)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def dm_phase_torch(basis: torch.Tensor, coeffs: torch.Tensor,
                   stroke_limit_rad: float = STROKE_LIMIT_RAD) -> torch.Tensor:
    """[B, n_modes] coefficients -> [B, N, N] phase screen, stroke-limited.

    Clamped to the SAME bound as the NumPy DeformableMirror. Without this the
    network trains against a mirror with infinite stroke and is then scored
    against a clipped one, which flatters training and is not a real device.
    """
    screen = torch.einsum("bm,mij->bij", coeffs, basis)
    return torch.clamp(screen, -stroke_limit_rad, stroke_limit_rad)


def run_batch(prop: TorchPropagator, u0: torch.Tensor, basis: torch.Tensor,
              coeffs: torch.Tensor, screens: torch.Tensor,
              steps: list[int], bloom: torch.Tensor, ext: torch.Tensor,
              p_tx: torch.Tensor, soft: bool = False) -> dict:
    phase = dm_phase_torch(basis, coeffs)
    u_in = u0 * torch.exp(1j * phase.to(torch.float32))
    u_out = prop.propagate(u_in, screens, bloom, ext, steps)
    return prop.metrics(u_out, p_tx, soft=soft)


def objective(m: dict, prop: TorchPropagator, p_tx: torch.Tensor,
              lambda_ceiling: float = 300.0,
              lambda_peak: float = 60.0,
              peak_margin: float = 0.80) -> torch.Tensor:
    """Negative normalised delivered power plus a ceiling penalty.

    lambda_ceiling MUST be large enough to actually bind. At lambda=3 the
    area-averaged overshoot term was worth ~0.03 against a ~0.14 gain in
    normalised delivered power, so the network simply bought power by
    exceeding the PV damage threshold on 100% of test samples -- a controller
    that destroys the receiver it is feeding. See docs/technical_brief.md.
    """
    s = prop.s
    area_m2 = np.pi * (0.5 * s.receiver_diameter) ** 2
    delivered = m["captured_W"] * m["string_mismatch"] / p_tx
    overshoot = m["ceiling_overshoot"] / (s.peak_ceiling_w_cm2 ** 2 * area_m2)
    # An AREA-AVERAGED overshoot term alone does not bind: a single hot speckle
    # barely moves the mean yet still breaches the damage threshold. At
    # lambda=300 with the area term only, 96% of test samples still exceeded
    # 10 W/cm^2. A direct term on the PEAK is what actually controls breaches.
    # Penalise the hot TAIL against a margin below the ceiling, not the single
    # hottest pixel against the ceiling itself. Targeting peak_margin * ceiling
    # leaves room for the true max, which always sits above the top-k mean.
    peak_excess = torch.clamp(
        m["topk_peak_W_cm2"] / (peak_margin * s.peak_ceiling_w_cm2) - 1.0,
        min=0.0)
    return (-delivered
            + lambda_ceiling * overshoot
            + lambda_peak * peak_excess ** 2).mean()


# ---------------------------------------------------------------------------
# Datasets and checkpoints -- single source of truth for replay
# ---------------------------------------------------------------------------

# (name, default size, sampling ranges, turbulence on?, generation seed).
# Fixed seeds mean an evaluation split regenerated on a fresh clone draws the
# same atmospheres as the one the published numbers came from.
SPLITS = [
    ("train", 192, IN_DIST, True, 11),
    ("test", 48, IN_DIST, True, 22),
    ("ood", 32, OOD, True, 33),
    ("bloom_only", 16, IN_DIST, False, 44),
]
EVAL_SPLITS = ("test", "ood", "bloom_only")


def load_checkpoint(tag: str, device, power: float | None = None,
                    ds_tag: str | None = None) -> tuple:
    """Rebuild a trained controller from data/controller_<tag>.pt.

    Returns (model, stats, meta). Input width, transmit power and dataset
    suffix are read from the CHECKPOINT, which is the only place that knows
    what the model was trained on. An explicit `power` / `ds_tag` argument may
    fill a gap in an old checkpoint, but may not contradict a recorded value:
    evaluating a 3 kW model on 5 kW data is a silent error, not a choice.
    """
    path = DATA_DIR / f"controller_{tag}.pt"
    if not path.exists():
        raise SystemExit(f"no checkpoint at {path}")
    ck = torch.load(path, map_location=device, weights_only=False)

    def resolve(key, given, name):
        recorded = ck.get(key)
        if recorded is not None and given is not None and recorded != given:
            raise SystemExit(
                f"{name} mismatch for '{tag}': checkpoint records {recorded!r}, "
                f"command line asked for {given!r}. Drop the flag to use the "
                f"recorded value.")
        if recorded is not None:
            return recorded
        if given is not None:
            return given
        raise SystemExit(
            f"checkpoint '{tag}' predates {key} metadata; pass "
            f"--{name.replace('_', '-')} explicitly")

    meta = {
        "tag": tag,
        "wfs_only": bool(ck.get("wfs_only", False)),
        "power_W": float(resolve("power_W", power, "power")),
        "ds_tag": resolve("ds_tag", ds_tag, "ds_tag"),
    }
    model = ZernikeController(n_features=len(FEATURE_NAMES),
                              wfs_only=meta["wfs_only"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    stats = {k: np.asarray(v) for k, v in ck["stats"].items()}
    return model, stats, meta


def ensure_splits(setup: TorchSetup, names, power: float, ds_tag: str,
                  sizes: dict | None = None) -> None:
    """Generate any of `names` whose ds_<name><ds_tag>.npz is missing.

    Datasets are gitignored, so a fresh clone has the trained weights but no
    data to evaluate them on. Rather than crash, build exactly the missing
    splits, at the power and suffix the model was trained with.
    """
    sizes = sizes or {}
    for name, n_default, ranges, turb, seed in SPLITS:
        if name not in names:
            continue
        n_s = sizes.get(name, n_default)
        fname = f"ds_{name}{ds_tag}"
        if (DATA_DIR / f"{fname}.npz").exists():
            # A cached file is only reusable if it was built for THIS power,
            # size and seed. The filename carries just the ds_tag suffix, so
            # e.g. `--power 4000` without a new --ds-tag would otherwise pick
            # up the 5 kW file and report 5 kW numbers as 4 kW ones.
            bad, unknown = verify(load(fname), power, n_s, seed)
            if bad:
                raise SystemExit(
                    f"cached {fname}.npz does not match this run: "
                    f"{'; '.join(bad)}.\n"
                    f"  Refusing to reuse it, and not overwriting it in case "
                    f"another run depends on it. Use a distinct --ds-tag, "
                    f"delete the file to regenerate it, or match the "
                    f"original --power / --n-{name.replace('_', '-')}.")
            if unknown:
                print(f"  note: {fname}.npz predates {', '.join(unknown)} "
                      f"metadata; power and size verified, "
                      f"{', '.join(unknown)} not")
            continue
        print(f"  ds_{name}{ds_tag}.npz missing -> generating {n_s} samples "
              f"at {power:.0f} W (seed {seed})")
        b = generate(n_s, ranges, seed, setup, sg_order=6, turbulence=turb,
                     power=power)
        save(b, f"ds_{name}{ds_tag}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(setup: TorchSetup, bundle: dict, epochs: int = 40,
          batch_size: int = 8, lr: float = 3e-4,
          lambda_ceiling: float = 300.0, lambda_peak: float = 60.0,
          peak_margin: float = 0.80, tag: str = "constrained",
          wfs_only: bool = False, seed: int = 0,
          power: float = 5000.0, ds_tag: str = "",
          verbose: bool = True) -> dict:
    prop = TorchPropagator(setup)
    dev = prop.device
    torch.manual_seed(seed)          # deterministic weight init

    dm = DeformableMirror(setup.grid_n, setup.grid_size, TX_APERTURE)
    basis = torch.from_numpy(dm.basis).to(torch.float32).to(dev)

    feats = bundle["features"]
    wfs = bundle["wfs"]
    stats = feature_stats(feats, wfs)

    f_t = torch.from_numpy((feats - stats["feat_mean"]) / stats["feat_std"])\
        .to(torch.float32).to(dev)
    w_n = torch.from_numpy((wfs - stats["wfs_mean"]) / stats["wfs_std"])\
        .to(torch.float32).to(dev)
    w_r = torch.from_numpy(wfs).to(torch.float32).to(dev)
    bloom_t = torch.from_numpy(bundle["bloom_coeff"]).to(dev)
    ext_t = torch.from_numpy(bundle["extinction_half"]).to(dev)
    p_tx = float(bundle["p_tx"])
    steps = bundle["screen_steps"]

    u0 = torch.from_numpy(bundle["u0_clean"].astype(np.complex64))\
        .unsqueeze(0).to(dev)

    model = ZernikeController(n_features=len(FEATURE_NAMES),
                              n_modes=dm.n_modes,
                              wfs_only=wfs_only).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = feats.shape[0]
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(epochs):
        perm = rng.permutation(n)
        losses, delivered = [], []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            b = len(idx)

            sc = torch.from_numpy(
                bundle["screens"][idx].astype(np.float32)).to(dev)
            ptx_b = torch.full((b,), p_tx, device=dev)

            coeffs = model(f_t[idx], w_n[idx], w_r[idx])
            m = run_batch(prop, u0.expand(b, -1, -1), basis, coeffs, sc,
                          steps, bloom_t[idx], ext_t[idx], ptx_b, soft=True)
            loss = objective(m, prop, ptx_b, lambda_ceiling, lambda_peak,
                             peak_margin)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            losses.append(float(loss.detach()))
            delivered.append(float(
                (m["captured_W"] * m["string_mismatch"]).mean().detach()))

        sched.step()
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "delivered_W": float(np.mean(delivered))})
        if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"    epoch {epoch + 1:3d}/{epochs}  "
                  f"loss {np.mean(losses):+.5f}  "
                  f"delivered {np.mean(delivered):7.1f} W")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Record everything a later replay needs to rebuild the SAME model on the
    # SAME data. Earlier checkpoints stored wfs_only but not power or ds_tag,
    # so ai/export_case.py could not tell a 3 kW model from a 5 kW one and
    # silently evaluated it against the 5 kW dataset.
    torch.save({"state_dict": model.state_dict(),
                "lambda_ceiling": lambda_ceiling,
                "lambda_peak": lambda_peak,
                "peak_margin": peak_margin,
                "wfs_only": wfs_only,
                "power_W": float(power),
                "ds_tag": ds_tag,
                "tag": tag,
                "seed": seed,
                "epochs": epochs,
                "stats": {k: v.tolist() if isinstance(v, np.ndarray) else v
                          for k, v in stats.items()}},
               DATA_DIR / f"controller_{tag}.pt")
    return {"model": model, "stats": stats, "history": history}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(setup: TorchSetup, bundle: dict, model: ZernikeController,
             stats: dict, closed_loop_iters: int = 6,
             label: str = "test", verbose: bool = True) -> dict:
    """Score uncompensated / open-loop AO / closed-loop AO / learned."""
    prop = TorchPropagator(setup)
    beacon_prop = TorchPropagator(
        TorchSetup(**{**setup.__dict__, "wavelength": BEACON_WAVELENGTH}))
    dev = prop.device

    grid = Grid(n=setup.grid_n, size=setup.grid_size)
    dm = DeformableMirror(setup.grid_n, setup.grid_size, TX_APERTURE)
    basis = torch.from_numpy(dm.basis).to(torch.float32).to(dev)
    recon = SlopeReconstructor(dm, prop.dx)
    reference = beacon_reference(beacon_prop, setup.grid_n, prop.dx,
                                 bundle["screens"].shape[1],
                                 bundle["screen_steps"], dm, recon)

    feats, wfs = bundle["features"], bundle["wfs"]
    p_tx = float(bundle["p_tx"])
    steps = bundle["screen_steps"]
    u0_np = bundle["u0_clean"].astype(np.complex64)
    u0 = torch.from_numpy(u0_np).unsqueeze(0).to(dev)

    f_t = torch.from_numpy((feats - stats["feat_mean"]) / stats["feat_std"])\
        .to(torch.float32).to(dev)
    w_n = torch.from_numpy((wfs - stats["wfs_mean"]) / stats["wfs_std"])\
        .to(torch.float32).to(dev)
    w_r = torch.from_numpy(wfs).to(torch.float32).to(dev)

    n = feats.shape[0]
    rows: dict[str, list[dict]] = {k: [] for k in
                                   ["uncompensated", "ao_open_loop",
                                    "ao_closed_loop", "learned"]}
    pci_histories = []

    model.eval()
    with torch.no_grad():
        coeffs_ai = model(f_t, w_n, w_r).cpu().numpy()

    for i in range(n):
        sc = torch.from_numpy(bundle["screens"][i:i + 1].astype(np.float32))\
            .to(dev)
        bl = torch.from_numpy(bundle["bloom_coeff"][i:i + 1]).to(dev)
        ex = torch.from_numpy(bundle["extinction_half"][i:i + 1]).to(dev)
        ptx1 = torch.full((1,), p_tx, device=dev)

        commands = {
            "uncompensated": np.zeros(dm.n_modes),
            "ao_open_loop": -wfs[i].astype(np.float64),
            "learned": coeffs_ai[i].astype(np.float64),
        }

        a_cl, hist = phase_conjugation_command(
            prop, beacon_prop, u0_np, bundle["screens"][i].astype(np.float32),
            steps, float(bundle["bloom_coeff"][i]),
            float(bundle["extinction_half"][i]), dm, recon,
            n_iter=closed_loop_iters, reference=reference)
        commands["ao_closed_loop"] = a_cl
        pci_histories.append(hist)

        for key, a in commands.items():
            with torch.no_grad():
                c = torch.from_numpy(a).to(torch.float32).unsqueeze(0).to(dev)
                m = run_batch(prop, u0, basis, c, sc, steps, bl, ex, ptx1)
                rows[key].append({
                    "eta": float(m["coupling_efficiency"][0]),
                    "peak": float(m["peak_W_cm2"][0]),
                    "mean": float(m["mean_W_cm2"][0]),
                    "mismatch": float(m["string_mismatch"][0]),
                    "delivered_W": float(m["captured_W"][0]
                                         * m["string_mismatch"][0]),
                    "over_ceiling": bool(
                        float(m["peak_W_cm2"][0]) > setup.peak_ceiling_w_cm2),
                })

        if verbose and (i + 1) % max(1, n // 6) == 0:
            print(f"    evaluated {i + 1}/{n}")

    summary = {}
    for key, rs in rows.items():
        summary[key] = {
            "eta_mean": float(np.mean([r["eta"] for r in rs])),
            "eta_std": float(np.std([r["eta"] for r in rs])),
            "peak_mean": float(np.mean([r["peak"] for r in rs])),
            "peak_p95": float(np.percentile([r["peak"] for r in rs], 95)),
            "mismatch_mean": float(np.mean([r["mismatch"] for r in rs])),
            "delivered_W_mean": float(np.mean([r["delivered_W"] for r in rs])),
            "delivered_W_std": float(np.std([r["delivered_W"] for r in rs])),
            "ceiling_violation_rate": float(
                np.mean([r["over_ceiling"] for r in rs])),
        }

    return {"label": label, "n_samples": n, "summary": summary,
            "pci_first_last_rms": [[h[0], h[-1]] for h in pci_histories[:8]]}


def measure_latency(model: ZernikeController, device: torch.device,
                    n_warmup: int = 200, n_reps: int = 2000) -> dict:
    """Single-frame inference latency, batch size 1.

    This is the NETWORK's contribution to the control loop only. A real loop
    budget must also include WFS integration and readout, slope computation,
    reconstruction, DM command settling and the propagation delay itself --
    which together typically dominate. Reported separately for that reason.
    """
    model.eval()
    f = torch.zeros(1, len(FEATURE_NAMES), device=device)
    w = torch.zeros(1, model.n_modes, device=device)

    with torch.no_grad():
        for _ in range(n_warmup):
            model(f, w, w)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = np.empty(n_reps)
        for i in range(n_reps):
            t0 = time.perf_counter()
            model(f, w, w)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times[i] = time.perf_counter() - t0

    mean_us = float(times.mean() * 1e6)
    return {
        "device": str(device),
        "mean_us": mean_us,
        "median_us": float(np.median(times) * 1e6),
        "p99_us": float(np.percentile(times, 99) * 1e6),
        "implied_max_rate_hz": 1e6 / mean_us,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "note": ("network forward pass only; excludes WFS readout, "
                 "reconstruction, DM settling and propagation delay"),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--n-train", type=int, default=192)
    ap.add_argument("--n-test", type=int, default=48)
    ap.add_argument("--n-ood", type=int, default=32)
    ap.add_argument("--n-bloom", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lambda-ceiling", type=float, default=300.0)
    ap.add_argument("--lambda-peak", type=float, default=60.0)
    ap.add_argument("--peak-margin", type=float, default=0.80)
    ap.add_argument("--wfs-only", action="store_true",
                    help="train/evaluate without ground-truth atmosphere "
                         "scalars, so the AI sees exactly what classical AO "
                         "sees")
    ap.add_argument("--seed", type=int, default=0,
                    help="training shuffle/init seed, for reproducibility")
    ap.add_argument("--tag", default="constrained")
    ap.add_argument("--power", type=float, default=None,
                    help="transmit power in W (default 5000 when generating "
                         "or training; read from the checkpoint when "
                         "evaluating a saved model)")
    ap.add_argument("--ds-tag", default=None,
                    help="suffix for dataset files, e.g. _3kw (read from the "
                         "checkpoint when evaluating a saved model)")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    setup = TorchSetup(grid_n=256, n_z=40)
    dev = TorchPropagator(setup).device
    sizes = {"train": args.n_train, "test": args.n_test,
             "ood": args.n_ood, "bloom_only": args.n_bloom}

    replay = args.evaluate and not args.train
    if replay:
        # Evaluating a SAVED model: power, dataset suffix and input width all
        # come from the checkpoint, so a fresh clone cannot mismatch them.
        model, stats, meta = load_checkpoint(args.tag, dev, args.power,
                                             args.ds_tag)
        power, ds_tag = meta["power_W"], meta["ds_tag"]
        print(f"replaying '{args.tag}': {power:.0f} W, ds_tag={ds_tag!r}, "
              f"wfs_only={meta['wfs_only']}")
        out = {"history": []}
    else:
        power = args.power if args.power is not None else 5000.0
        ds_tag = args.ds_tag if args.ds_tag is not None else ""

    if args.generate:
        print(f"generating datasets (flat-top m=6, P_tx = {power:.0f} W)")
        for name, _n, ranges, turb, seed in SPLITS:
            print(f"  {name}: {sizes[name]} samples")
            b = generate(sizes[name], ranges, seed, setup, sg_order=6,
                         turbulence=turb, power=power)
            print(f"    -> {save(b, f'ds_{name}{ds_tag}')}")

    if args.train:
        print("\ntraining")
        ensure_splits(setup, ("train",), power, ds_tag, sizes)
        tr = load(f"ds_train{ds_tag}")
        out = train(setup, tr, epochs=args.epochs, batch_size=args.batch,
                    lambda_ceiling=args.lambda_ceiling,
                    lambda_peak=args.lambda_peak,
                    peak_margin=args.peak_margin, tag=args.tag,
                    wfs_only=args.wfs_only, seed=args.seed,
                    power=power, ds_tag=ds_tag)
        model, stats = out["model"], out["stats"]

    if args.evaluate:
        # A 32-output MLP is launch-bound on a GPU, not compute-bound, so the
        # CPU number is the relevant one for a real control loop. Report both.
        # Must mirror the trained model's input width: a wfs_only model has
        # 32 inputs, not 36, and load_state_dict rejects the mismatch.
        cpu_model = ZernikeController(
            n_features=len(FEATURE_NAMES),
            wfs_only=getattr(model, "wfs_only", False)).to("cpu")
        cpu_model.load_state_dict({k: v.cpu()
                                   for k, v in model.state_dict().items()})
        lat_cpu = measure_latency(cpu_model, torch.device("cpu"))
        if dev.type == "cuda":
            lat_gpu = measure_latency(model, dev)
        else:
            # Without CUDA, `dev` IS the CPU: timing it again and filing the
            # result under latency_gpu would report a second CPU number as a
            # GPU measurement. Record its absence instead.
            lat_gpu = None
        best = lat_cpu if (lat_gpu is None
                           or lat_cpu["mean_us"] <= lat_gpu["mean_us"]) \
            else lat_gpu
        results = {"training_history": out["history"],
                   "replay": replay,
                   "power_W": power, "ds_tag": ds_tag,
                   "latency": best,
                   "latency_gpu": lat_gpu if lat_gpu is not None
                   else "unavailable (no CUDA device)",
                   "latency_cpu": lat_cpu}

        ensure_splits(setup, EVAL_SPLITS, power, ds_tag, sizes)
        for split in EVAL_SPLITS:
            print(f"\nevaluating {split}")
            b = load(f"ds_{split}{ds_tag}")
            results[split] = evaluate(setup, b, model, stats, label=split)

        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        # An evaluation-only replay must NOT overwrite the archived result:
        # that file is the only record of the 40-epoch training history, and
        # a replay would replace it with an empty list.
        stem = "module2_replay" if replay else "module2_results"
        out_path = RESULTS_PATH.with_name(f"{stem}_{args.tag}.json")
        out_path.write_text(json.dumps(results, indent=2, default=str))
        print(f"\nwrote {out_path}")
        _print_table(results)


def _print_table(results: dict) -> None:
    order = ["uncompensated", "ao_open_loop", "ao_closed_loop", "learned"]
    pretty = {"uncompensated": "uncompensated",
              "ao_open_loop": "AO open-loop conj.",
              "ao_closed_loop": "AO closed-loop",
              "learned": "learned controller"}
    for split in ["test", "ood", "bloom_only"]:
        if split not in results:
            continue
        r = results[split]
        print(f"\n=== {split}  (n={r['n_samples']}) ===")
        print(f"{'strategy':22s} {'eta %':>8} {'deliv W':>9} {'peak':>7} "
              f"{'p95':>7} {'mism':>7} {'>ceil':>7}")
        for key in order:
            s = r["summary"][key]
            print(f"{pretty[key]:22s} {s['eta_mean'] * 100:8.2f} "
                  f"{s['delivered_W_mean']:9.1f} {s['peak_mean']:7.2f} "
                  f"{s['peak_p95']:7.2f} {s['mismatch_mean']:7.3f} "
                  f"{s['ceiling_violation_rate'] * 100:6.0f}%")
    lat = results.get("latency")
    if lat:
        print(f"\nlatency: {lat['mean_us']:.1f} us mean, "
              f"{lat['p99_us']:.1f} us p99  ->  "
              f"{lat['implied_max_rate_hz'] / 1000:.1f} kHz ceiling "
              f"({lat['n_parameters']:,} params, {lat['device']})")
        print(f"  {lat['note']}")


if __name__ == "__main__":
    main()
