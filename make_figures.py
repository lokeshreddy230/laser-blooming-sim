"""Publication-grade matplotlib figures from saved arrays and results JSON.

Reads only data that /sim and /ai actually wrote. Nothing here computes
physics; if a quantity is not in data/ or docs/, it is not plotted.

    python make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"
FIGS = ROOT / "figures"

DPI = 200
CEILING = 10.0
RECEIVER_D = 0.30

PRETTY = {
    "uncompensated": "Uncompensated",
    "ao_open_loop": "AO open-loop",
    "ao_closed_loop": "AO closed-loop",
    "learned": "Learned controller",
}
COLORS = {
    "uncompensated": "#8c8c8c",
    "ao_open_loop": "#5b8ff9",
    "ao_closed_loop": "#1f4e9c",
    "learned": "#d1495b",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# ---------------------------------------------------------------------------
# Figure 1 -- receiver-plane heatmaps
# ---------------------------------------------------------------------------

def figure_receiver_planes(split: str = "test") -> Path | None:
    manifest_path = DATA / f"case_{split}_manifest.json"
    if not manifest_path.exists():
        print(f"  skip receiver planes: {manifest_path.name} not found")
        return None
    man = json.loads(manifest_path.read_text())

    keys = [k for k in ["uncompensated", "ao_closed_loop", "learned"]
            if (DATA / f"case_{split}_{k}_receiver.npy").exists()]
    if not keys:
        print("  skip receiver planes: no receiver arrays")
        return None

    planes, extents = [], None
    for k in keys:
        arr = np.load(DATA / f"case_{split}_{k}_receiver.npy") * 1e-4  # W/cm^2
        planes.append(arr)
        side = json.loads((DATA / f"case_{split}_{k}.json").read_text())
        extents = side["arrays"]["extent_m"]

    # Common colour scale so the panels are honestly comparable.
    vmax = max(float(p.max()) for p in planes)
    half = 0.5 * RECEIVER_D * 1.9      # zoom to just outside the array
    ext_cm = [e * 100 for e in extents]

    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 5.0),
                             constrained_layout=True)
    if len(keys) == 1:
        axes = [axes]

    for ax, key, plane in zip(axes, keys, planes):
        im = ax.imshow(plane, origin="lower", extent=ext_cm, cmap="inferno",
                       vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.add_patch(Circle((0, 0), 0.5 * RECEIVER_D * 100, fill=False,
                            edgecolor="white", lw=1.6, ls="--"))

        # Red contour marks the PV damage ceiling.
        if plane.max() > CEILING:
            ny, nx = plane.shape
            xs = np.linspace(ext_cm[0], ext_cm[1], nx)
            ys = np.linspace(ext_cm[2], ext_cm[3], ny)
            ax.contour(xs, ys, plane, levels=[CEILING], colors="#00e5ff",
                       linewidths=1.4)

        m = man["strategies"][key]
        over = "  CEILING BREACHED" if m["ceiling_violated"] else ""
        ax.set_title(
            f"{PRETTY[key]}\n"
            f"$\\eta$={m['coupling_efficiency'] * 100:.1f}%   "
            f"peak={m['peak_irradiance_W_cm2']:.1f} W/cm$^2${over}\n"
            f"mismatch={m['string_mismatch_factor']:.3f}",
            fontsize=9)
        ax.set_xlim(-half * 100, half * 100)
        ax.set_ylim(-half * 100, half * 100)
        ax.set_xlabel("x, crosswind  [cm]")
        ax.grid(False)
    axes[0].set_ylabel("y  [cm]")

    cb = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.015)
    cb.set_label("irradiance  [W/cm$^2$]")
    cb.ax.axhline(CEILING, color="#00e5ff", lw=1.4)

    c = man["conditions"]
    fig.suptitle(
        f"Receiver plane at 2 km  |  5 kW, 1064 nm, flat-top $m$=6  |  "
        f"30 cm PV array (dashed), 10 W/cm$^2$ ceiling (cyan)\n"
        f"$C_n^2$={10 ** c['log10_cn2']:.2e} m$^{{-2/3}}$, "
        f"wind {c['wind_speed']:.1f} m/s, RH {c['relative_humidity'] * 100:.0f}%, "
        f"T {c['temperature_k']:.1f} K   |   selected illustrative case "
        f"(test #{man['sample_index']}), not typical",
        fontsize=10)
    fig.get_layout_engine().set(h_pad=0.10, hspace=0.06)

    out = FIGS / f"receiver_planes_{split}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2 -- benchmark comparison across splits
# ---------------------------------------------------------------------------

def figure_benchmarks(tag: str = "safe") -> Path | None:
    path = DOCS / f"module2_results_{tag}.json"
    if not path.exists():
        path = DOCS / "module2_results.json"
    if not path.exists():
        print("  skip benchmarks: no results json")
        return None
    res = json.loads(path.read_text())

    splits = [s for s in ["test", "ood", "bloom_only"] if s in res]
    keys = ["uncompensated", "ao_open_loop", "ao_closed_loop", "learned"]
    metrics = [
        ("delivered_W_mean", "Delivered electrical proxy  [W]", None),
        ("mismatch_mean", "PV string mismatch factor", (0, 1)),
        ("ceiling_violation_rate", "Ceiling violation rate", (0, 1.05)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0),
                             constrained_layout=True)
    width = 0.2
    xs = np.arange(len(splits))

    for ax, (field, label, ylim) in zip(axes, metrics):
        for j, key in enumerate(keys):
            vals = [res[s]["summary"][key][field] for s in splits]
            err = None
            if field == "delivered_W_mean":
                err = [res[s]["summary"][key].get("delivered_W_std", 0.0)
                       for s in splits]
            ax.bar(xs + (j - 1.5) * width, vals, width, label=PRETTY[key],
                   color=COLORS[key], yerr=err, capsize=2.5,
                   error_kw={"lw": 0.8, "alpha": 0.6})
        ax.set_xticks(xs)
        ax.set_xticklabels([s.replace("_", "\n") for s in splits])
        ax.set_ylabel(label)
        if ylim:
            ax.set_ylim(*ylim)
        if field == "ceiling_violation_rate":
            ax.axhline(0.0, color="k", lw=0.8)
            ax.set_title("lower is better (0 = never exceeds 10 W/cm$^2$)")
        elif field == "mismatch_mean":
            ax.set_title("higher is better (1 = perfectly uniform)")
        else:
            ax.set_title("higher is better")

    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9)
    fig.suptitle(f"Controller benchmark ({tag} objective)  |  "
                 f"error bars = 1 s.d. across samples", fontsize=10)

    out = FIGS / f"benchmarks_{tag}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3 -- training curves
# ---------------------------------------------------------------------------

def figure_training(tags: tuple[str, ...] = ("safe", "constrained",
                                             "unconstrained")) -> Path | None:
    fig, ax1 = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax2 = ax1.twinx()
    ax2.grid(False)
    plotted = False

    styles = {"safe": ("-", "#1f4e9c"),
              "constrained": ("-.", "#e8a33d"),
              "unconstrained": ("--", "#d1495b")}
    for tag in tags:
        p = DOCS / f"module2_results_{tag}.json"
        if not p.exists():
            continue
        hist = json.loads(p.read_text()).get("training_history", [])
        if not hist:
            continue
        plotted = True
        ls, col = styles.get(tag, ("-", "#444444"))
        ep = [h["epoch"] for h in hist]
        ax1.plot(ep, [h["loss"] for h in hist], ls, color=col,
                 label=f"loss ({tag})", lw=1.6)
        ax2.plot(ep, [h["delivered_W"] for h in hist], ls, color=col,
                 alpha=0.45, lw=1.4, label=f"delivered ({tag})")

    if not plotted:
        plt.close(fig)
        print("  skip training curve: no history")
        return None

    ax1.set_xlabel("epoch")
    ax1.set_ylabel("training loss  ( -delivered/$P_{tx}$ + $\\lambda\\cdot$overshoot )")
    ax2.set_ylabel("delivered electrical proxy  [W]")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax1.set_title("End-to-end training through the differentiable propagator")

    out = FIGS / "training_curves.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4 -- beam cross-section along the path (from the slice cubes)
# ---------------------------------------------------------------------------

def figure_path_profile(split: str = "test") -> Path | None:
    keys = [k for k in ["uncompensated", "learned"]
            if (DATA / f"case_{split}_{k}_slices.npy").exists()]
    if not keys:
        print("  skip path profile: no slice cubes")
        return None

    fig, axes = plt.subplots(len(keys), 1, figsize=(9.0, 2.3 * len(keys) + 1),
                             constrained_layout=True, sharex=True)
    if len(keys) == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        cube = np.load(DATA / f"case_{split}_{key}_slices.npy")  # [S, Ny, Nx]
        side = json.loads((DATA / f"case_{split}_{key}.json").read_text())
        z = side["slice_z_m"]
        ext = side["arrays"]["extent_m"]
        mid = cube.shape[1] // 2
        strip = cube[:, mid, :].T * 1e-4                       # [Nx, S], W/cm^2

        im = ax.imshow(strip, origin="lower", aspect="auto", cmap="magma",
                       extent=[z[0], z[-1], ext[0] * 100, ext[1] * 100],
                       norm=matplotlib.colors.LogNorm(
                           vmax=float(strip.max()),
                           vmin=max(float(strip.max()) * 1e-4, 1e-6)))
        ax.axhline(0.5 * RECEIVER_D * 100, color="w", ls="--", lw=0.9)
        ax.axhline(-0.5 * RECEIVER_D * 100, color="w", ls="--", lw=0.9)
        ax.set_ylabel("x, crosswind [cm]")
        ax.set_title(PRETTY[key], fontsize=9)
        ax.grid(False)
        ax.set_ylim(-40, 40)
        fig.colorbar(im, ax=ax, pad=0.01, label="W/cm$^2$")

    axes[-1].set_xlabel("propagation distance  [m]")
    fig.suptitle("Beam cross-section along the 2 km path (y = 0 cut).  "
                 "Dashed lines: 30 cm receiver aperture.  Wind toward +x.",
                 fontsize=10)

    out = FIGS / f"path_profile_{split}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 5 -- annotate the Blender render
# ---------------------------------------------------------------------------

def figure_blender_annotated(split: str = "test") -> Path | None:
    """Composite labels onto the Blender render.

    The 3D scene is rendered WITHOUT text. Placing labels in world space made
    them collide in screen space and occlude the beams; compositing here gives
    legible, consistently-typeset annotation and matches the other figures.
    All numbers come from the manifest written by ai/export_case.py.
    """
    hero = FIGS / "blender_hero.png"
    manifest_path = DATA / f"case_{split}_manifest.json"
    if not hero.exists() or not manifest_path.exists():
        print("  skip blender annotation: render or manifest missing")
        return None
    man = json.loads(manifest_path.read_text())
    img = plt.imread(hero)

    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 160, h / 160), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.set_axis_off()

    c = man["conditions"]
    ax.text(0.018, 0.975,
            "Ground-to-UAV optical power beaming  |  5 kW CW, 1064 nm, "
            "flat-top $m$=6  |  2 km horizontal path",
            transform=ax.transAxes, va="top", ha="left",
            color="white", fontsize=13, fontweight="bold")
    ax.text(0.018, 0.933,
            f"$C_n^2$ = {10 ** c['log10_cn2']:.2e} m$^{{-2/3}}$     "
            f"wind = {c['wind_speed']:.1f} m/s (toward +x)     "
            f"RH = {c['relative_humidity'] * 100:.0f} %     "
            f"T = {c['temperature_k']:.1f} K     |     selected illustrative "
            f"case (test #{man['sample_index']}), not typical",
            transform=ax.transAxes, va="top", ha="left",
            color="#cfd6e4", fontsize=10)

    panels = [("uncompensated", 0.055), ("learned", 0.545)]
    for key, xf in panels:
        m = man["strategies"][key]
        delivered = m["p_captured_W"] * m["string_mismatch_factor"]
        breach = m["ceiling_violated"]
        title = ("UNCOMPENSATED" if key == "uncompensated"
                 else "AI-COMPENSATED")
        ax.text(xf, 0.305, title, transform=ax.transAxes,
                color="white", fontsize=13, fontweight="bold")
        ax.text(xf, 0.268,
                f"$\eta$ = {m['coupling_efficiency'] * 100:.1f} %\n"
                f"delivered = {delivered:.0f} W\n"
                f"peak = {m['peak_irradiance_W_cm2']:.2f} W/cm$^2$   "
                + ("BREACHES 10 W/cm$^2$" if breach else "under ceiling") +
                f"\nstring mismatch = {m['string_mismatch_factor']:.3f}",
                transform=ax.transAxes, va="top",
                color=("#ff6b6b" if breach else "#7ce38b"), fontsize=10.5,
                linespacing=1.55)

    # Range annotation at the two ends, in screen space so it cannot collide
    # with the metric blocks the way world-space ground ticks did.
    ax.annotate("UAV + 30 cm PV array\n2000 m", xy=(0.300, 0.655),
                xytext=(0.075, 0.790), xycoords="axes fraction",
                textcoords="axes fraction", color="#cfd6e4", fontsize=10,
                ha="left", va="bottom", linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color="#8c97aa", lw=1.0))
    ax.annotate("beam director\n0 m", xy=(0.735, 0.235),
                xytext=(0.620, 0.075), xycoords="axes fraction",
                textcoords="axes fraction", color="#cfd6e4", fontsize=10,
                ha="left", va="bottom", linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color="#8c97aa", lw=1.0))

    ax.text(0.018, 0.022,
            "Scales differ by axis (drawing convention, not a simulated "
            "effect): range compressed ~143 m per unit, transverse magnified "
            "5 units per m.\n"
            "Every luminous element is a direct texture mapping of a "
            "simulated irradiance .npy array from /sim. No artistic glow.",
            transform=ax.transAxes, va="bottom", ha="left",
            color="#9aa5b8", fontsize=8.6, linespacing=1.5)

    out = FIGS / "blender_hero_annotated.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    print("generating figures")
    for fn, args in [
        (figure_receiver_planes, ("test",)),
        (figure_benchmarks, ("safe",)),
        (figure_training, (("safe", "constrained", "unconstrained"),)),
        (figure_path_profile, ("test",)),
        (figure_blender_annotated, ("test",)),
    ]:
        out = fn(*args)
        if out:
            print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
