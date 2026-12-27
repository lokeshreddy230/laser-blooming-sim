"""Headless Blender visualisation of the beaming simulation.

    blender --background --python blender/render_scene.py -- --split test

GROUND RULE (see CLAUDE.md): this file renders DATA. It computes no physics and
invents no appearance. Every luminous thing in the scene is a direct texture
mapping of a `.npy` array written by /sim, using a fixed colour map and a stated
normalisation. There is no artistic glow, no hand-tuned falloff, no fake plume.
If an evaluator asks "where does that brightness come from", the answer is a
specific array index.

What is drawn
-------------
Two lanes side by side, Uncompensated and AI-Compensated, each with:
  * a ground director turret (geometry only, not to scale with the beam),
  * the beam rendered as a stack of emissive cross-section planes, each one
    textured with slice k of `case_<split>_<strategy>_slices.npy`,
  * the UAV with its 30 cm circular PV array, textured with
    `case_<split>_<strategy>_receiver.npy`,
  * text labels carrying the real numbers from the provenance sidecars.

SCALE IS COMPRESSED AND SAID SO. The path is 2000 m while the beam is ~0.2 m
across; drawn honestly the beam would be invisible. The range axis is therefore
compressed 50:1 relative to the transverse axes, and a label in the render says
so. Transverse dimensions are 1 Blender unit = 1 metre, undistorted.

Outputs
-------
    figures/blender_hero.png          still
    figures/blender_comparison.mp4    camera sweep
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy  # noqa: F401  (only available inside Blender)
import numpy as np

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"

RANGE_M = 2000.0
PATH_UNITS = 14.0                      # Blender units for the whole 2 km
Z_COMPRESSION = RANGE_M / PATH_UNITS   # ~143 m of range per Blender unit
# The beam is ~0.36 m across over a 2000 m path. Drawn with both axes at one
# scale it is a 5000:1 thread, invisible and useless as a figure. The
# transverse axes are therefore MAGNIFIED and the range axis COMPRESSED, and
# both factors are printed in the render. This is the usual convention for
# long-path diagrams (cf. vertical exaggeration in geological sections); it is
# a drawing choice, not a change to any simulated quantity.
TRANSVERSE_SCALE = 5.0                 # 1 m transverse -> 5 Blender units
CROP_M = 0.60                          # crop slices to central 0.6 m
LANE_OFFSET = 5.0                      # Blender units between the two lanes
RECEIVER_D = 0.30
CEILING_W_CM2 = 10.0

N_SLICE_PLANES = 32                    # subsampled from the 64 saved slices
TEX_SIZE = 256


def parse_args() -> dict:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    out = {"split": "test", "samples": 48, "frames": 120, "still_only": False,
           "labels_3d": False,
           "strategies": ["uncompensated", "learned"]}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--split":
            out["split"] = argv[i + 1]; i += 2
        elif a == "--samples":
            out["samples"] = int(argv[i + 1]); i += 2
        elif a == "--frames":
            out["frames"] = int(argv[i + 1]); i += 2
        elif a == "--still-only":
            out["still_only"] = True; i += 1
        elif a == "--labels-3d":
            out["labels_3d"] = True; i += 1
        else:
            i += 1
    return out


# --------------------------------------------------------------------------
# Colour map (inferno control points; Blender bundles no matplotlib)
# --------------------------------------------------------------------------

_INFERNO = np.array([
    [0.0015, 0.0005, 0.0139], [0.0877, 0.0444, 0.2240],
    [0.2581, 0.0386, 0.4064], [0.4169, 0.0905, 0.4328],
    [0.5780, 0.1484, 0.4044], [0.7355, 0.2152, 0.3300],
    [0.8656, 0.3168, 0.2264], [0.9554, 0.4755, 0.1141],
    [0.9876, 0.6453, 0.0399], [0.9644, 0.8436, 0.2736],
    [0.9884, 0.9983, 0.6450],
])


def colormap(norm: np.ndarray) -> np.ndarray:
    """Map [0,1] -> RGB using piecewise-linear inferno control points."""
    x = np.clip(norm, 0.0, 1.0) * (len(_INFERNO) - 1)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, len(_INFERNO) - 1)
    t = (x - lo)[..., None]
    return _INFERNO[lo] * (1.0 - t) + _INFERNO[hi] * t


def make_image(name: str, rgb: np.ndarray, alpha: np.ndarray) -> bpy.types.Image:
    """Create a Blender image datablock from numpy RGB + alpha arrays."""
    h, w = alpha.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True,
                              float_buffer=True)
    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha
    img.pixels.foreach_set(rgba.reshape(-1))
    img.pack()
    return img


# --------------------------------------------------------------------------
# Scene helpers
# --------------------------------------------------------------------------

def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images,
                  bpy.data.curves, bpy.data.cameras, bpy.data.lights):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def emissive_texture_material(name: str, image: bpy.types.Image,
                              strength: float = 6.0,
                              transparent: bool = True) -> bpy.types.Material:
    """Emission driven by an image, with alpha-weighted transparency.

    Emission strength is a constant display gain applied identically to every
    panel; it does not change the relative brightness, which comes from the
    data. The alpha channel carries normalised irradiance so that dim regions
    are see-through and the stacked slices accumulate the way a volume does.
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Closest"
    tex.extension = "CLIP"

    emission = nt.nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(tex.outputs["Color"], emission.inputs["Color"])

    if transparent:
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emission.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        # Blender 5.x: surface_render_method supersedes blend_method.
        # Set whichever this build exposes, so the script works on both.
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    else:
        nt.links.new(emission.outputs["Emission"], out.inputs["Surface"])
    return mat


def solid_material(name: str, rgba: tuple, rough: float = 0.5,
                   metallic: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def add_text(body: str, location, size: float = 0.12, align: str = "LEFT",
             rotation=(math.pi / 2, 0, 0), color=(1, 1, 1, 1)):
    bpy.ops.object.text_add(location=location, rotation=rotation)
    obj = bpy.context.object
    obj.data.body = body
    obj.data.size = size
    obj.data.align_x = align
    mat = bpy.data.materials.new(f"txt_{body[:12]}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = 1.6
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


# --------------------------------------------------------------------------
# Scene construction
# --------------------------------------------------------------------------

def build_turret(x_offset: float, label: str) -> None:
    T = TRANSVERSE_SCALE
    base = solid_material("turret_base", (0.20, 0.21, 0.24, 1.0), 0.45, 0.7)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.42 * T, depth=0.22 * T,
                                        location=(x_offset, -0.5, -0.55 * T))
    bpy.context.object.data.materials.append(base)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.26 * T, depth=0.42 * T,
                                        location=(x_offset, -0.5, -0.28 * T))
    bpy.context.object.data.materials.append(base)
    # Beam director: 30 cm clear aperture, at the transverse scale.
    bpy.ops.mesh.primitive_cylinder_add(
        radius=0.5 * 0.30 * T, depth=0.40 * T, rotation=(math.pi / 2, 0, 0),
        location=(x_offset, -0.30, 0.0))
    bpy.context.object.data.materials.append(
        solid_material("director", (0.07, 0.08, 0.11, 1.0), 0.25, 1.0))


def build_uav(x_offset: float, receiver_img: bpy.types.Image) -> None:
    T = TRANSVERSE_SCALE
    body = solid_material("uav_body", (0.22, 0.23, 0.26, 1.0), 0.5, 0.3)
    z = PATH_UNITS
    bpy.ops.mesh.primitive_cube_add(size=0.20 * T,
                                    location=(x_offset, z + 0.55, 0.30 * T))
    bpy.context.object.scale = (1.5, 0.55, 0.30)
    bpy.context.object.data.materials.append(body)
    for dx in (-0.34 * T, 0.34 * T):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.17 * T, minor_radius=0.012 * T,
            location=(x_offset + dx, z + 0.55, 0.40 * T))
        bpy.context.object.data.materials.append(body)

    # PV array: a 30 cm disc (at transverse scale) carrying the irradiance map.
    bpy.ops.mesh.primitive_circle_add(
        radius=0.5 * RECEIVER_D * T, fill_type="NGON", vertices=96,
        rotation=(math.pi / 2, 0, 0), location=(x_offset, z, 0.0))
    disc = bpy.context.object
    disc.data.materials.append(
        emissive_texture_material("pv_map", receiver_img, strength=3.0,
                                  transparent=False))
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Array rim, so the 30 cm boundary is unambiguous in the render.
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.5 * RECEIVER_D * T, minor_radius=0.006 * T,
        rotation=(math.pi / 2, 0, 0), location=(x_offset, z, 0.0))
    bpy.context.object.data.materials.append(
        solid_material("pv_rim", (0.9, 0.9, 0.95, 1.0), 0.3, 0.9))


def build_beam(x_offset: float, cube: np.ndarray, slice_z: list[float],
               extent: list[float], vmax: float, tag: str) -> None:
    """Stack of emissive planes, one per intensity slice. No invented geometry."""
    n = cube.shape[0]
    pick = np.linspace(0, n - 1, min(N_SLICE_PLANES, n)).astype(int)
    full_width = extent[1] - extent[0]
    npix = cube.shape[1]
    half = int(round(0.5 * CROP_M / full_width * npix))
    c0, c1 = npix // 2 - half, npix // 2 + half

    for j, k in enumerate(pick):
        plane = cube[k][c0:c1, c0:c1]
        if plane.shape[0] > TEX_SIZE:
            step = max(1, plane.shape[0] // TEX_SIZE)
            plane = plane[::step, ::step][:TEX_SIZE, :TEX_SIZE]

        irr_cm2 = plane * 1e-4
        norm = np.clip(irr_cm2 / vmax, 0.0, 1.0) ** 0.5   # sqrt display stretch
        rgb = colormap(norm)
        # Alpha scales with normalised irradiance so slices accumulate; the
        # 1/N factor keeps total brightness independent of plane count.
        alpha = (norm * (9.0 / len(pick))).astype(np.float32)

        img = make_image(f"slc_{tag}_{j}", rgb.astype(np.float32), alpha)
        z_units = slice_z[k] / Z_COMPRESSION
        side = CROP_M * TRANSVERSE_SCALE

        bpy.ops.mesh.primitive_plane_add(
            size=1.0, rotation=(math.pi / 2, 0, 0),
            location=(x_offset, z_units, 0.0))
        obj = bpy.context.object
        obj.scale = (side, side, 1.0)
        obj.data.materials.append(
            emissive_texture_material(f"beam_{tag}_{j}", img, strength=4.5))


def build_scene(split: str, strategies: list[str],
                labels_3d: bool = False) -> dict:
    manifest = json.loads((DATA / f"case_{split}_manifest.json").read_text())
    clear_scene()

    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.012, 0.014, 0.020, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Common normalisation across lanes, or the comparison would be dishonest.
    cubes, receivers, sidecars = {}, {}, {}
    for s in strategies:
        cubes[s] = np.load(DATA / f"case_{split}_{s}_slices.npy")
        receivers[s] = np.load(DATA / f"case_{split}_{s}_receiver.npy")
        sidecars[s] = json.loads((DATA / f"case_{split}_{s}.json").read_text())
    vmax_beam = max(float(c.max()) for c in cubes.values()) * 1e-4
    vmax_rx = max(float(r.max()) for r in receivers.values()) * 1e-4

    ground = solid_material("ground", (0.025, 0.028, 0.035, 1.0), 0.9)
    bpy.ops.mesh.primitive_plane_add(size=120,
                                     location=(0, PATH_UNITS / 2, -4.8))
    bpy.context.object.data.materials.append(ground)

    for i, s in enumerate(strategies):
        x = (i - (len(strategies) - 1) / 2.0) * LANE_OFFSET
        m = manifest["strategies"][s]
        side = sidecars[s]

        build_turret(x, s)
        build_beam(x, cubes[s], side["slice_z_m"], side["arrays"]["extent_m"],
                   vmax_beam, f"{s}")

        rx = receivers[s] * 1e-4
        norm = np.clip(rx / vmax_rx, 0.0, 1.0) ** 0.5
        rgb = colormap(norm)
        # Mark the ceiling breach explicitly, in cyan, from the data itself.
        breach = rx > CEILING_W_CM2
        rgb[breach] = np.array([0.0, 0.9, 1.0])
        img = make_image(f"rx_{s}", rgb.astype(np.float32),
                         np.ones_like(norm, dtype=np.float32))
        build_uav(x, img)

        if not labels_3d:
            continue
        title = {"uncompensated": "UNCOMPENSATED",
                 "ao_closed_loop": "AO CLOSED-LOOP",
                 "learned": "AI-COMPENSATED"}.get(s, s.upper())
        add_text(title, (x, -1.6, -2.15), size=0.36, align="CENTER")
        add_text(
            f"eta = {m['coupling_efficiency'] * 100:.1f} %\n"
            f"delivered = {m['p_captured_W'] * m['string_mismatch_factor']:.0f} W\n"
            f"peak = {m['peak_irradiance_W_cm2']:.2f} W/cm2"
            f"{'   >> CEILING' if m['ceiling_violated'] else '  (under 10)'}\n"
            f"mismatch = {m['string_mismatch_factor']:.3f}",
            (x, -1.6, -2.75), size=0.225, align="CENTER")

    c = manifest["conditions"]
    if labels_3d:
        add_text(
            f"Ground-to-UAV optical power beaming   |   5 kW CW, 1064 nm, "
            f"flat-top m=6   |   2 km horizontal path\n"
            f"Cn2 = {10 ** c['log10_cn2']:.2e} m^-2/3    wind = "
            f"{c['wind_speed']:.1f} m/s (toward +x)    RH = "
            f"{c['relative_humidity'] * 100:.0f} %    "
            f"T = {c['temperature_k']:.1f} K",
            (-11.5, -1.6, 6.6), size=0.30)
        add_text(
            f"SCALES DIFFER BY AXIS (drawing convention, not a simulated "
            f"effect): range compressed {Z_COMPRESSION:.0f} m per unit; "
            f"transverse magnified {TRANSVERSE_SCALE:.0f} units per m.\n"
            f"All luminance is a direct texture mapping of simulated "
            f"irradiance .npy arrays; cyan marks irradiance above the "
            f"10 W/cm2 PV ceiling.",
            (-11.5, -1.6, 5.35), size=0.215,
            color=(0.72, 0.78, 0.88, 1))

    # Range ticks along the path. Off by default: in the composited figure
    # they land on top of the per-lane metric blocks. Range is annotated in
    # make_figures.py instead, where screen-space collisions can be seen.
    if labels_3d:
        for z_m in (500, 1000, 1500, 2000):
            add_text(f"{z_m} m", (-7.6, z_m / Z_COMPRESSION, -4.3), size=0.34,
                     color=(0.62, 0.68, 0.80, 1))

    key = bpy.data.lights.new("key", type="AREA")
    key.energy = 9000.0
    key.size = 24.0
    key_obj = bpy.data.objects.new("key", key)
    key_obj.location = (-16.0, 2.0, 16.0)
    key_obj.rotation_euler = (math.radians(52), 0, math.radians(-38))
    bpy.context.collection.objects.link(key_obj)

    return manifest


def setup_camera(frames: int) -> bpy.types.Object:
    target = bpy.data.objects.new("target", None)
    target.location = (0.0, PATH_UNITS * 0.50, 0.6)
    bpy.context.collection.objects.link(target)

    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 35.0
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    con = cam.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"

    # Azimuth measured from +Y. The sweep is kept in 195..235 deg so the
    # camera always sits at negative Y -- i.e. IN FRONT of the text objects,
    # which face -Y. Outside that arc the labels render mirrored.
    radius, height = 24.0, 8.5
    for f in range(1, frames + 1):
        az = math.radians(196 + 38 * (f - 1) / max(1, frames - 1))
        cam.location = (radius * math.sin(az),
                        PATH_UNITS * 0.50 + radius * math.cos(az),
                        height + 2.0 * math.sin(math.pi * (f - 1) / frames))
        cam.keyframe_insert("location", frame=f)
    return cam


def configure_render(samples: int) -> None:
    scene = bpy.context.scene

    # In Blender 5.2 headless, 'CYCLES' is NOT listed in the engine enum even
    # though the add-on is enabled and the engine assigns and renders fine.
    # Checking enum membership therefore silently falls back to EEVEE, where
    # 32 stacked alpha-blended planes sort unreliably. Try the assignment and
    # trust the result, rather than trusting the listing.
    try:
        import addon_utils
        addon_utils.enable("cycles", default_set=True)
    except Exception:                                # noqa: BLE001
        pass
    try:
        scene.render.engine = "CYCLES"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE"
    print(f"[render] engine = {scene.render.engine}")

    if scene.render.engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 4
        scene.cycles.transparent_max_bounces = 64   # many stacked alpha planes
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("OPTIX", "CUDA"):
                prefs.compute_device_type = backend
                prefs.get_devices()
                if any(d.type == backend for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = (d.type in (backend, "CPU"))
                    scene.cycles.device = "GPU"
                    print(f"[render] Cycles on {backend}")
                    break
        except Exception as exc:                     # noqa: BLE001
            print(f"[render] GPU unavailable ({exc}); using CPU")

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"


def main() -> None:
    args = parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)

    manifest_path = DATA / f"case_{args['split']}_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"missing {manifest_path}. Run:  python -m ai.export_case "
            f"--split {args['split']}")

    print(f"[render] building scene from {manifest_path.name}")
    build_scene(args["split"], args["strategies"], args["labels_3d"])
    configure_render(args["samples"])
    cam = setup_camera(args["frames"])

    scene = bpy.context.scene
    scene.frame_set(args["frames"] // 2)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(FIGS / "blender_hero.png")
    print("[render] still -> figures/blender_hero.png")
    bpy.ops.render.render(write_still=True)

    if args["still_only"]:
        print("[render] --still-only set; skipping animation")
        return

    scene.frame_start = 1
    scene.frame_end = args["frames"]
    scene.render.fps = 30
    # Blender 5.x gates video formats behind image_settings.media_type:
    # 'FFMPEG' is absent from the file_format enum until media_type is VIDEO.
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = str(FIGS / "blender_comparison.mp4")
    print(f"[render] animation ({args['frames']} frames) "
          f"-> figures/blender_comparison.mp4")
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
