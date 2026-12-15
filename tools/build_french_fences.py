"""Build the mapped French boundary panels with the project's COLLADA exporter."""

import json
from pathlib import Path
import sys
import uuid

try:        # (first: numpy's AVX-512 kernels held back before anything imports numpy, tools/npyfirst.py)
    import npyfirst  # noqa: E402,F401
except ImportError:     # (loaded by its path into another process, a test: that process's entry point guards)
    pass
import numpy as np

from build_rail_crossing_props import Mesh, write_dae

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from fences import FR_HEIGHTS, GL_THICK_HALF_M, PANEL_M  # noqa: E402

VFS = "/levels/beamng_earth/art/shapes/beamngEarth"
OUT = ROOT / "mod/beamng_earth" / VFS.lstrip("/") / "fr_fences"
CATALOG = ROOT / "mod/beamng_earth/lua/ge/extensions/beamngEarth/frFenceAssets.lua"
HALF = PANEL_M / 2
COLOURS = {
    "limestone": ((1.02, .98, .90), "stone", 0.),
    "dark_stone": ((.62, .61, .59), "stone", 0.),
    "brick": ((.76, .43, .34), "brick", 0.),
    "render": ((.67, .63, .55), "stucco", 0.),
    "iron": ((.15, .19, .16), None, .45),
    "zinc": ((.47, .50, .48), None, .55),
    "anthracite": ((.18, .20, .21), None, .35),
    "wood": ((.67, .51, .42), "wood", 0.),
    "white": ((.85, .85, .81), None, 0.),
    # Galician cierres
    "concrete": ((.70, .69, .66), None, 0.),          # weathered plinth / posts
    "block": ((.64, .64, .62), "stone", 0.),           # unplastered concrete blocks
    "ochre_stone": ((.78, .68, .52), "stone", 0.),     # Galician schist / dry-stone
    "green_wire": ((.18, .38, .22), None, .40),        # plastic-coated green mesh
    "green_metal": ((.12, .28, .16), None, .50),       # green tubular posts / clamps
}


def material(name):
    return "bne_fr_fence_mat_" + name


def box(mesh, name, x, y, z, dx, dy, dz, axes=None):
    start = len(mesh.p)
    mesh.box(material(name), (x, y, z), (dx, dy, dz), axes)
    if COLOURS[name][1]:
        # Project in the plane of each face to keep the masonry courses level.
        for i in range(start, len(mesh.p), 4):
            axis = int(np.argmax(np.abs(mesh.n[i])))
            uv_axes = [(1, 2), (0, 2), (0, 1)][axis]
            mesh.uv[i:i + 4] = [tuple(p[list(uv_axes)]) for p in mesh.p[i:i + 4]]


def rail(mesh, name, a, b, radius):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    centre = (a + b) / 2
    length = float(np.linalg.norm(b - a))
    axis = (b - a) / length
    across = np.array([0., 1., 0.])
    normal = np.cross(axis, across)
    box(mesh, name, *centre, length / 2, radius, radius, (axis, across, normal))


def panel_gl_chain(far=False):
    """Thin Galician cierre: low concrete plinth + square posts + green chain-link."""
    mesh = Mesh()
    h = FR_HEIGHTS["gl_chain"]
    plinth = 0.45
    # Low weathered concrete wall (~15 cm thick).
    box(mesh, "concrete", 0., 0., plinth / 2, HALF, .08, plinth / 2)
    box(mesh, "concrete", 0., 0., plinth - .02, HALF, .095, .02)
    # Square concrete posts at the panel ends.
    for x in (-HALF + .05, HALF - .05):
        box(mesh, "concrete", x, 0., h / 2, .05, .05, h / 2)
    width = HALF - .12
    # Three tension wires + diagonal green chain-link.
    for z in (plinth + .05, (plinth + h) / 2, h - .08):
        box(mesh, "green_wire", 0., 0., z, width, .008, .008)
    height = h - plinth - .12
    step = .28 if far else .16
    for side in (-1., 1.):
        for start in np.arange(-width - height, width, step):
            lo, hi = max(start, -width), min(start + height, width)
            if hi - lo > .05:
                rail(mesh, "green_wire", (side * lo, .0, plinth + lo - start),
                     (side * hi, .0, plinth + hi - start), .009 if far else .005)
    return mesh


def panel_gl_hercules(far=False):
    """Medium Galician cierre: dry-stone base + green welded Hércules panels on posts."""
    mesh = Mesh()
    h = FR_HEIGHTS["gl_hercules"]
    base = 0.90
    # Dry-stone / schist base (~25–28 cm thick) with a flat cap.
    box(mesh, "ochre_stone", 0., 0., base / 2 - .02, HALF, .14, base / 2)
    box(mesh, "ochre_stone", 0., 0., base - .03, HALF, .16, .03)
    # Green tubular posts from the stone up.
    for x in (-HALF + .05, HALF - .05):
        mesh.cylinder(material("green_metal"), x, 0., base - .02, h, .028, caps=True)
        box(mesh, "green_metal", x, 0., h - .02, .035, .035, .02)
    width = HALF - .12
    mesh_bot, mesh_top = base + .04, h - .04
    # Three horizontal V-folds (rigidity) + vertical wires.
    for z in (mesh_bot + .02, (mesh_bot + mesh_top) / 2, mesh_top - .02):
        box(mesh, "green_wire", 0., 0., z, width, .012, .018)
    count = 10 if far else 18
    for x in np.linspace(-width + .03, width - .03, count):
        box(mesh, "green_wire", x, 0., (mesh_bot + mesh_top) / 2, .006, .006, (mesh_top - mesh_bot) / 2)
    return mesh


def panel_gl_block(far=False):
    """Thick Galician cierre: unplastered concrete-block wall + taller pillars."""
    mesh = Mesh()
    h = FR_HEIGHTS["gl_block"]
    wall_h = 1.70
    # ~20 cm thick block wall (half-Y .10).
    box(mesh, "block", 0., 0., wall_h / 2, HALF - .08, .10, wall_h / 2)
    # Taller cast pillars at the panel ends (stand ~25 cm above the wall).
    for x in (-HALF + .08, HALF - .08):
        box(mesh, "concrete", x, 0., h / 2, .10, .12, h / 2)
        box(mesh, "concrete", x, 0., h - .03, .11, .13, .03)
    if not far:
        # Mortar splash / course lines (subtle horizontal bands).
        for z in np.linspace(0.22, wall_h - .15, 5):
            box(mesh, "concrete", 0., .105, z, HALF - .10, .004, .012)
    return mesh


def panel(style, far=False):
    mesh = Mesh()
    h = FR_HEIGHTS[style]
    if style == "gl_chain":
        return panel_gl_chain(far)
    if style == "gl_hercules":
        return panel_gl_hercules(far)
    if style == "gl_block":
        return panel_gl_block(far)
    if style in {"limestone", "dark_stone"}:
        box(mesh, style, 0., 0., h / 2 - .035, HALF, .135, h / 2 - .015)
        box(mesh, style, 0., 0., h - .027, HALF, .16, .027)
        return mesh
    base = .44 if style == "brick" else .30 if style in {"iron", "mesh", "rails", "slats"} else .18
    masonry = "brick" if style == "brick" else "render"
    box(mesh, masonry, 0., 0., base / 2 - .025, HALF, .11, base / 2 + .025)
    box(mesh, masonry, 0., 0., base - .015, HALF, .135, .025)
    for x in (-HALF + .06, HALF - .06):
        box(mesh, masonry, x, 0., (h - .06) / 2 - .03, .075, .14, h / 2)
        box(mesh, "limestone", x, 0., h - .034, .092, .16, .034)
    width = HALF - .115
    if style in {"brick", "rails"}:
        fill = "wood" if style == "brick" else "anthracite"
        for z in np.linspace(base + .14, h - .13, 2 if style == "brick" else 4):
            box(mesh, fill, 0., 0., z, width, .025, .041 if style == "brick" else .053)
    elif style in {"wood", "slats", "iron"}:
        fill = {"wood": "wood", "slats": "white", "iron": "iron"}[style]
        for z in (base + .12, h - .19):
            box(mesh, fill, 0., .026, z, width, .024, .023)
        count = 12 if far else 18 if style == "slats" else 13
        for x in np.linspace(-width + .055, width - .055, count):
            top = h - .065 - (.08 * (1 - abs(x) / width) if style == "wood" else 0.)
            bar_width = .023 if style == "iron" else .043 if style == "slats" else .056
            box(mesh, fill, x, -.015, (base + top) / 2, bar_width, .022, (top - base) / 2)
            if style == "iron" and not far:
                rail(mesh, fill, (x - .034, -.015, base + .20), (x + .034, -.015, base + .29), .009)
    else:
        for z in (base + .025, h - .09):
            box(mesh, "zinc", 0., 0., z, width, .022, .022)
        height = h - base - .115
        step = .24 if far else .14
        for side in (-1., 1.):
            for start in np.arange(-width - height, width, step):
                lo, hi = max(start, -width), min(start + height, width)
                if hi - lo > .045:
                    rail(mesh, "zinc", (side * lo, .0, base + lo - start),
                         (side * hi, .0, base + hi - start), .010 if far else .006)
    return mesh


def gate_wood(far=False):
    """1.0 m wide x 1.5 m tall wood picket pedestrian gate (Firmistáns / site_fences)."""
    mesh = Mesh()
    half_w, h, base = 0.5, 1.5, 0.18
    # Low curb + cap matching fr_fence_wood.
    box(mesh, "render", 0., 0., base / 2 - .025, half_w, .11, base / 2 + .025)
    box(mesh, "render", 0., 0., base - .015, half_w, .135, .025)
    for x in (-half_w + .075, half_w - .075):
        box(mesh, "wood", x, 0., (h - .06) / 2 - .03, .075, .14, h / 2)
        box(mesh, "limestone", x, 0., h - .034, .092, .16, .034)
    width = half_w - .12
    for z in (base + .12, h - .19):
        box(mesh, "wood", 0., .026, z, width, .024, .023)
    count = 7 if far else 9
    for x in np.linspace(-width + .05, width - .05, count):
        top = h - .065 - .06 * (1 - abs(x) / max(width, 1e-6))
        box(mesh, "wood", x, -.015, (base + top) / 2, .05, .022, (top - base) / 2)
    if not far:
        # Simple latch / handle on the south-facing face (street side).
        box(mesh, "anthracite", 0.18, -0.05, 0.95, 0.04, 0.02, 0.015)
        box(mesh, "anthracite", 0.22, -0.07, 0.95, 0.015, 0.04, 0.015)
    return mesh


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    materials = {}
    for key, (colour, texture, metallic) in COLOURS.items():
        name = material(key)
        stage = {"baseColorFactor": [*colour, 1.], "roughnessFactor": .66 if metallic else .88,
                 "metallicFactor": metallic}
        if texture:
            stage["baseColorMap"] = f"{VFS}/fr_houses/{texture}.color.dds"
            stage["normalMap"] = f"{VFS}/fr_houses/{texture}.normal.dds"
        materials[name] = {"name": name, "mapTo": name, "class": "Material", "version": 1.5, "Stages": [stage],
                           "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth:" + name))}
    (OUT / "main.materials.json").write_text(json.dumps(materials, indent=2) + "\n", encoding="utf-8")
    lua = ["-- Generated by tools/build_french_fences.py", "return {"]
    for style, height in FR_HEIGHTS.items():
        group = f"fr_fence_{style}"
        name = "bne_" + group
        collision = Mesh()
        half_y = GL_THICK_HALF_M.get(style, .10)
        box(collision, "render", 0., 0., height / 2, HALF, half_y, height / 2)
        write_dae(OUT / f"{name}.dae", name, [(48, panel(style)), (2, panel(style, True))], collision)
        lua.append(f"  {group} = {{ '{VFS}/fr_fences/{name}', {height:g} }},")
    # Pedestrian gate used by site_fences (not a mapped French style).
    gate_h = 1.5
    gate_name = "bne_fr_gate_wood"
    gate_col = Mesh()
    box(gate_col, "render", 0., 0., gate_h / 2, 0.5, .10, gate_h / 2)
    write_dae(OUT / f"{gate_name}.dae", gate_name,
              [(48, gate_wood()), (2, gate_wood(True))], gate_col)
    lua.append(f"  fr_gate_wood = {{ '{VFS}/fr_fences/{gate_name}', {gate_h:g} }},")
    CATALOG.write_text("\n".join([*lua, "}", ""]), encoding="utf-8")


if __name__ == "__main__":
    build()
