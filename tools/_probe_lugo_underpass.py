#!/usr/bin/env python3
"""One-shot probe: Montero Rios / Carril das Flores (Lugo) grade separation.

Reports map tags, tag_level_ranges, gradesep spans (_gradesep_why), and final
level_ranges for nearby named roads. Also tries BNE_GRADESEP=on vs tunnels.
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))

import numpy as np  # noqa: E402

LAT, LON = 43.0107, -7.5525
RADIUS_M = 120.0
NAMES = ("montero", "carril das flores", "carril de las flores", "ronda da muralla")


def _near(feats, la, lo, radius):
    kx = 111320.0 * math.cos(math.radians(la))
    ky = 111320.0
    hit = []
    for i in range(len(feats)):
        dmin = None
        for part in feats.parts(i):
            for ring in part:
                d = np.hypot((ring[:, 1] - la) * ky, (ring[:, 0] - lo) * kx)
                if len(d):
                    m = float(d.min())
                    dmin = m if dmin is None else min(dmin, m)
        if dmin is not None and dmin <= radius:
            hit.append((dmin, i))
    hit.sort()
    return hit


def _name(feats, i):
    n = feats.attrs.get("name")
    if n is None:
        return ""
    v = n[i]
    return "" if v is None else str(v)


def _cls(feats, i):
    a = feats.attrs
    return f"{a.get('subtype', ['?'] * (i + 1))[i]}/{a.get('class', ['?'] * (i + 1))[i]}"


def _rules_for(feats, i, table):
    t = feats.rules.get(table)
    if t is None or len(t.feature) == 0:
        return []
    out = []
    for j, fi in enumerate(t.feature.tolist()):
        if int(fi) != i:
            continue
        out.append((float(t.start[j]), float(t.end[j]), t.value[j]))
    return out


def _dump_row(roads_mod, feats, i, label):
    print(f"\n=== {label} row={i} id={feats.ids[i]} {_cls(feats, i)!r} name={_name(feats, i)!r} ===")
    print(f"  flags: {_rules_for(feats, i, 'flags')}")
    print(f"  level: {_rules_for(feats, i, 'level')}")
    print(f"  tag_level_ranges: {roads_mod.tag_level_ranges(feats, i)}")
    print(f"  level_ranges:     {roads_mod.level_ranges(feats, i)}")
    bp = roads_mod.bridge_parts(feats, i)
    tp = roads_mod.tunnel_parts(feats, i)
    print(f"  bridge_parts: {len(bp)}  tunnel_parts: {len(tp)}")


def _run(mode):
    os.environ["BNE_GRADESEP"] = mode
    # Re-import gradesep with the env picked up (module-level MODE/ON/TUNNELS).
    for mod in ("gradesep", "roads"):
        sys.modules.pop(mod, None)
    import gradesep
    import roads
    import mapcells
    import mapdata as mapdatamod
    import netfetch
    import dem as demmod

    # Force gradesep constants from env (module already evaluated MODE).
    gradesep.MODE = mode
    gradesep.ON = mode == "on"
    gradesep.TUNNELS = mode in ("on", "tunnels")

    cache = os.path.join(os.path.expanduser("~"), ".cache", "beamng-earth")
    net = netfetch.Fetcher()
    md = mapdatamod.MapData(cache, fetcher=net)
    key = mapcells.cell_of(LAT, LON)
    print(f"\n######## BNE_GRADESEP={mode!r}  cell={key} center={key.center()}  point=({LAT},{LON})")
    cell = md.cell(key, layers=("roads",))
    feats = cell.layers.get("roads")
    if feats is None:
        print("  NO ROADS LAYER")
        return

    near = _near(feats, LAT, LON, RADIUS_M)
    named = []
    for d, i in near:
        nm = _name(feats, i).lower()
        if any(s in nm for s in NAMES):
            named.append((d, i, _name(feats, i)))
    print(f"  roads within {RADIUS_M} m: {len(near)}; named matches: {len(named)}")
    for d, i, nm in named:
        print(f"    {d:5.1f} m  row={i}  {_cls(feats, i)}  {nm!r}")

    # Probe every named match, plus the closest few roads regardless of name.
    seen = set()
    for d, i, nm in named:
        _dump_row(roads, feats, i, f"{nm} ({d:.0f} m)")
        seen.add(i)
    for d, i in near[:8]:
        if i in seen:
            continue
        _dump_row(roads, feats, i, f"near ({d:.0f} m)")
        seen.add(i)

    why = feats.__dict__.get("_gradesep_why")
    spans = feats.__dict__.get("_bnge_gradesep")
    got = spans(feats) if callable(spans) else None
    print(f"\n  gradesep spans (own cell rows): {got}")
    print(f"  _gradesep_why: {why}")

    # DEM samples around the point (upper vs lower feel).
    dem = demmod.Dem(os.path.join(cache, "dem"), fetcher=net)
    offs = [(0, 0), (0, 20), (0, -20), (20, 0), (-20, 0), (40, 0), (-40, 0), (0, 40), (0, -40)]
    print("  DEM samples (m offsets E/N @ zoom 15):")
    for de, dn in offs:
        la = LAT + dn / 111320.0
        lo = LON + de / (111320.0 * math.cos(math.radians(LAT)))
        z = float(np.asarray(dem.sample(np.array([la]), np.array([lo]), 15), np.float64)[0])
        print(f"    E{de:+4d} N{dn:+4d}  z={z:.2f}")


def main():
    for mode in ("tunnels", "on"):
        _run(mode)


if __name__ == "__main__":
    main()
