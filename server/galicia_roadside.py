"""Street-front Galician cierres on empty plots (no OSM building facing the road).

doors() only covers house street walls. Meadows / deep yards with a muro on the
verge need a separate pass. Placement rules:

  1. Orthophoto True (dark fence or light concrete band) → place
  2. Inside the Firmistáns village bbox → hashed side (photo often missing /
     false-negatives on grey block walls); still culled off carriageways/junctions
  3. Everywhere else → no hash fallback (that flooded Galicia)

BNE_GALICIA_ROADSIDE=off disables.
"""
import logging
import math
import os

import numpy as np

log = logging.getLogger("earthd.galicia_roadside")

ON = os.environ.get("BNE_GALICIA_ROADSIDE", "on") != "off"

CLEAR_M = 1.35
STEP_M = 2.4
BUILDING_NEAR_M = 28.0
MIN_SEG_M = 5.0
MIN_RUN = 3
JUNCTION_CLEAR_M = 6.0
ROAD_CULL_M = 1.0
GAP_EVERY_M = 16.0
GAP_HALF_M = 1.8

# Same hamlet box as site_roads — photo is unreliable here; allow a local hash.
FIRMISTANS_BBOX = (42.8250, -8.6215, 42.8292, -8.6155)  # la0, lo0, la1, lo1
# Low on purpose: 0.85 wallpapered every empty verge (2026-11-24). Prefer photo;
# hash only fills a minority of Firmistáns sides when PNOA is missing/uncertain.
FIRMISTANS_SHARE = 0.28


def _unit(v):
    v = np.asarray(v, np.float64)[:2]
    n = float(np.hypot(*v)) or 1.0
    return v / n


def _hash01(*parts):
    import furniture
    return furniture._h01(*(("es-roadside",) + parts))


def _in_firmistans(lat, lon):
    la0, lo0, la1, lo1 = FIRMISTANS_BBOX
    return la0 <= lat <= la1 and lo0 <= lon <= lo1


def _building_near(point, rings, reach, outward=None, road_pt=None):
    """True if any building on this roadside comes within reach m of point."""
    p = np.asarray(point, np.float64)[:2]
    r2 = float(reach) ** 2
    out = None if outward is None else np.asarray(outward, np.float64)[:2]
    rp = None if road_pt is None else np.asarray(road_pt, np.float64)[:2]
    for ring in rings:
        xy = np.asarray(ring, np.float64)[:, :2]
        if len(xy) < 2:
            continue
        if out is not None and rp is not None:
            if float(np.dot(xy.mean(0) - rp, out)) < 0.0:
                continue
        if (p[0] < xy[:, 0].min() - reach or p[0] > xy[:, 0].max() + reach or
                p[1] < xy[:, 1].min() - reach or p[1] > xy[:, 1].max() + reach):
            continue
        if float(np.min(np.sum((xy - p) ** 2, axis=1))) <= r2:
            return True
        for a, b in zip(xy, np.roll(xy, -1, axis=0)):
            ab = b - a
            L2 = float(np.dot(ab, ab)) or 1.0
            t = float(np.clip(np.dot(p - a, ab) / L2, 0.0, 1.0))
            d = p - (a + t * ab)
            if float(np.dot(d, d)) <= r2:
                return True
    return False


def _roads_pack(lines):
    starts, ends, halfs = [], [], []
    for ln in lines:
        pts = np.asarray(ln[0], np.float64)[:, :2]
        if len(pts) < 2:
            continue
        hw = float(ln[1]) if len(ln) > 1 else 3.0
        for a, b in zip(pts[:-1], pts[1:]):
            if float(np.hypot(*(b - a))) < 0.5:
                continue
            starts.append(a)
            ends.append(b)
            halfs.append(hw)
    if not starts:
        return None
    return (np.asarray(starts, np.float64), np.asarray(ends, np.float64),
            np.asarray(halfs, np.float64))


def _on_carriageway(centre, tangent, panel_m, roads):
    if roads is None:
        return False
    ends = np.array([centre - tangent * (panel_m / 2), centre,
                     centre + tangent * (panel_m / 2)])
    try:
        import fast
        fast.require(0, "points_near_segments")
        return bool(np.asarray(fast._ef.points_near_segments(
            ends, np.ascontiguousarray(roads[0], np.float64),
            np.ascontiguousarray(roads[1], np.float64),
            np.asarray(roads[2], np.float64) + ROAD_CULL_M)).any())
    except Exception:
        for s, e, h in zip(roads[0], roads[1], roads[2]):
            ab = e - s
            L2 = float(np.dot(ab, ab)) or 1.0
            for p in ends:
                t = float(np.clip(np.dot(p - s, ab) / L2, 0.0, 1.0))
                if float(np.hypot(*(p - (s + t * ab)))) < float(h) + ROAD_CULL_M:
                    return True
        return False


def _near_junction(centre, roads, skip_a, skip_b):
    if roads is None:
        return False
    p = np.asarray(centre, np.float64)[:2]
    r2 = JUNCTION_CLEAR_M ** 2
    sa = np.asarray(skip_a, np.float64)[:2]
    sb = np.asarray(skip_b, np.float64)[:2]
    for s, e in zip(roads[0], roads[1]):
        if ((np.allclose(s, sa, atol=0.05) and np.allclose(e, sb, atol=0.05)) or
                (np.allclose(s, sb, atol=0.05) and np.allclose(e, sa, atol=0.05))):
            continue
        ab = e - s
        L2 = float(np.dot(ab, ab)) or 1.0
        t = float(np.clip(np.dot(p - s, ab) / L2, 0.0, 1.0))
        d = p - (s + t * ab)
        if float(np.dot(d, d)) <= r2:
            return True
    return False


def _light_wall_yes(photo, centre, outward):
    """Bright grey concrete muro (dark-valley detector misses these).

    Must NOT fire on PNOA road edge paint: those white ribbons look like walls
    from nadir but sit on asphalt (streetfront.looks_like_road_paint).
    """
    import streetfront
    centre = np.asarray(centre, np.float64).reshape(2)
    outward = _unit(outward)
    if streetfront.looks_like_road_paint(photo, centre, outward):
        return False
    tangent = np.array([outward[1], -outward[0]], np.float64)
    pts = np.array([centre + tangent * t for t in (-2.0, 0.0, 2.0)])
    steps = np.array([-0.8, 0.0, 0.8, 1.6])
    ok = 0
    for p in pts:
        samples = p[None, :] + steps[:, None] * outward[None, :]
        L = photo.sample_float(photo.luma, samples)
        if not np.isfinite(L).all():
            continue
        # Peak on the fence line; toward-road sample must not be paved asphalt.
        if bool(photo.sample(photo.mask, samples[0:1])[0]):
            continue
        if float(L[1]) >= 95.0 and float(L[1]) > float(L[0]) + 8.0 and float(L[1]) > float(L[2]) + 6.0:
            ok += 1
    return ok >= 2


def _photo_detected(photo, centre, outward):
    """True / False / None (no photo or uncertain)."""
    if photo is None:
        return None
    import streetfront
    if streetfront.looks_like_road_paint(photo, centre, outward):
        return False
    hit = streetfront.has_street_fence(photo, centre, outward, depth=8.0)
    if hit is True:
        return True
    try:
        if _light_wall_yes(photo, centre, outward):
            return True
    except Exception:
        pass
    if hit is False:
        return False
    return None


def _runs_of_true(flags, min_run):
    keep = [False] * len(flags)
    i, n = 0, len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        if j - i >= min_run:
            for k in range(i, j):
                keep[k] = True
        i = j
    return keep


def rows(items, lines, x0, y0, photo, z_at, frame=None):
    """Forest rows of roadside cierres on empty Galician frontages."""
    if not ON or not lines:
        return []
    import buildings as bld
    import fences as fencesmod

    firmistans_tile = False
    if frame is not None:
        try:
            if not fencesmod.in_galicia(float(frame.lat0), float(frame.lon0)):
                return []
            firmistans_tile = _in_firmistans(float(frame.lat0), float(frame.lon0))
        except Exception:
            pass

    # Outside Firmistáns we need a photo; inside we can fall back to a local hash.
    if photo is None and not firmistans_tile:
        return []

    rings = []
    for spec, _, _ in items or ():
        if (spec.min_h or 0.0) > 0.5:
            continue
        ring = bld.drawn_ring(spec) + np.array([x0, y0], np.float64)
        rings.append(ring[:, :2])

    roads = _roads_pack(lines)
    out = []
    for li, ln in enumerate(lines):
        pts = np.asarray(ln[0], np.float64)[:, :2]
        if len(pts) < 2:
            continue
        half = float(ln[1]) if len(ln) > 1 else 3.0
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            length = float(np.hypot(*d))
            if length < MIN_SEG_M:
                continue
            tangent = d / length
            normal = np.array([-tangent[1], tangent[0]], np.float64)
            n_panels = max(1, int(math.floor(length / STEP_M)))
            for side, sign in enumerate((-1.0, 1.0)):
                outward = normal * sign
                seed = round(0.17 + 0.11 * li + 0.03 * side, 4)
                style = fencesmod.galicia_cierre(seed, 3.0, local=True)
                # Whole-side Firmistáns hash (continuous run, not per-panel noise).
                side_hash_ok = _hash01(seed, "side") < FIRMISTANS_SHARE
                cands = []
                for k in range(n_panels):
                    s = (k + 0.5) * length / n_panels
                    along_mod = (s + 3.0 * side) % GAP_EVERY_M
                    if abs(along_mod - GAP_EVERY_M / 2) < GAP_HALF_M and length > 12.0:
                        cands.append(None)
                        continue
                    centre_road = a + tangent * s
                    centre = centre_road + outward * (half + CLEAR_M)
                    if _near_junction(centre, roads, a, b):
                        cands.append(None)
                        continue
                    if _on_carriageway(centre, tangent, STEP_M, roads):
                        cands.append(None)
                        continue
                    at_firmistans = firmistans_tile
                    if frame is not None:
                        try:
                            la, lo, _ = frame.enu_to_geodetic(
                                float(centre[0]), float(centre[1]), 0.0)
                            if fencesmod._site_fence_covers(float(la), float(lo)):
                                cands.append(None)
                                continue
                            if not fencesmod.in_galicia(float(la), float(lo)):
                                cands.append(None)
                                continue
                            at_firmistans = _in_firmistans(float(la), float(lo))
                        except Exception:
                            pass
                    det = _photo_detected(photo, centre, outward)
                    if det is True:
                        # Photo-confirmed muro: place even if a house sits behind it
                        # (doors() often misses deep yards / walls // road but not facade).
                        cands.append(centre)
                        continue
                    if det is False:
                        # Trust a clear "no fence" from PNOA; do not hash-fill open lawns.
                        cands.append(None)
                        continue
                    # Hash fallback only on empty verges (no nearby house).
                    if _building_near(centre, rings, BUILDING_NEAR_M,
                                      outward=outward, road_pt=centre_road):
                        cands.append(None)
                        continue
                    if at_firmistans and side_hash_ok:
                        cands.append(centre)
                        continue
                    cands.append(None)
                flags = [c is not None for c in cands]
                # Photo-confirmed runs need MIN_RUN; Firmistáns hash sides keep all survivors
                # (already continuous by side_hash_ok).
                if photo is not None and not (firmistans_tile and side_hash_ok):
                    keep = _runs_of_true(flags, MIN_RUN)
                else:
                    keep = flags
                def _ground_z(xy):
                    """Terrain Z at xy; None if unreadable — never invent a pad height."""
                    if callable(z_at):
                        try:
                            return float(np.asarray(z_at(xy[0], xy[1])).ravel()[0])
                        except Exception:
                            return None
                    try:
                        return float(z_at)
                    except (TypeError, ValueError):
                        return None

                for centre, ok in zip(cands, keep):
                    if not ok or centre is None:
                        continue
                    z = _ground_z(centre)
                    if z is None:
                        continue
                    panel = fencesmod._french_panel_row(style, centre, tangent, STEP_M)
                    out.extend(fencesmod._forest_rows([panel], [z]))
                    if style == "gl_chain":
                        # Hedge sits plot-side of the panel — sample its own XY (road-cut slope).
                        hp = centre + outward * 0.70
                        hz = _ground_z(hp)
                        if hz is None:
                            continue
                        hedge = fencesmod._french_panel_row(
                            "hedge", hp, tangent, fencesmod.HEDGE_STEP_M)
                        out.extend(fencesmod._forest_rows([hedge], [hz]))
    if out:
        log.debug("galicia_roadside: panels+=%d", len(out))
    return out
