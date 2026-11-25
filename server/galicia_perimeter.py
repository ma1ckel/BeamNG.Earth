"""Phase B: Galician yard cierre along house footprint edges (not radial zig-zag).

When PhotoPaving confirms a fence around a dwelling, place gl_* panels on the
non-street sides, offset outward from each footprint edge — parallel to the
finca wall, like site_fences / 43B. Street front remains doors/_galicia_front_fence.
BNE_GALICIA_PERIMETER=off disables.
"""
import logging
import math
import os

import numpy as np

import dnp

log = logging.getLogger("earthd.galicia_perimeter")

ON = os.environ.get("BNE_GALICIA_PERIMETER", "on") != "off"

# Photo gate (kept for tests / optional confirmation).
N_ANGLES = 48
R_MIN_OUT_M = 2.0
R_MAX_OUT_M = 12.0
R_STEP_M = 0.5
ARC_MIN_SCORE = 0.42
RING_COVER = 0.40
STREET_HALF_DEG = 55.0
MIN_EDGE_M = 3.5
GAP_HALF_M = 1.8
# Offset of the cierre from the drawn house wall toward the yard / neighbours.
YARD_OUT_M = 3.5
ROAD_CLEAR_M = 1.0   # match buildings.GALICIA_ROAD_CLEAR — murros sit near the verge
EDGE_PROBE_SCORE = 0.38   # per-edge photo confirm (softer than full ring)


def _unit(v):
    v = np.asarray(v, np.float64)
    n = float(np.hypot(*v[:2])) or 1.0
    return v[:2] / n


def _ray_ring_dist(c, direction, ring):
    """Distance from c along direction to the first crossing of ring edges, or None."""
    c = np.asarray(c, np.float64)[:2]
    d = _unit(direction)
    ring = np.asarray(ring, np.float64)[:, :2]
    best = None
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        e = b - a
        det = d[0] * e[1] - d[1] * e[0]
        if abs(det) < 1e-12:
            continue
        w = a - c
        t = (w[0] * e[1] - w[1] * e[0]) / det
        u = (w[0] * d[1] - w[1] * d[0]) / det
        if t > 0.05 and 0.0 <= u <= 1.0:
            if best is None or t < best:
                best = float(t)
    return best


def _street_direction(ring_abs, lines):
    """Unit vector from house centroid toward nearest road centreline, or None."""
    if not lines:
        return None
    c = np.asarray(ring_abs, np.float64)[:, :2].mean(0)
    best_d, best_v = 1e9, None
    for ln in lines:
        pts = np.asarray(ln[0], np.float64)[:, :2]
        if len(pts) < 2:
            continue
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            L2 = float(np.dot(ab, ab)) or 1.0
            t = float(np.clip(np.dot(c - a, ab) / L2, 0.0, 1.0))
            q = a + t * ab
            v = c - q
            dist = float(np.hypot(*v))
            if dist < best_d:
                best_d, best_v = dist, v
    if best_v is None or best_d > 40.0:
        return None
    return -_unit(best_v)


def trace_yard_ring(photo, ring, street_dir=None):
    """(pts (n,2), scores (n,), street_dir) of a candidate fence ring, or (None, None, street_dir).

    Samples rays from the house centroid; picks the radius of max fence_score outside the footprint.
    Used as a yes/no gate; placement itself follows footprint edges (see edge_arcs).
    """
    import streetfront
    if photo is None or not hasattr(photo, "fence_score"):
        return None, None, street_dir
    ring = np.asarray(ring, np.float64)[:, :2]
    if len(ring) < 3:
        return None, None, street_dir
    c = ring.mean(0)
    pts = np.zeros((N_ANGLES, 2), np.float64)
    scores = np.zeros(N_ANGLES, np.float64)
    for i in range(N_ANGLES):
        ang = 2.0 * math.pi * i / N_ANGLES
        direction = np.array([math.cos(ang), math.sin(ang)], np.float64)
        r0 = _ray_ring_dist(c, direction, ring)
        if r0 is None:
            r0 = 4.0
        best_s, best_r = -1.0, r0 + 6.0
        for r in np.arange(r0 + R_MIN_OUT_M, r0 + R_MAX_OUT_M + 1e-6, R_STEP_M):
            p = c + direction * float(r)
            s = float(photo.fence_score(np.array([p - direction * 1.0]),
                                        np.array([direction]))[0])
            if s > best_s:
                best_s, best_r = s, float(r)
        pts[i] = c + direction * best_r
        scores[i] = best_s
    if float((scores >= ARC_MIN_SCORE).mean()) < RING_COVER:
        return None, None, street_dir
    return pts, scores, street_dir


def _outward_normal(a, b, centroid):
    """Unit normal of edge a→b pointing away from the house centroid."""
    t = _unit(b - a)
    n = np.array([-t[1], t[0]], np.float64)
    mid = 0.5 * (a + b)
    if float(np.dot(mid + n - centroid, mid + n - centroid)) < float(
            np.dot(mid - n - centroid, mid - n - centroid)):
        n = -n
    return t, n


def _edge_photo_ok(photo, a, b, outward, yard_out):
    """True if the orthophoto shows a fence along this edge (or photo unavailable)."""
    if photo is None or not hasattr(photo, "fence_score"):
        return True
    mid = 0.5 * (np.asarray(a, np.float64) + np.asarray(b, np.float64))
    probe = mid + outward * yard_out
    s = float(photo.fence_score(np.array([probe - outward * 1.0]),
                                np.array([outward]))[0])
    return s >= EDGE_PROBE_SCORE


def edge_arcs(ring, street_dir, photo=None, yard_out=YARD_OUT_M):
    """Polylines parallel to each non-street footprint edge, offset outward by yard_out.

    Unlike the old radial ring, every segment is colinear with a house wall — so the
    muro follows the finca line (same idea as cadastral site_fences / 43B).
    """
    ring = np.asarray(ring, np.float64)[:, :2]
    if len(ring) < 3:
        return []
    c = ring.mean(0)
    sd = _unit(street_dir) if street_dir is not None else None
    cos_cut = math.cos(math.radians(STREET_HALF_DEG))
    arcs = []
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        length = float(np.hypot(*(b - a)))
        if length < MIN_EDGE_M:
            continue
        tangent, outward = _outward_normal(a, b, c)
        if sd is not None and float(np.dot(outward, sd)) > cos_cut:
            continue  # street front — doors/_galicia_front_fence owns that side
        if not _edge_photo_ok(photo, a, b, outward, yard_out):
            continue
        a2 = a + outward * yard_out
        b2 = b + outward * yard_out
        arcs.append(np.vstack([a2, b2]))
    return arcs


def _panels_along(arc, style, z, seed, inward=None, roads=None):
    """Forest rows of gl_* panels (and optional hedge) along an open arc."""
    import fences as fencesmod
    pending = []
    for a, b in zip(arc[:-1], arc[1:]):
        d = b - a
        length = float(np.hypot(*d))
        if length < 0.66:
            continue
        count = max(1, int(math.ceil(length / fencesmod.PANEL_M)))
        tangent = d / length
        for i in range(count):
            centre = a + d * ((i + 0.5) / count)
            panel_m = length / count
            along = float(np.dot(centre - arc[0], tangent))
            mid = 0.5 * length
            if length > 8.0 and abs(along - mid) < GAP_HALF_M:
                continue
            if roads is not None and len(roads[0]):
                ends = np.array([centre - tangent * (panel_m / 2), centre,
                                 centre + tangent * (panel_m / 2)])
                try:
                    import fast
                    fast.require(0, "points_near_segments")
                    if np.asarray(fast._ef.points_near_segments(
                            ends, np.ascontiguousarray(roads[0], np.float64),
                            np.ascontiguousarray(roads[1], np.float64),
                            np.asarray(roads[2], np.float64) + ROAD_CLEAR_M)).any():
                        continue
                except Exception:
                    # Fallback: keep panel if fast unavailable (tests without .so).
                    halfs = np.asarray(roads[2], np.float64) + ROAD_CLEAR_M
                    skip = False
                    for s, e, h in zip(roads[0], roads[1], halfs):
                        ab = e - s
                        L2 = float(np.dot(ab, ab)) or 1.0
                        t = float(np.clip(np.dot(centre - s, ab) / L2, 0.0, 1.0))
                        if float(np.hypot(*(centre - (s + t * ab)))) < float(h):
                            skip = True
                            break
                    if skip:
                        continue
            pending.append(fencesmod._french_panel_row(style, centre, tangent, panel_m))
            if style == "gl_chain" and inward is not None:
                hp = centre + _unit(inward) * 0.70
                pending.append(fencesmod._french_panel_row("hedge", hp, tangent, fencesmod.HEDGE_STEP_M))
    if not pending:
        return []
    if callable(z):
        zs = [float(z(r[1], r[2])) for r in pending]
    else:
        zs = [float(z)] * len(pending)
    return fencesmod._forest_rows(pending, zs)


def _roads_from_lines(lines):
    """(starts, ends, halfwidths) for road-clearance culling, or None."""
    if not lines:
        return None
    starts, ends, halfs = [], [], []
    for ln in lines:
        pts = np.asarray(ln[0], np.float64)[:, :2]
        if len(pts) < 2:
            continue
        # halfwidth: line tuple is (pts, ...) — width unknown; use 3.5 m residential default.
        hw = 3.5
        if len(ln) > 1 and isinstance(ln[1], (int, float)):
            hw = float(ln[1])
        for a, b in zip(pts[:-1], pts[1:]):
            starts.append(a)
            ends.append(b)
            halfs.append(hw)
    if not starts:
        return None
    return (np.asarray(starts, np.float64), np.asarray(ends, np.float64),
            np.asarray(halfs, np.float64))


def rows(items, lines, x0, y0, photo, z_at, frame=None):
    """Forest rows for side/back Galician perimeters — aligned to footprint edges."""
    if not ON or photo is None or not items:
        return []
    import fences as fencesmod
    import buildings as bld
    out = []
    roads = _roads_from_lines(lines)
    for spec, gmin, gmax in items:
        if (spec.min_h or 0.0) > 0.5 or getattr(spec, "pilotis", None):
            continue
        if getattr(spec, "shop", None) or getattr(spec, "plain", None):
            continue
        cls = (spec.cls or "").lower()
        if cls in ("apartments", "industrial", "warehouse", "garage", "shed", "barn",
                   "church", "school", "parking", "greenhouse"):
            continue
        ring = bld.drawn_ring(spec) + np.array([x0, y0], np.float64)
        area = abs(float(bld._area2(ring[:, :2])))
        if not (60.0 <= area <= 450.0):
            continue
        if frame is not None:
            c = ring.mean(0)
            try:
                la, lo, _ = frame.enu_to_geodetic(float(c[0]), float(c[1]), 0.0)
                if fencesmod._site_fence_covers(float(la), float(lo)):
                    continue
                if not fencesmod.in_galicia(float(la), float(lo)):
                    continue
            except Exception:
                pass
        street_dir = _street_direction(ring, lines)
        # Photo gate: need a detectable fence somewhere around the house.
        pts, scores, street_dir = trace_yard_ring(photo, ring, street_dir)
        if pts is None:
            continue
        # Ring photo already confirmed a cierre; place on footprint edges (no per-edge zig-zag).
        arcs = edge_arcs(ring, street_dir, photo=None, yard_out=YARD_OUT_M)
        if not arcs:
            continue
        depth = YARD_OUT_M
        style = fencesmod.galicia_cierre(getattr(spec, "seed", 0.5) or 0.5,
                                         max(1.5, depth), local=True)

        def _z(x, y, _g=float(gmin), _fn=z_at):
            if _fn is None:
                return _g
            try:
                return float(np.asarray(_fn(x, y)).ravel()[0])
            except Exception:
                return _g

        c = ring.mean(0)
        for arc in arcs:
            inward = c - arc.mean(0)
            out.extend(_panels_along(arc, style, _z, getattr(spec, "seed", 0.5),
                                     inward=inward, roads=roads))
        log.debug("galicia_perimeter: %s edges style=%s panels+=%d",
                  getattr(spec, "cls", "?"), style, len(out))
    return out
