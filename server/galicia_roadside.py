"""Street-front Galician cierres from PNOA fence cues.

Placement: PNOA True / strong fence_score → segment.
Reject white curb paint and open aprons without a dark wall body (pharmacy).
Do not require cast-shadow on every hit (too many real murros were dropped).

Post-detect:
- Bridge gaps ≤ GAP_FILL_MAX_M between hits (tree canopy / brief miss) if the
  chord stays off the carriageway; longer veg-only bridge up to BRIDGE_MAX_M.
- Emit one A→B run per side; close corners with B→D.
- Never place a muro on/near the carriageway.
  Effective edge = max(OSM half, PNOA asphalt edge); then + ROAD_CLEAR_M.

BNE_GALICIA_ROADSIDE=off disables.
"""
import logging
import math
import os

import numpy as np

log = logging.getLogger("earthd.galicia_roadside")

ON = os.environ.get("BNE_GALICIA_ROADSIDE", "on") != "off"

CLEAR_M = 1.35
# Probe setbacks from the OSM asphalt edge; first usable must clear ROAD_CLEAR_M
# past the *effective* (photo) edge after cull.
SETBACKS_M = (2.8, 3.5, 4.5, 5.5)
STEP_M = 2.4
# Allow short OSM facets around curves (was 4 m — skipped corner edges).
MIN_SEG_M = 2.0
# One confirmed sample is enough — do not wait for a long run.
MIN_RUN = 1
# Fill any hit–hit gap up to this length if the chord stays off the road (veg occlusion).
GAP_FILL_MAX_M = 5.0
# Longer vegetation-only bridge between confirmed hits.
BRIDGE_MAX_M = 12.0
VEG_GREEN_SHARE = 0.40
# Break a run when consecutive hit bearings diverge more than this (degrees).
BREAK_ANGLE_DEG = 28.0
# Break when lateral setback jumps between consecutive hits.
BREAK_SETBACK_M = 1.1
# Corner closer: segment 3 connects end of run 1 (B) to end of run 2 (D).
CORNER_ANGLE_DEG = 8.0
CORNER_GAP_MIN_M = 0.8
CORNER_GAP_MAX_M = 22.0
CORNER_VERTEX_M = 2.0
# Skip B→D when a parallel gl_* already sits clearly *inland* of the connector
# (perimeter yard wall). Do not match own verge runs — that wiped corner walls.
INLAND_DUP_M = 5.0
INLAND_DUP_ANG_DEG = 30.0
INLAND_SEP_M = 1.8  # existing wall must be this much farther from the road than B→D
# Gap-fill connectors must stay within this bearing of a parent run (else it's a corner).
GAP_FILL_ALIGN_DEG = 28.0

# Kept for tests / debug (hash inventing is off).
FIRMISTANS_BBOX = (42.8250, -8.6215, 42.8292, -8.6155)  # la0, lo0, la1, lo1
FIRMISTANS_SHARE = 0.0
BUILDING_NEAR_M = 0.0
GAP_EVERY_M = 0.0
GAP_HALF_M = 0.0
# Off: junction cull was blanking corner samples and leaving "teeth" gaps.
JUNCTION_CLEAR_M = 0.0
# Muro must sit at least this far past the *effective* asphalt edge (OSM or PNOA).
# 2.75 m: previous 2.0 still left wall tips a car could clip on curves.
ROAD_CLEAR_M = 2.75
# How far from the centreline to search for the PNOA asphalt rim.
ROAD_PHOTO_EDGE_REACH_M = 12.0
# Photo asphalt under the probe is a hard veto within this reach of OSM half.
ROAD_PHOTO_REACH_M = 4.5
# Legacy alias used by older call sites / tests.
ROAD_CULL_M = ROAD_CLEAR_M

# Panel kind codes for bridging.
_HIT, _VEG, _MISS = 0, 1, 2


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
    """Unused in rows(); kept so older tests can still import the helper."""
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


def _segment_touches(p, a, b, reach=1.5):
    """True if point p is within reach of segment ab (endpoint or mid-span)."""
    p = np.asarray(p, np.float64)[:2]
    a = np.asarray(a, np.float64)[:2]
    b = np.asarray(b, np.float64)[:2]
    r2 = float(reach) ** 2
    if float(np.dot(p - a, p - a)) <= r2 or float(np.dot(p - b, p - b)) <= r2:
        return True
    ab = b - a
    L2 = float(np.dot(ab, ab)) or 1.0
    t = float(np.clip(np.dot(p - a, ab) / L2, 0.0, 1.0))
    d = p - (a + t * ab)
    return float(np.dot(d, d)) <= r2


def _junction_anchors(roads):
    """ENU points at true junctions: ≥3 edge-ends, or a stub end onto a through-road."""
    if roads is None:
        return np.zeros((0, 2), np.float64)
    starts, ends, _ = roads
    pts = np.vstack([starts, ends])
    anchors = []
    used = np.zeros(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        if used[i]:
            continue
        end_hits = 0
        mid_hits = 0
        for j in range(len(starts)):
            a, b = starts[j], ends[j]
            near_a = float(np.dot(p - a, p - a)) <= 1.5 ** 2
            near_b = float(np.dot(p - b, p - b)) <= 1.5 ** 2
            if near_a or near_b:
                end_hits += 1
            elif _segment_touches(p, a, b, reach=1.5):
                mid_hits += 1
        if end_hits >= 3 or (end_hits >= 1 and mid_hits >= 1):
            anchors.append(np.asarray(p, np.float64)[:2])
            d2 = np.sum((pts - p) ** 2, axis=1)
            used |= d2 <= 1.5 ** 2
    return np.asarray(anchors, np.float64) if anchors else np.zeros((0, 2), np.float64)


def _dist_to_roads(xy, roads):
    """(min_dist_m, half_width) to nearest packed road centreline, or (None, None)."""
    hit = _nearest_road(xy, roads)
    if hit is None:
        return None, None
    return hit[0], hit[1]


def _nearest_road(xy, roads):
    """(dist, osm_half, foot_xy, outward_unit) to nearest road, or None.

    outward_unit points from the centreline foot toward xy (verge side of the point).
    """
    if roads is None:
        return None
    starts, ends, halfs = roads
    p = np.asarray(xy, np.float64)[:2]
    best = None
    best_d = 1e9
    for a, b, hw in zip(starts, ends, halfs):
        ab = b - a
        L2 = float(np.dot(ab, ab)) or 1.0
        t = float(np.clip(np.dot(p - a, ab) / L2, 0.0, 1.0))
        foot = a + t * ab
        delta = p - foot
        d = float(np.hypot(*delta))
        if d < best_d:
            best_d = d
            if d > 1e-6:
                outward = delta / d
            else:
                # Degenerate: use left normal of the edge.
                tangent = ab / math.sqrt(L2)
                outward = np.array([-tangent[1], tangent[0]], np.float64)
            best = (d, float(hw), foot, outward)
    return best


def _photo_asphalt_half(photo, foot, outward, osm_half):
    """Metres from centreline to the outer PNOA asphalt rim along outward.

    Walks out from the foot; returns max(osm_half, last continuous paved distance).
    Falls back to osm_half when photo/mask is missing or inconclusive.
    """
    if photo is None or not hasattr(photo, "mask"):
        return float(osm_half)
    outward = _unit(outward)
    foot = np.asarray(foot, np.float64)[:2]
    steps = np.arange(0.5, ROAD_PHOTO_EDGE_REACH_M + 1e-6, 0.25)
    try:
        pts = foot[None, :] + steps[:, None] * outward[None, :]
        paved = photo.sample(photo.mask, pts)
    except Exception:
        return float(osm_half)
    last_paved = 0.0
    seen = False
    clear_run = 0
    for s, is_paved in zip(steps, paved):
        if bool(is_paved):
            seen = True
            last_paved = float(s)
            clear_run = 0
        elif seen:
            clear_run += 1
            if clear_run >= 2:  # ~0.5 m clear → rim found
                break
    if not seen:
        return float(osm_half)
    return max(float(osm_half), last_paved)


def _effective_half(xy, roads, photo=None, outward=None):
    """(dist_from_centre, effective_half) using max(OSM, PNOA asphalt rim)."""
    hit = _nearest_road(xy, roads)
    if hit is None:
        return None, None
    d, osm_half, foot, out = hit
    if outward is not None:
        out = _unit(outward)
    ph = _photo_asphalt_half(photo, foot, out, osm_half)
    return d, max(osm_half, ph)


def _asphalt_toward_road(photo, centre, roads):
    """True if walking from centre toward the road hits PNOA asphalt within ROAD_CLEAR_M."""
    if photo is None or not hasattr(photo, "mask") or roads is None:
        return False
    hit = _nearest_road(centre, roads)
    if hit is None:
        return False
    d, osm_half, foot, _out = hit
    if d > osm_half + ROAD_PHOTO_REACH_M:
        return False
    centre = np.asarray(centre, np.float64)[:2]
    toward = foot - centre
    n = float(np.hypot(*toward))
    if n < 0.15:
        return bool(photo.sample(photo.mask, centre.reshape(1, 2))[0])
    toward = toward / n
    steps = np.arange(0.0, ROAD_CLEAR_M + 1e-6, 0.25)
    try:
        pts = centre[None, :] + steps[:, None] * toward[None, :]
        return bool(np.any(photo.sample(photo.mask, pts)))
    except Exception:
        return False


def _on_carriageway(centre, tangent=None, panel_m=None, roads=None, photo=None):
    """True if the point is on/too near a street (must not place a muro there).

    Effective edge = max(OSM half, PNOA asphalt rim). Require edge + ROAD_CLEAR_M.
    Also veto: probe on photo asphalt near a road, or asphalt between muro and road.
    """
    p = np.asarray(centre, np.float64)[:2]
    d, eff = _effective_half(p, roads, photo=photo)
    if d is not None and eff is not None and d < eff + ROAD_CLEAR_M:
        return True
    if photo is not None and hasattr(photo, "mask") and roads is not None:
        try:
            if bool(photo.sample(photo.mask, p.reshape(1, 2))[0]):
                if d is not None and eff is not None and d < eff + ROAD_PHOTO_REACH_M:
                    return True
            if _asphalt_toward_road(photo, p, roads):
                return True
        except Exception:
            pass
    return False


def _segment_on_carriageway(p0, p1, roads, photo=None):
    """True if any sample along A→B lands on/too near asphalt."""
    p0 = np.asarray(p0, np.float64)[:2]
    p1 = np.asarray(p1, np.float64)[:2]
    # Dense samples catch curve-chord tips that clip the white edge line.
    n = max(5, int(math.ceil(float(np.hypot(*(p1 - p0))) / 0.75)) + 1)
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.0
        p = p0 * (1.0 - t) + p1 * t
        if _on_carriageway(p, roads=roads, photo=photo):
            return True
    return False


def _trim_segment_off_road(p0, p1, roads, photo=None):
    """Shrink A→B to the clear sub-span off asphalt, or None if nothing remains."""
    p0 = np.asarray(p0, np.float64)[:2]
    p1 = np.asarray(p1, np.float64)[:2]
    if not _segment_on_carriageway(p0, p1, roads, photo=photo):
        return p0.copy(), p1.copy()
    ts = np.linspace(0.0, 1.0, 25)
    clear = []
    for t in ts:
        p = p0 * (1.0 - t) + p1 * t
        clear.append(not _on_carriageway(p, roads=roads, photo=photo))
    if not any(clear):
        return None
    i0 = next(i for i, ok in enumerate(clear) if ok)
    i1 = len(clear) - 1 - next(i for i, ok in enumerate(reversed(clear)) if ok)
    if i1 <= i0:
        return None
    q0 = p0 * (1.0 - ts[i0]) + p1 * ts[i0]
    q1 = p0 * (1.0 - ts[i1]) + p1 * ts[i1]
    if float(np.hypot(*(q1 - q0))) < 0.8:
        return None
    return q0, q1


def _near_junction(centre, roads, skip_a=None, skip_b=None, anchors=None):
    """True when centre is within JUNCTION_CLEAR_M of a true multi-way junction."""
    if anchors is None:
        anchors = _junction_anchors(roads)
    if anchors is None or len(anchors) == 0:
        return False
    p = np.asarray(centre, np.float64)[:2]
    return float(np.min(np.sum((anchors - p) ** 2, axis=1))) <= JUNCTION_CLEAR_M ** 2


def _light_wall_yes(photo, centre, outward):
    """Bright grey concrete band — kept for tests; never places without shadow."""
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
        if bool(photo.sample(photo.mask, samples[0:1])[0]):
            continue
        if float(L[1]) >= 95.0 and float(L[1]) > float(L[0]) + 8.0 and float(L[1]) > float(L[2]) + 6.0:
            ok += 1
    return ok >= 2


def _shadow_or_body(photo, centre, outward):
    """Cast shadow inland or thick charcoal wall body (helpers / tests)."""
    if photo is None:
        return False
    import streetfront
    try:
        if streetfront.looks_like_cast_shadow(photo, centre, outward, reach_m=8.0):
            return True
        if streetfront.looks_like_dark_wall_body(photo, centre, outward):
            return True
    except Exception:
        return False
    return False


def _is_paint_not_muro(photo, centre, outward):
    """Pharmacy white curb: bright paint / apron without dark wall body → never place."""
    import streetfront
    try:
        body = streetfront.looks_like_dark_wall_body(photo, centre, outward)
        if body:
            return False
        if streetfront.looks_like_road_paint(photo, centre, outward):
            return True
        if streetfront.looks_like_paved_apron(photo, centre, outward, depth=8.0):
            # Open plaza without cast → not a muro.
            if not streetfront.looks_like_cast_shadow(photo, centre, outward, reach_m=8.0):
                return True
    except Exception:
        return False
    return False


def _photo_detected(photo, centre, outward):
    """True / False / None — PNOA fence cue; paint/apron without body rejected."""
    if photo is None:
        return None
    import streetfront
    if _is_paint_not_muro(photo, centre, outward):
        return False
    hit = streetfront.has_street_fence(photo, centre, outward, depth=8.0)
    if hit is True:
        return True
    if hit is False:
        return False
    return None


def _verge_hit_centre(photo, centre_road, outward, half):
    """ENU centre of a PNOA-confirmed muro, or None."""
    centres = [centre_road + outward * (half + float(s)) for s in SETBACKS_M]
    scores = None
    if hasattr(photo, "fence_score"):
        import streetfront
        c = np.asarray(centres, np.float64)
        outs = np.repeat(np.asarray(outward, np.float64).reshape(1, 2), len(c), axis=0)
        try:
            scores = np.asarray(
                photo.fence_score(c - outs * 1.2, outs, reach_m=8.0), np.float64)
        except Exception:
            scores = None
        if scores is not None:
            finite = scores[np.isfinite(scores)]
            if finite.size == 0 or float(np.max(finite)) < streetfront.FENCE_SCORE_NO:
                return None
    import streetfront
    for i, centre in enumerate(centres):
        # Skip probes still inside the OSM clear margin (photo edge applied later).
        if float(SETBACKS_M[i]) + 1e-6 < float(ROAD_CLEAR_M):
            continue
        if _is_paint_not_muro(photo, centre, outward):
            continue
        sc = float(scores[i]) if scores is not None and np.isfinite(scores[i]) else None
        # Strong PNOA valley → place (paint/apron already filtered).
        if sc is not None and sc >= streetfront.FENCE_SCORE_YES:
            return np.asarray(centre, np.float64)
        if sc is not None and sc < streetfront.FENCE_SCORE_NO:
            continue
        if _photo_detected(photo, centre, outward) is True:
            return np.asarray(centre, np.float64)
    return None


def _verge_hit_setback(photo, centre_road, outward, half):
    """Setback metres of nearest PNOA hit, or None (tests / helpers)."""
    hit = _verge_hit_centre(photo, centre_road, outward, half)
    if hit is None:
        return None
    dist = float(np.hypot(*(hit - np.asarray(centre_road, np.float64)[:2])))
    best, best_d = float(SETBACKS_M[0]), 1e9
    for s in SETBACKS_M:
        d = abs(dist - (half + float(s)))
        if d < best_d:
            best, best_d = float(s), d
    return best


def _verge_is_veg(photo, centre_road, outward, half):
    """True when the expected verge setbacks are mostly green canopy/vegetation."""
    if photo is None or not hasattr(photo, "green"):
        return False
    outward = _unit(outward)
    tangent = np.array([outward[1], -outward[0]], np.float64)
    pts = []
    for s in SETBACKS_M:
        c = centre_road + outward * (half + float(s))
        pts.append(c)
        pts.append(c + tangent * 1.0)
        pts.append(c - tangent * 1.0)
    try:
        green = photo.sample(photo.green, np.asarray(pts, np.float64))
        return float(np.mean(green)) >= VEG_GREEN_SHARE
    except Exception:
        return False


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


def _bridge_vegetation(cands, kinds, step_m, roads=None, photo=None):
    """Fill gaps between HIT panels by interpolating centres.

    - Any gap ≤ GAP_FILL_MAX_M (5 m): fill if the chord stays off the carriageway
      (covers tree canopy that registered as MISS, not only VEG).
    - Longer gaps up to BRIDGE_MAX_M: only when mostly VEG (tree canopy).
    Mutates cands/kinds in place; returns bridged panel count.
    """
    n = len(cands)
    if n < 3:
        return 0
    bridged = 0
    i = 0
    while i < n:
        if kinds[i] != _HIT or cands[i] is None:
            i += 1
            continue
        j = i + 1
        while j < n and kinds[j] != _HIT:
            j += 1
        if j >= n:
            break
        gap = j - i - 1
        if gap <= 0:
            i = j
            continue
        gap_m = gap * float(step_m)
        c0 = np.asarray(cands[i], np.float64)[:2]
        c1 = np.asarray(cands[j], np.float64)[:2]
        veg_n = sum(1 for k in range(i + 1, j) if kinds[k] == _VEG)
        miss_n = gap - veg_n

        short_ok = gap_m <= GAP_FILL_MAX_M + 1e-6
        long_veg = (gap_m <= BRIDGE_MAX_M + 1e-6 and veg_n > 0 and
                    veg_n >= miss_n)
        single_miss = (veg_n == 0 and miss_n == 1 and gap_m <= step_m * 1.1)
        if not (short_ok or long_veg or single_miss):
            i = j
            continue
        # Never invent a muro across a street / lane.
        if _segment_on_carriageway(c0, c1, roads, photo=photo):
            i = j
            continue
        for t, k in enumerate(range(i + 1, j)):
            u = (t + 1) / (gap + 1)
            cands[k] = c0 * (1.0 - u) + c1 * u
            kinds[k] = _HIT
            bridged += 1
        i = j
    return bridged


def _setback_depth(centre, centre_road, outward, half):
    """Approximate setback metres of a hit from the asphalt edge."""
    along = np.asarray(centre, np.float64)[:2] - np.asarray(centre_road, np.float64)[:2]
    return float(np.dot(along, _unit(outward))) - float(half)


def _break_run(c0, c1, c2, road0, road1, road2, outward, half):
    """True when the polyline should split between c1 and c2 (angle or setback jump)."""
    if c0 is None or c1 is None or c2 is None:
        return False
    v1 = np.asarray(c1, np.float64)[:2] - np.asarray(c0, np.float64)[:2]
    v2 = np.asarray(c2, np.float64)[:2] - np.asarray(c1, np.float64)[:2]
    n1 = float(np.hypot(*v1))
    n2 = float(np.hypot(*v2))
    if n1 > 0.2 and n2 > 0.2:
        cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        if math.degrees(math.acos(cos)) > BREAK_ANGLE_DEG:
            return True
    d1 = _setback_depth(c1, road1, outward, half)
    d2 = _setback_depth(c2, road2, outward, half)
    if abs(d2 - d1) > BREAK_SETBACK_M:
        return True
    return False


def _run_line_endpoints(cands, road_centres, run, outward, half, tangent,
                        roads=None, photo=None):
    """A→B on one parallel offset past the effective asphalt edge.

    Offset = max(OSM half, PNOA asphalt rim) + max(dominant setback, ROAD_CLEAR_M).
    """
    outward = _unit(outward)
    depths = [_setback_depth(cands[k], road_centres[k], outward, half) for k in run]
    dom = max(float(np.median(depths)), float(ROAD_CLEAR_M))
    r0 = np.asarray(road_centres[run[0]], np.float64)[:2]
    r1 = np.asarray(road_centres[run[-1]], np.float64)[:2]
    mid = 0.5 * (r0 + r1)
    # Effective edge at mid-run (photo asphalt often wider than OSM half).
    edge = float(half)
    if photo is not None:
        edge = max(edge, _photo_asphalt_half(photo, mid, outward, half))
    elif roads is not None:
        _d, eff = _effective_half(mid, roads, photo=photo, outward=outward)
        if eff is not None:
            edge = max(edge, float(eff))
    p0 = r0 + outward * (edge + dom) - tangent * (STEP_M / 2.0)
    p1 = r1 + outward * (edge + dom) + tangent * (STEP_M / 2.0)
    return p0, p1


def _emit_run_segments(cands, road_centres, keep, outward, half, tangent, style,
                       z_at_fn, fencesmod, roads=None, photo=None):
    """Emit one straight A→B segment per contiguous hit run (not hit-to-hit teeth).

    Returns (rows, first_endpoint, last_endpoint) for corner closing.
    Drops any segment that invades the carriageway.
    """
    rows_out = []
    first_hit = last_hit = None
    n = len(cands)
    i = 0
    while i < n:
        if not keep[i] or cands[i] is None:
            i += 1
            continue
        run = [i]
        j = i + 1
        while j < n and keep[j] and cands[j] is not None:
            if len(run) >= 2:
                a, b = run[-2], run[-1]
                if _break_run(cands[a], cands[b], cands[j],
                              road_centres[a], road_centres[b], road_centres[j],
                              outward, half):
                    break
            run.append(j)
            j += 1
        p0, p1 = _run_line_endpoints(
            cands, road_centres, run, outward, half, tangent,
            roads=roads, photo=photo)
        trimmed = _trim_segment_off_road(p0, p1, roads, photo=photo)
        if trimmed is None:
            i = run[-1] + 1
            continue
        p0, p1 = trimmed
        if first_hit is None:
            first_hit = np.asarray(p0, np.float64)[:2].copy()
        last_hit = np.asarray(p1, np.float64)[:2].copy()
        if float(np.hypot(*(p1 - p0))) >= 0.4:
            z0 = z_at_fn(p0)
            z1 = z_at_fn(p1)
            if z0 is not None and z1 is not None:
                rows_out.append(fencesmod._french_segment_row(style, p0, z0, p1, z1))
                if style == "gl_chain":
                    for k in run:
                        centre = np.asarray(cands[k], np.float64)[:2]
                        hp = centre + outward * 0.70
                        hz = z_at_fn(hp)
                        if hz is None:
                            continue
                        hedge = fencesmod._french_panel_row(
                            "hedge", hp, tangent, fencesmod.HEDGE_STEP_M)
                        rows_out.extend(fencesmod._forest_rows([hedge], [hz]))
        i = run[-1] + 1
    return rows_out, first_hit, last_hit


def _edge_angle_deg(a0, b0, a1, b1):
    """Turning angle in degrees between two directed edges (0 = collinear same way)."""
    t0 = _unit(np.asarray(b0, np.float64)[:2] - np.asarray(a0, np.float64)[:2])
    t1 = _unit(np.asarray(b1, np.float64)[:2] - np.asarray(a1, np.float64)[:2])
    cos = float(np.clip(np.dot(t0, t1), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _hits_at_shared_vertex(cap_i, cap_j):
    """If two edge caps share a vertex, return (hit_near_vertex_i, hit_near_vertex_j) or None.

    For edge i ending at the shared vertex use last_hit; starting there use first_hit.
    """
    a_i = np.asarray(cap_i["a"], np.float64)[:2]
    b_i = np.asarray(cap_i["b"], np.float64)[:2]
    a_j = np.asarray(cap_j["a"], np.float64)[:2]
    b_j = np.asarray(cap_j["b"], np.float64)[:2]
    r2 = CORNER_VERTEX_M ** 2

    def near(p, q):
        return float(np.dot(p - q, p - q)) <= r2

    # Shared vertex candidates: each end of i against each end of j.
    for vi, hit_i, name_i in (
            (a_i, cap_i["first"], "a"),
            (b_i, cap_i["last"], "b")):
        if hit_i is None:
            continue
        for vj, hit_j, name_j in (
                (a_j, cap_j["first"], "a"),
                (b_j, cap_j["last"], "b")):
            if hit_j is None:
                continue
            if near(vi, vj):
                return (np.asarray(hit_i, np.float64)[:2],
                        np.asarray(hit_j, np.float64)[:2],
                        vi)
    return None


def _bearing_deg(a, b):
    """Direction degrees of vector a→b, or None if degenerate."""
    v = np.asarray(b, np.float64)[:2] - np.asarray(a, np.float64)[:2]
    n = float(np.hypot(*v))
    if n < 0.2:
        return None
    return math.degrees(math.atan2(float(v[1]), float(v[0]))) % 360.0


def _angle_diff_deg(a, b):
    """Smallest absolute difference between two bearings in degrees."""
    if a is None or b is None:
        return 180.0
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _gl_inland_parallel(p0, p1, rows, roads, reach_m=INLAND_DUP_M,
                        ang_tol=INLAND_DUP_ANG_DEG, sep_m=INLAND_SEP_M):
    """True if a gl_* wall near mid(p0,p1) is parallel and clearly farther inland.

    Only perimeter-style duplicates should suppress a verge B→D. Matching own
    roadside runs (same distance from the road) must not suppress the closer.
    """
    if not rows or roads is None:
        return False
    p0 = np.asarray(p0, np.float64)[:2]
    p1 = np.asarray(p1, np.float64)[:2]
    mid = 0.5 * (p0 + p1)
    b_conn = _bearing_deg(p0, p1)
    if b_conn is None:
        return False
    d_conn, _hw = _dist_to_roads(mid, roads)
    if d_conn is None:
        return False
    reach2 = float(reach_m) ** 2
    for r in rows:
        if not str(r[0]).startswith("fr_fence_gl_"):
            continue
        if len(r) < 11:
            continue
        a = np.array([float(r[1]), float(r[2])], np.float64)
        b = np.array([float(r[8]), float(r[9])], np.float64)
        if (float(np.hypot(*(a - p0))) < 0.35 and float(np.hypot(*(b - p1))) < 0.35) or (
                float(np.hypot(*(a - p1))) < 0.35 and float(np.hypot(*(b - p0))) < 0.35):
            continue
        b_seg = _bearing_deg(a, b)
        if b_seg is None:
            continue
        if min(_angle_diff_deg(b_conn, b_seg),
               _angle_diff_deg(b_conn, (b_seg + 180.0) % 360.0)) > ang_tol:
            continue
        ab = b - a
        L2 = float(np.dot(ab, ab)) or 1.0
        t = float(np.clip(np.dot(mid - a, ab) / L2, 0.0, 1.0))
        closest = a + t * ab
        if float(np.dot(mid - closest, mid - closest)) > reach2:
            continue
        wall_mid = 0.5 * (a + b)
        d_wall, _ = _dist_to_roads(wall_mid, roads)
        if d_wall is None:
            continue
        # Existing wall must sit clearly farther from the road than the connector.
        if d_wall >= d_conn + float(sep_m):
            return True
    return False


# Back-compat alias for tests.
def _gl_parallel_near(p0, p1, rows, reach_m=INLAND_DUP_M, ang_tol=INLAND_DUP_ANG_DEG,
                      roads=None):
    if roads is None:
        # Without roads we cannot tell inland vs verge — do not suppress.
        return False
    return _gl_inland_parallel(p0, p1, rows, roads, reach_m=reach_m, ang_tol=ang_tol)


def _close_corner_segments(caps, z_at_fn, fencesmod, roads=None, photo=None,
                           existing=None):
    """Emit B→D connectors where two same-side verge runs meet at a road elbow.

    Segment 1 = A→B on edge i, segment 2 = C→D on edge j; this adds B→D.
    Skipped only when a perimeter (or other) muro sits clearly inland of B→D.
    Never emits a connector that crosses the carriageway.
    """
    # Only foreign props (perimeter). Own verge runs in `out` must not suppress B→D.
    prior = [r for r in (existing or []) if str(r[0]).startswith("fr_fence_gl_")]
    out = []
    used = set()
    n = len(caps)
    for i in range(n):
        for j in range(i + 1, n):
            if caps[i]["side"] != caps[j]["side"]:
                continue
            key = (i, j, caps[i]["side"])
            if key in used:
                continue
            got = _hits_at_shared_vertex(caps[i], caps[j])
            if got is None:
                continue
            b_pt, d_pt, _vertex = got
            gap = float(np.hypot(*(d_pt - b_pt)))
            if gap < CORNER_GAP_MIN_M or gap > CORNER_GAP_MAX_M:
                continue
            ang = _edge_angle_deg(caps[i]["a"], caps[i]["b"], caps[j]["a"], caps[j]["b"])
            # Sharp elbow always; mild curve only if the open gap is noticeable.
            if ang < CORNER_ANGLE_DEG and gap < 2.5:
                continue
            if _segment_on_carriageway(b_pt, d_pt, roads, photo=photo):
                continue
            if _gl_inland_parallel(b_pt, d_pt, prior, roads):
                continue  # perimeter already closes this corner inland
            z0 = z_at_fn(b_pt)
            z1 = z_at_fn(d_pt)
            if z0 is None or z1 is None:
                continue
            style = caps[i]["style"]
            out.append(fencesmod._french_segment_row(style, b_pt, z0, d_pt, z1))
            used.add(key)
    return out


def _fill_short_segment_gaps(fence_rows, z_at_fn, fencesmod, roads=None, photo=None,
                             existing=None):
    """Connect gl_* segment ends that leave a gap < GAP_FILL_MAX_M if off-road.

    Only collinear continuations (veg holes). Corner wedges use _close_corner_segments.
    """
    fence = [r for r in fence_rows if str(r[0]).startswith("fr_fence_gl_")]
    if len(fence) < 2:
        return []
    prior = [r for r in (existing or []) if str(r[0]).startswith("fr_fence_gl_")]
    out = []
    used = set()
    for i, a in enumerate(fence):
        a_ends = [np.array([a[1], a[2]], np.float64), np.array([a[8], a[9]], np.float64)]
        ba = _bearing_deg(a_ends[0], a_ends[1])
        for j in range(i + 1, len(fence)):
            if a[0] != fence[j][0]:
                continue  # same style only
            b = fence[j]
            b_ends = [np.array([b[1], b[2]], np.float64), np.array([b[8], b[9]], np.float64)]
            bb = _bearing_deg(b_ends[0], b_ends[1])
            best = None
            best_d = 1e9
            for pa in a_ends:
                for pb in b_ends:
                    d = float(np.hypot(*(pb - pa)))
                    if CORNER_GAP_MIN_M <= d <= GAP_FILL_MAX_M and d < best_d:
                        best, best_d = (pa, pb), d
            if best is None:
                continue
            pa, pb = best
            b_conn = _bearing_deg(pa, pb)
            # Must continue one of the parent runs — not invent a corner wedge.
            align_a = min(_angle_diff_deg(b_conn, ba),
                          _angle_diff_deg(b_conn, (ba + 180.0) % 360.0 if ba is not None else None))
            align_b = min(_angle_diff_deg(b_conn, bb),
                          _angle_diff_deg(b_conn, (bb + 180.0) % 360.0 if bb is not None else None))
            if min(align_a, align_b) > GAP_FILL_ALIGN_DEG:
                continue
            key = (round(pa[0], 2), round(pa[1], 2), round(pb[0], 2), round(pb[1], 2))
            rkey = (key[2], key[3], key[0], key[1])
            if key in used or rkey in used:
                continue
            if _segment_on_carriageway(pa, pb, roads, photo=photo):
                continue
            if _gl_inland_parallel(pa, pb, prior, roads):
                continue
            # Already have this chord (e.g. corner B→D) — do not stack a duplicate.
            if any(
                (abs(float(r[1]) - pa[0]) < 0.4 and abs(float(r[2]) - pa[1]) < 0.4 and
                 abs(float(r[8]) - pb[0]) < 0.4 and abs(float(r[9]) - pb[1]) < 0.4) or
                (abs(float(r[1]) - pb[0]) < 0.4 and abs(float(r[2]) - pb[1]) < 0.4 and
                 abs(float(r[8]) - pa[0]) < 0.4 and abs(float(r[9]) - pa[1]) < 0.4)
                for r in fence + out
            ):
                continue
            z0 = z_at_fn(pa)
            z1 = z_at_fn(pb)
            if z0 is None or z1 is None:
                continue
            style = str(a[0]).replace("fr_fence_", "", 1)
            out.append(fencesmod._french_segment_row(style, pa, z0, pb, z1))
            used.add(key)
    return out


def rows(items, lines, x0, y0, photo, z_at, frame=None, existing=None):
    """Emit gl_* segments wherever PNOA confirms a muro on the verge.

    existing: prior props (e.g. galicia_perimeter) — used to skip duplicate corner
    connectors when an inland muro already closes the angle.
    """
    if not ON or not lines:
        return []
    import fences as fencesmod

    if frame is not None:
        try:
            if not fencesmod.in_galicia(float(frame.lat0), float(frame.lon0)):
                return []
        except Exception:
            pass

    if photo is None:
        log.info("galicia_roadside: no photo — zero segments")
        return []

    def _ground_z(xy):
        if callable(z_at):
            try:
                return float(np.asarray(z_at(xy[0], xy[1])).ravel()[0])
            except Exception:
                return None
        try:
            return float(z_at)
        except (TypeError, ValueError):
            return None

    roads = _roads_pack(lines)
    anchors = _junction_anchors(roads)
    prior = [r for r in (existing or []) if str(r[0]).startswith("fr_fence_gl_")]

    out = []
    caps = []
    n_hits = 0
    n_bridged = 0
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
            step_here = length / n_panels
            for side, sign in enumerate((-1.0, 1.0)):
                outward = normal * sign
                seed = round(0.17 + 0.11 * li + 0.03 * side, 4)
                style = fencesmod.galicia_cierre(seed, 3.0, local=True)
                cands = []
                kinds = []
                road_centres = []
                for k in range(n_panels):
                    s = (k + 0.5) * length / n_panels
                    centre_road = a + tangent * s
                    road_centres.append(centre_road)
                    if _near_junction(centre_road, roads, a, b, anchors=anchors):
                        cands.append(None)
                        kinds.append(_MISS)
                        continue
                    hit = _verge_hit_centre(photo, centre_road, outward, half)
                    if hit is not None and _on_carriageway(hit, roads=roads, photo=photo):
                        hit = None  # never place a muro on asphalt
                    if hit is not None:
                        n_hits += 1
                        cands.append(hit)
                        kinds.append(_HIT)
                    elif _verge_is_veg(photo, centre_road, outward, half):
                        cands.append(None)
                        kinds.append(_VEG)
                    else:
                        cands.append(None)
                        kinds.append(_MISS)
                n_bridged += _bridge_vegetation(
                    cands, kinds, step_here, roads=roads, photo=photo)
                # Drop bridged/interpolated centres that landed on asphalt.
                for ci, c in enumerate(cands):
                    if c is not None and _on_carriageway(c, roads=roads, photo=photo):
                        cands[ci] = None
                        kinds[ci] = _MISS
                flags = [kinds[i] == _HIT and cands[i] is not None for i in range(len(cands))]
                keep = _runs_of_true(flags, MIN_RUN)
                segs, first_hit, last_hit = _emit_run_segments(
                    cands, road_centres, keep, outward, half, tangent,
                    style, _ground_z, fencesmod, roads=roads, photo=photo)
                out.extend(segs)
                if first_hit is not None and last_hit is not None:
                    caps.append({
                        "a": np.asarray(a, np.float64)[:2].copy(),
                        "b": np.asarray(b, np.float64)[:2].copy(),
                        "side": side,
                        "first": first_hit,
                        "last": last_hit,
                        "style": style,
                    })

    corners = _close_corner_segments(
        caps, _ground_z, fencesmod, roads=roads, photo=photo, existing=prior)
    out.extend(corners)
    fills = _fill_short_segment_gaps(
        out, _ground_z, fencesmod, roads=roads, photo=photo, existing=prior)
    out.extend(fills)

    n_seg = sum(1 for r in out if str(r[0]).startswith("fr_fence_gl_"))
    log.info("galicia_roadside: pnoa_hits=%d bridged=%d corners=%d fills=%d segments=%d rows=%d",
             n_hits, n_bridged, len(corners), len(fills), n_seg, len(out))
    return out
