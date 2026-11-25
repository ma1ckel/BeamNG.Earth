"""Historic city walls and castle walls (Overture infrastructure / building tags).

OpenStreetMap's barrier=city_wall, historic=citywalls and wall=castle_wall: tall stone solids along the mapped
line (or a building footprint treated as a fortification), cut only where a ground road *crosses* the curtain
(the portas) — not where a street runs alongside. A complete ring (Lugo's Muralla: continuous walkable adarve,
ten portas only) stays closed except at those crossings. Field stone walls stay in fences.stone_walls. A 3dmr /
local model whose suppression circle covers a wall's segment drops that segment so the authentic mesh stands
alone. BNE_CITY_WALLS=off: none.
"""
import json
import logging
import os

import numpy as np

import dnp
import mapcells
import mapgeom
from fences import BBOX_PAD_M, STONE_FOOT_M, STONE_STEP_M, _deck_level_hint, _resample

log = logging.getLogger("earthd.citywalls")

ON = os.environ.get("BNE_CITY_WALLS", "on") != "off"
# barrier / historic / wall values that mean a fortification, not a field wall or fence
BARRIERS = {"city_wall", "citywalls"}
HISTORIC = {"citywalls", "city_wall", "walls", "fortification", "castle_walls"}
WALL_TYPES = {"castle_wall", "city_wall"}
H_DEFAULT = 10.0            # m typical walkable curtain (Lugo averages ~10 m of an 8–12 m range)
H_RANGE = (3.0, 25.0)
# OSM often tags the top of that range (Lugo height=12); snap the high end down to the typical average so
# porta proportions match (wide ~12 m gates stay "wide" vs a 10 m curtain, user 2026-11-19)
H_TYPICAL_TAG = (10.0, 14.0)
THICK_DEFAULT = 4.0         # m (Lugo wall:thickness=4.2; many curtains 3-5 m)
THICK_RANGE = (1.5, 12.0)
ROAD_GAP_M = 1.0            # m past a carriageway's edge (wider than field walls: a porta needs clearance)
# a road through the curtain this wide (edge to edge) is a porta: open the arch between the cut ends (Lugo's
# Porta do Bispo Odoario ~11 m; Porta Falsa ~3 m pedestrian; not a road that merely runs alongside)
PORTA_GAP_M = (2.5, 22.0)
# only cut where a road crosses the curtain: wall/road angle at least this (deg from parallel). Parallel ring
# roads around a complete city wall (Lugo: continuous adarve, 10 portas only) must not open the curtain.
PORTA_CROSS_DEG = 50.0
# classes whose carriageways cut a city wall for a porta even when they are not in build_tile's drive list
# (Odoario: the street through the gate is Overture class=pedestrian, d≈0 from the gate pin)
PORTA_CUT_CLASSES = frozenset({
    "pedestrian", "living_street", "residential", "unclassified", "tertiary", "secondary",
    "primary", "trunk", "motorway", "service",
})
PORTA_CLEAR_H = 4.5         # m floor under the arch (above the 3.7 m height sign at Odoario)
# two porta proportions when no surveyed size is known (user 2026-11-19):
# gap < ½ wall → opening ≈ ½ wall; else ≈ ⅚ wall (~⅙ above the keystone)
PORTA_NARROW_OF_WALL = 0.5
PORTA_WIDE_OF_WALL = 5.0 / 6.0
PORTA_WIDE_ABOVE = 1.0 / 6.0
# shallow quoins along the span (roadmesh.GATE_PILLAR_M): clear opening ≈ abutment gap
PORTA_PILLAR_M = 0.45
PORTA_PILLAR_FRAC = 0.06
# split a curtain run where its centreline turns sharper than this (deg): a thick offset at a Porta Nova cheek
# otherwise folds the grassy top over the next face (user 2026-11-19)
CORNER_SPLIT_DEG = 35.0
# surveyed city-wall portas (lat, lon, clear width m, height to keystone m). Road width alone under-cuts
# openings (Aguirre: real 10×8.15, road cut ~6 m — user 2026-11-19). Snap cuts/arches within PORTA_KNOWN_SNAP_M.
PORTA_KNOWN_SNAP_M = 28.0
# Turismo de Galicia / muralla guides (width × height to clave). Pins must sit in the wall notch
# between the flanking towers (San Pedro was at 43.0125 and opened a tower face — slit only).
PORTAS_KNOWN = (
    (43.008828, -7.559219, 4.50, 5.50),   # Porta de Santiago
    (43.01009, -7.56055, 3.65, 5.50),    # Porta Miñá / do Carme
    (43.014313, -7.557424, 3.45, 5.65),  # Porta Falsa
    (43.01025, -7.553306, 3.70, 4.85),   # Porta de San Pedro (43°00′36.9″N 7°33′11.9″W)
    (43.013917, -7.560573, 4.60, 8.00),  # Porta Nova
    (43.01448, -7.55840, 12.50, 7.50),   # Porta de San Fernando
    (43.01280, -7.55477, 10.00, 8.00),   # Porta da Estación
    (43.009042, -7.555034, 4.32, 7.15),  # Porta do Bispo Izquierdo / Campo Castelo
    (43.00855, -7.55676, 10.00, 8.15),   # Porta do Bispo Aguirre
    (43.01175, -7.56262, 12.00, 9.10),   # Porta do Bispo Odoario
)


def porta_opening_w(gap_m):
    """Clear width between pier cheeks for a porta spanning gap_m (same pier cap as roadmesh._city_gates)."""
    gap = float(gap_m)
    pier = min(PORTA_PILLAR_M, max(0.0, 0.5 * (gap - 1.6)))
    return max(gap - 2.0 * pier, 1.0)


def porta_clear_h(gap_m, wall_h):
    """Opening height under the arch from the road gap and curtain height.

    Gap narrower than half the curtain: opening ≈ ½ wall. Wider gaps: ≈ ⅚ wall. Never below PORTA_CLEAR_H.
    Prefer PORTAS_KNOWN clear heights when the porta was snapped to a surveyed gate.
    """
    h = max(float(wall_h), 3.0)
    gap = float(gap_m)
    clear_narrow = PORTA_NARROW_OF_WALL * h
    clear_wide = PORTA_WIDE_OF_WALL * h
    clear = clear_narrow if gap < clear_narrow else clear_wide
    clear = min(clear, h * (1.0 - PORTA_WIDE_ABOVE) + 1e-6)
    return max(clear, PORTA_CLEAR_H)


def _known_porta_at(frame, xy, max_m=PORTA_KNOWN_SNAP_M):
    """(width_m, clear_h_m) of the nearest PORTAS_KNOWN gate to xy, or None if farther than max_m."""
    if frame is None:
        return None
    x, y = float(xy[0]), float(xy[1])
    best, bd = None, float(max_m)
    for lat, lon, width, clear_h in PORTAS_KNOWN:
        try:
            gx, gy, _ = frame.geodetic_to_enu(float(lat), float(lon), 0.0)
        except Exception:
            continue
        d = float(dnp.hypot(gx - x, gy - y))
        if d <= bd:
            bd, best = d, (float(width), float(clear_h))
    return best


def _mark_along_wall(xy, centre_i, half_m):
    """(n,) bool: vertices within half_m arc-length of centre_i along the polyline."""
    n = len(xy)
    out = np.zeros(n, bool)
    if n == 0 or centre_i < 0 or centre_i >= n:
        return out
    out[centre_i] = True
    acc = 0.0
    for i in range(centre_i - 1, -1, -1):
        acc += float(dnp.hypot(*(xy[i + 1] - xy[i])))
        if acc > half_m:
            break
        out[i] = True
    acc = 0.0
    for i in range(centre_i + 1, n):
        acc += float(dnp.hypot(*(xy[i] - xy[i - 1])))
        if acc > half_m:
            break
        out[i] = True
    return out


def _vertex_turns(xy):
    """(n,) turn angle (rad) at each vertex; ends are 0."""
    xy = np.asarray(xy, np.float64)
    turn = np.zeros(len(xy))
    if len(xy) < 3:
        return turn
    ang = np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0]))
    turn[1:-1] = np.abs(np.diff(np.unwrap(ang)))
    return turn


def _crossing_wall_index(xy, roads, near_i, gap_m=ROAD_GAP_M, search_m=30.0):
    """Wall vertex index of a road crossing near near_i, or None."""
    xy = np.asarray(xy, np.float64)
    if not roads or len(xy) < 2:
        return None
    tang = np.gradient(xy, axis=0)
    tang /= np.maximum(dnp.hypot(*tang.T), 1e-9)[:, None]
    sin_min = float(np.sin(np.radians(PORTA_CROSS_DEG)))
    origin = xy[int(np.clip(near_i, 0, len(xy) - 1))]
    best_i, best_d = None, float(search_m)
    for _fid, spec, pts, *_r in roads:
        line = np.asarray(pts, np.float64)[:, :2]
        if len(line) < 2:
            continue
        reach = float(getattr(spec, "width", 0.0) or 0.0) / 2 + gap_m
        a, d = line[:-1], np.diff(line, axis=0)
        dd = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((xy[:, None, :] - a[None]) * d[None]).sum(2) / dd[None], 0.0, 1.0)
        foot = a[None] + t[..., None] * d[None]
        dist2 = dnp.sq(foot[..., 0] - xy[:, None, 0]) + dnp.sq(foot[..., 1] - xy[:, None, 1])
        j = dist2.argmin(1)
        dist = np.sqrt(dist2[np.arange(len(xy)), j])
        rd = d[j]
        rd = rd / np.maximum(dnp.hypot(*rd.T), 1e-9)[:, None]
        cross = np.abs(tang[:, 0] * rd[:, 1] - tang[:, 1] * rd[:, 0])
        hit = (dist < reach) & (cross >= sin_min)
        if not hit.any():
            continue
        for i in np.flatnonzero(hit):
            d0 = float(dnp.hypot(*(xy[i] - origin)))
            if d0 < best_d:
                best_d, best_i = d0, int(i)
    return best_i


def _arc_length(xy, lo, hi):
    """Polyline length along xy[lo:hi] (inclusive span hi-lo)."""
    if hi <= lo:
        return 0.0
    return float(np.sum(dnp.hypot(*np.diff(xy[lo:hi + 1], axis=0).T)))


def _arc_mid_index(xy, lo, hi):
    """Vertex nearest the mid-arc between lo and hi."""
    if hi <= lo:
        return lo
    seg = xy[lo:hi + 1]
    slen = np.concatenate([[0.0], np.cumsum(dnp.hypot(*np.diff(seg, axis=0).T))])
    return lo + int(np.argmin(np.abs(slen - 0.5 * slen[-1])))


def _cubo_noses(xy, tip_i, search_m=45.0):
    """Outward bastion tips (local maxima of distance from the ring centroid) near tip_i.

    Resampled curtain arcs around a cubo are often smooth (turn << 40°); radius maxima catch the nose where
    sharp-corner search does not (San Pedro's flanking towers).
    """
    xy = np.asarray(xy, np.float64)
    n = len(xy)
    tip_i = int(np.clip(tip_i, 0, n - 1))
    if n < 5:
        return []
    rad = dnp.hypot(*(xy - xy.mean(0)).T)
    origin = xy[tip_i]
    noses = []
    for i in range(2, n - 2):
        if rad[i] < rad[i - 1] or rad[i] < rad[i + 1]:
            continue
        if rad[i] < rad[i - 2] or rad[i] < rad[i + 2]:
            continue
        if float(dnp.hypot(*(xy[i] - origin))) > search_m:
            continue
        noses.append(i)
    return noses


def _bastion_bay_centre(xy, tip_i, roads=None, turn_deg=40.0, max_bay_m=28.0, min_bay_m=4.0):
    """Index at the centre of the recessed curtain between two flanking cubos.

    Survey pins often land on a tower flank (San Pedro: gate was cut through the left cubo). The real porta sits in
    the bay between that cubo and the next — prefer the inter-nose span that holds the street crossing.
    """
    xy = np.asarray(xy, np.float64)
    n = len(xy)
    tip_i = int(np.clip(tip_i, 0, n - 1))
    if n < 3:
        return tip_i
    cross_i = _crossing_wall_index(xy, roads, tip_i)
    noses = _cubo_noses(xy, tip_i)
    bays = []
    for a, b in zip(noses, noses[1:]):
        span = _arc_length(xy, a, b)
        if min_bay_m <= span <= max_bay_m:
            bays.append((a, b, _arc_mid_index(xy, a, b)))
    if bays:
        if cross_i is not None:
            inside = [bay for bay in bays if bay[0] <= cross_i <= bay[1]]
            if inside:
                return min(inside, key=lambda bay: abs(bay[2] - cross_i))[2]
            return min(bays, key=lambda bay: abs(bay[2] - cross_i))[2]
        # pin on / beside a cubo: take the neighbouring bay (not a mid that still sits on that cubo)
        near_nose = min(noses, key=lambda i: abs(i - tip_i))
        beside = [bay for bay in bays if bay[0] == near_nose or bay[1] == near_nose]
        if beside:
            return min(beside, key=lambda bay: abs(bay[2] - tip_i))[2]
        return min(bays, key=lambda bay: abs(bay[2] - tip_i))[2]
    # fall back: mid tip→crossing, else mid between neighbouring sharp corners
    if cross_i is not None and abs(cross_i - tip_i) >= 2:
        lo, hi = (tip_i, cross_i) if tip_i < cross_i else (cross_i, tip_i)
        if _arc_length(xy, lo, hi) >= min_bay_m:
            return _arc_mid_index(xy, lo, hi)
    turn = _vertex_turns(xy)
    lim = np.radians(turn_deg)

    def _next_sharp(start, step):
        i, acc = start, 0.0
        while 0 <= i + step < n and acc < max_bay_m:
            acc += float(dnp.hypot(*(xy[i + step] - xy[i])))
            i += step
            if turn[i] > lim and acc >= min_bay_m:
                return i
        return None

    left_i, right_i = _next_sharp(tip_i, -1), _next_sharp(tip_i, 1)
    candidates = []
    if turn[tip_i] > lim:
        if left_i is not None:
            candidates.append(_arc_mid_index(xy, left_i, tip_i))
        if right_i is not None:
            candidates.append(_arc_mid_index(xy, tip_i, right_i))
    elif left_i is not None and right_i is not None:
        candidates.append(_arc_mid_index(xy, left_i, right_i))
    if not candidates:
        return tip_i
    if cross_i is not None:
        return min(candidates, key=lambda c: abs(c - cross_i))
    return max(candidates, key=lambda c: abs(c - tip_i))


def _tags(feats, i):
    """source_tags of feature i as a lower-case dict, or {}."""
    tags = feats.attrs.get("tags")
    if tags is None:
        return {}
    try:
        values = json.loads(str(tags[i]))
    except (TypeError, ValueError):
        return {}
    if not isinstance(values, dict):
        return {}
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in values.items()}


def tags_dict(raw):
    """Parse a buildings/infra tags cell (JSON string or dict) to a lower-case dict, or {}."""
    if raw is None or (isinstance(raw, float) and not raw == raw):
        return {}
    if isinstance(raw, dict):
        return {str(k).strip().lower(): str(v).strip().lower() for k, v in raw.items()}
    try:
        values = json.loads(str(raw))
    except (TypeError, ValueError):
        return {}
    if not isinstance(values, dict):
        return {}
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in values.items()}


def is_city_wall(tags, cls=""):
    """True when tags / class name a historic city or castle wall."""
    tags = tags or {}
    cls = str(cls or "").strip().lower()
    barrier = tags.get("barrier", "")
    historic = tags.get("historic", "")
    wall = tags.get("wall", "")
    if barrier in BARRIERS or cls in BARRIERS:
        return True
    if historic in HISTORIC:
        return True
    if wall in WALL_TYPES:
        return True
    return False


def _parse_m(value):
    """A metres tag (\"12\", \"4.2 m\") as float, or NaN."""
    if value is None:
        return float("nan")
    try:
        return float(str(value).lower().replace("m", "").strip())
    except (TypeError, ValueError):
        return float("nan")


def dims(tags, height_attr=None):
    """(height m, thickness m) for a city wall from tags and an optional Overture height, or None if not one."""
    if not is_city_wall(tags):
        return None
    try:
        h = float(height_attr)
    except (TypeError, ValueError):
        h = float("nan")
    if not h == h:
        h = _parse_m(tags.get("height"))
    if not h == h or not (H_RANGE[0] <= h <= H_RANGE[1]):
        h = H_DEFAULT
    elif H_TYPICAL_TAG[0] <= h <= H_TYPICAL_TAG[1]:
        h = H_DEFAULT
    thick = _parse_m(tags.get("wall:thickness") or tags.get("width") or tags.get("thickness"))
    if not thick == thick or not (THICK_RANGE[0] <= thick <= THICK_RANGE[1]):
        thick = THICK_DEFAULT
    return float(h), float(thick)


def building_city_wall(tags, cls="", height_attr=None):
    """dims(...) when a building footprint is a city wall, else None."""
    return dims(tags, height_attr) if is_city_wall(tags, cls) else None


def _near_road_gap(xy, roads, gap_m):
    """Like fences._near_road but with a caller-chosen gap past the carriageway edge (proximity only)."""
    hit = np.zeros(len(xy), bool)
    lo, hi = xy.min(0), xy.max(0)
    for _fid, spec, pts, *_r in roads:
        line = np.asarray(pts, np.float64)[:, :2]
        if len(line) < 2:
            continue
        reach = float(getattr(spec, "width", 0.0) or 0.0) / 2 + gap_m
        if (line.min(0) > hi + reach).any() or (line.max(0) < lo - reach).any():
            continue
        a, d = line[:-1], np.diff(line, axis=0)
        dd = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((xy[:, None, :] - a[None]) * d[None]).sum(2) / dd[None], 0.0, 1.0)
        foot = a[None] + t[..., None] * d[None]
        dist = dnp.hypot(foot[..., 0] - xy[:, None, 0], foot[..., 1] - xy[:, None, 1]).min(1)
        hit |= dist < reach
    return hit


def _porta_road_cuts(xy, roads, gap_m=ROAD_GAP_M, frame=None):
    """(n,) bool: wall vertices to open for a porta — near a road that *crosses* the curtain.

    A complete city wall (Lugo's Muralla: walkable ring, only the mapped portas break it) is ringed by roads that
    run alongside; proximity alone would chew holes in the curtain. Keep a hit only when the road's bearing at
    the nearest foot is at least PORTA_CROSS_DEG from the wall tangent, and only when the contiguous opening
    length falls in PORTA_GAP_M (seal glancing / overlong bites). Surveyed PORTAS_KNOWN bays are force-opened to
    their real clear width (Aguirre 10 m, not the 6 m carriageway tag).
    """
    xy = np.asarray(xy, np.float64)
    hit = np.zeros(len(xy), bool)
    if len(xy) < 2:
        return hit
    tang = np.gradient(xy, axis=0)
    tang /= np.maximum(dnp.hypot(*tang.T), 1e-9)[:, None]
    lo, hi = xy.min(0), xy.max(0)
    sin_min = float(np.sin(np.radians(PORTA_CROSS_DEG)))
    for _fid, spec, pts, *_r in (roads or ()):
        line = np.asarray(pts, np.float64)[:, :2]
        if len(line) < 2:
            continue
        reach = float(getattr(spec, "width", 0.0) or 0.0) / 2 + gap_m
        if (line.min(0) > hi + reach).any() or (line.max(0) < lo - reach).any():
            continue
        a, d = line[:-1], np.diff(line, axis=0)
        dd = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((xy[:, None, :] - a[None]) * d[None]).sum(2) / dd[None], 0.0, 1.0)
        foot = a[None] + t[..., None] * d[None]
        dist2 = dnp.sq(foot[..., 0] - xy[:, None, 0]) + dnp.sq(foot[..., 1] - xy[:, None, 1])
        j = dist2.argmin(1)
        dist = np.sqrt(dist2[np.arange(len(xy)), j])
        near = dist < reach
        if not near.any():
            continue
        rd = d[j]
        rd = rd / np.maximum(dnp.hypot(*rd.T), 1e-9)[:, None]
        # |sin| of angle between wall tangent and road: 0 parallel, 1 perpendicular
        cross = np.abs(tang[:, 0] * rd[:, 1] - tang[:, 1] * rd[:, 0])
        hit |= near & (cross >= sin_min)
    # surveyed portas: seat the clear width in the flat bay between flanking towers (not on a cubo nose)
    known_mark = np.zeros(len(xy), bool)
    known_pins = []
    if frame is not None:
        for lat, lon, width, _clear in PORTAS_KNOWN:
            try:
                gx, gy, _ = frame.geodetic_to_enu(float(lat), float(lon), 0.0)
            except Exception:
                continue
            d = dnp.hypot(xy[:, 0] - gx, xy[:, 1] - gy)
            if float(d.min()) > PORTA_KNOWN_SNAP_M:
                continue
            tip = int(d.argmin())
            mid = _bastion_bay_centre(xy, tip, roads=roads)
            bay = _mark_along_wall(xy, mid, 0.5 * float(width) + PORTA_PILLAR_M)
            known_mark |= bay
            known_pins.append((float(gx), float(gy), bay))
    hit |= known_mark
    # seal runs that are not a porta-sized opening (complete curtains stay closed except real gates).
    # Surveyed bays keep their exact clear width: a crossing road must not widen them into the flanking cubos
    # (San Pedro: road hit merged to ~8 m and ate the right cubo's shoulder → hueco beside the arch).
    out = np.zeros(len(xy), bool)
    i = 0
    while i < len(hit):
        if not hit[i]:
            i += 1
            continue
        k = i
        while k < len(hit) and hit[k]:
            k += 1
        run = np.zeros(len(xy), bool)
        run[i:k] = True
        if known_mark.any() and (run & known_mark).any():
            out |= run & known_mark
            i = k
            continue
        span = float(np.sum(dnp.hypot(*np.diff(xy[i:min(k + 1, len(xy))], axis=0).T))) if k > i else 0.0
        if not (PORTA_GAP_M[0] <= span <= PORTA_GAP_M[1]):
            i = k
            continue
        mid = xy[(i + k - 1) // 2]
        near_known = False
        for gx, gy, _bay in known_pins:
            if float(dnp.hypot(mid[0] - gx, mid[1] - gy)) <= PORTA_KNOWN_SNAP_M:
                near_known = True
                break
        if near_known:
            i = k
            continue  # seal the extra slit; keep the wall saliente continuous
        out[i:k] = True
        i = k
    return out


def _under_models(xy, suppress):
    """(n,) bool: points whose (x, y) fall inside a 3dmr / local-model suppression circle.

    suppress: iterable of (id, cx, cy, radius) in the same frame as xy, or empty.
    """
    hit = np.zeros(len(xy), bool)
    if not suppress:
        return hit
    for _cid, cx, cy, r in suppress:
        hit |= dnp.sq(xy[:, 0] - float(cx)) + dnp.sq(xy[:, 1] - float(cy)) <= float(r) * float(r)
    return hit


def porta_cut_roads(frame, cell_fn, box, pad_m=40.0):
    """Extra ground roads for city-wall porta cuts: pedestrian / residential / … lines in and around box that
    build_tile's drive list may omit (Lugo Porta do Bispo Odoario sits on class=pedestrian). cell_fn(key) -> cell
    with a roads layer, or None."""
    import mapgeom
    from collections import namedtuple
    Spec = namedtuple("Spec", "width")
    x0, y0, x1, y1 = map(float, box)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0 - pad_m, x0 - pad_m, x1 + pad_m, x1 + pad_m]),
                                      np.array([y0 - pad_m, y1 + pad_m, y0 - pad_m, y1 + pad_m]), np.zeros(4))
    try:
        keys = mapcells.cells_for_points(la, lo, pad_lat=0.00005, pad_lon=0.00005, max_cells=64)
    except (ValueError, OverflowError):
        return []
    out, seen = [], set()
    for key in keys:
        try:
            cell = cell_fn(key)
        except Exception:
            continue
        feats = None if cell is None else (cell.layers.get("roads") if hasattr(cell, "layers") else cell)
        if feats is None or not len(feats):
            continue
        classes = feats.attrs.get("class")
        for i in range(len(feats)):
            if int(feats.kind[i]) != mapgeom.LINE:
                continue
            cls = str(classes[i]).strip().lower() if classes is not None else ""
            if cls not in PORTA_CUT_CLASSES:
                continue
            fid = str(feats.ids[i])
            if fid in seen:
                continue
            seen.add(fid)
            try:
                w = float(np.asarray(feats.attrs.get("width"))[i])
            except (TypeError, ValueError, IndexError):
                w = float("nan")
            if not w == w or w < 2.0:
                w = {"pedestrian": 6.0, "living_street": 7.0, "service": 5.0}.get(cls, 8.0)
            for part in feats.parts(i):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))
                xy = np.column_stack((e, n))
                if (xy[:, 0].max() < x0 - pad_m or xy[:, 0].min() > x1 + pad_m
                        or xy[:, 1].max() < y0 - pad_m or xy[:, 1].min() > y1 + pad_m):
                    continue
                out.append((fid, Spec(w), np.column_stack((xy, np.zeros(len(xy)))), None))
    return out


def _porta_record(a, b, toward_a, toward_b, thick, top, foot, frame=None):
    """One arched porta between wall centreline ends a and b (same frame as the walls). toward_a / toward_b are the
    curtain's outward normals at each abutment (kept separate so the arch meets each cheek flush — Porta Nova,
    user 2026-11-19)."""
    a, b = np.asarray(a, np.float64)[:2], np.asarray(b, np.float64)[:2]
    gap = float(dnp.hypot(*(b - a)))
    if not (PORTA_GAP_M[0] <= gap <= PORTA_GAP_M[1]):
        return None
    along = b - a
    along = along / max(float(dnp.hypot(*along)), 1e-9)
    fallback = np.array([-along[1], along[0]])

    def _unit(tw):
        tw = np.asarray(tw, np.float64)[:2]
        n = float(dnp.hypot(*tw))
        return tw / n if n > 1e-9 else fallback.copy()

    ta, tb = _unit(toward_a), _unit(toward_b)
    if float(dnp.dot(ta, tb)) < 0:
        tb = -tb
    if float(dnp.dot(ta, fallback)) < 0:
        ta, tb = -ta, -tb
    wall_h = max(float(top) - float(foot), 3.0)
    mid = 0.5 * (a + b)
    known = _known_porta_at(frame, mid)
    if known is not None:
        width, clear_ag = known
        # abutments outside the surveyed clear span by a shallow quoin (opening == width)
        half = 0.5 * float(width) + PORTA_PILLAR_M
        a = mid - along * half
        b = mid + along * half
        # surveyed height is above ground; mesh clear is above the buried foot
        clear_h = min(float(clear_ag) + STONE_FOOT_M, wall_h - 0.4)
    else:
        clear_h = porta_clear_h(gap, wall_h)
    return {"a": a, "b": b, "toward": 0.5 * (ta + tb), "toward_a": ta, "toward_b": tb,
            "thick": float(thick), "top": float(top), "foot": float(foot),
            "clear_h": max(clear_h, PORTA_CLEAR_H)}


def _split_sharp_corners(xy, min_piece_m=4.0):
    """Sub-polylines of xy broken where the turn at a vertex exceeds CORNER_SPLIT_DEG (thick curtains overlap at
    sharp cheeks otherwise).

    Pieces shorter than min_piece_m are merged back into the previous part so a cubo cheek is not left as a thin
    orphan slab beside a porta (San Pedro: sharp notch between left cubo and bay).
    """
    xy = np.asarray(xy, np.float64)
    if len(xy) < 3:
        return [xy]
    d = np.diff(xy, axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs(np.diff(np.unwrap(ang)))
    lim = np.radians(CORNER_SPLIT_DEG)
    parts, start = [], 0
    for i, t in enumerate(turn):
        if t > lim:
            # vertex i+1 is the sharp corner: end this part there, start the next on the same vertex
            parts.append(xy[start:i + 2])
            start = i + 1
    parts.append(xy[start:])
    parts = [p for p in parts if len(p) >= 2]
    if len(parts) < 2 or min_piece_m <= 0:
        return parts
    merged = [parts[0]]
    for p in parts[1:]:
        span = float(np.sum(dnp.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0
        if span < min_piece_m:
            merged[-1] = np.vstack((merged[-1], p[1:]))
        else:
            merged.append(p)
    if len(merged) >= 2:
        span0 = float(np.sum(dnp.hypot(*np.diff(merged[0], axis=0).T))) if len(merged[0]) > 1 else 0.0
        if span0 < min_piece_m:
            merged[1] = np.vstack((merged[0][:-1], merged[1]))
            merged = merged[1:]
    return merged


def _square_abutment(w, end, toward_gap, along_gap):
    """Point wall w's end (0 or -1) into the porta: last segment along along_gap, toward = toward_gap, so the end
    face meets the arch without a wedge (Porta Nova cheek, user 2026-11-19)."""
    c = w["base"] - w["toward"] * (w["thick"][:, None] / 2)
    i = 0 if end == 0 else len(c) - 1
    j = 1 if end == 0 else len(c) - 2
    if j < 0 or j >= len(c):
        return
    thick = float(w["thick"][i])
    # keep abutment position; rewrite neighbor so the end edge follows along_gap
    step = float(dnp.hypot(*(c[i] - c[j])))
    step = max(step, 0.5)
    c = c.copy()
    c[j] = c[i] - along_gap * step
    tw = np.asarray(toward_gap, np.float64)[:2]
    w["toward"] = w["toward"].copy()
    w["base"] = w["base"].copy()
    w["toward"][i] = tw
    w["toward"][j] = tw
    w["base"][i] = c[i] + tw * (thick / 2)
    w["base"][j] = c[j] + tw * (thick / 2)


def walls(frame, infra_fn, box, elev, roads=(), suppress=(), portas_out=None):
    """City / castle walls in box as retaining-wall stone dicts (same shape as fences.stone_walls).

    elev(lat, lon) -> ground height. roads: build_tile's roads_out for porta cuts (plus porta_cut_roads for
    pedestrian streets through the curtain). suppress: 3dmr/local model circles that remove procedural wall under
    an authentic mesh. portas_out: when a list, each road gap of PORTA_GAP_M in a cut curtain appends a porta
    dict for roadmesh.tunnel's arched gates (Lugo Porta do Bispo Odoario, user 2026-11-19).
    """
    if infra_fn is None or not ON:
        return []
    x0, y0, x1, y1 = map(float, box)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), np.zeros(4))
    try:
        keys = mapcells.cells_for_points(la, lo, pad_lat=0.00005, pad_lon=0.00005, max_cells=64)
    except (ValueError, OverflowError):
        return []
    runs, seen = [], set()
    for key in keys:
        try:
            feats = infra_fn(key)
        except Exception as ex:
            log.debug("city walls: infrastructure cell %s unavailable: %s", key, ex)
            continue
        if feats is None or not len(feats):
            continue
        if feats.attrs.get("class") is None and feats.attrs.get("tags") is None:
            continue
        boxes = feats.boxes(frame)
        classes = feats.attrs.get("class")
        heights = feats.attrs.get("height")
        for i in range(len(feats)):
            fid = str(feats.ids[i])
            if fid in seen or int(feats.kind[i]) not in (mapgeom.LINE, mapgeom.POLYGON):
                continue
            b = boxes[i]
            if b[2] < x0 - BBOX_PAD_M or b[0] > x1 + BBOX_PAD_M or b[3] < y0 - BBOX_PAD_M or b[1] > y1 + BBOX_PAD_M:
                continue
            tags = _tags(feats, i)
            cls = str(classes[i]).strip().lower() if classes is not None else ""
            try:
                h_attr = float(np.asarray(heights)[i]) if heights is not None else float("nan")
            except (TypeError, ValueError, IndexError):
                h_attr = float("nan")
            got = dims(tags, h_attr)
            if got is None:
                continue
            h, thick = got
            seen.add(fid)
            if _deck_level_hint(feats, i):
                continue
            try:
                lv = float(np.asarray(feats.attrs.get("level"))[i])
            except (TypeError, ValueError, IndexError):
                lv = 0.0
            # city walls often carry OSM layer=-1 for map rendering order, not a buried wall
            if lv > 0:
                continue
            for part in feats.parts(i):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))
                xy = _resample(np.column_stack((e, n)), STONE_STEP_M)
                if len(xy) < 2:
                    continue
                # closed polygon ring: drop the repeated closing vertex for the solid run
                if int(feats.kind[i]) == mapgeom.POLYGON and len(xy) > 2 and \
                        float(dnp.hypot(*(xy[0] - xy[-1]).T)) < 0.05:
                    xy = xy[:-1]
                    if len(xy) < 2:
                        continue
                    xy = np.vstack((xy, xy[0]))
                mid = (xy[:-1] + xy[1:]) / 2
                keep = (mid[:, 0] >= x0) & (mid[:, 0] < x1) & (mid[:, 1] >= y0) & (mid[:, 1] < y1)
                if not keep.any():
                    continue
                if roads or frame is not None:
                    blocked = _porta_road_cuts(xy, roads or (), ROAD_GAP_M, frame=frame)
                    keep &= ~(blocked[:-1] | blocked[1:])
                if suppress:
                    under = _under_models(xy, suppress)
                    keep &= ~(under[:-1] | under[1:])
                j, prev_end = 0, None
                while j < len(keep):
                    if not keep[j]:
                        j += 1
                        continue
                    k = j
                    while k < len(keep) and keep[k]:
                        k += 1
                    run = xy[j:k + 1]
                    pieces = _split_sharp_corners(run)
                    for pi, piece in enumerate(pieces):
                        runs.append((piece, h, thick))
                        if portas_out is not None and prev_end is not None and pi == 0:
                            gap = float(dnp.hypot(*(piece[0] - prev_end)))
                            if PORTA_GAP_M[0] <= gap <= PORTA_GAP_M[1]:
                                portas_out.append({"a": np.array(prev_end, np.float64),
                                                   "b": np.array(piece[0], np.float64),
                                                   "thick": float(thick), "h": float(h)})
                        prev_end = piece[-1]
                    j = k
    if not runs:
        return []
    allxy = np.concatenate([r for r, _h, _t in runs])
    lat, lon, _ = frame.enu_to_geodetic(allxy[:, 0], allxy[:, 1], np.zeros(len(allxy)))
    _, _, z = frame.geodetic_to_enu(lat, lon, np.asarray(elev(lat, lon), np.float64))
    z = np.asarray(z, np.float64)
    out, k = [], 0
    for xy, h, thick in runs:
        zz = z[k:k + len(xy)]
        k += len(xy)
        d = np.gradient(xy, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        nl = np.column_stack((-d[:, 1], d[:, 0]))
        top = zz + h
        out.append({"base": xy + nl * (thick / 2), "toward": nl, "top": top, "back_top": top.copy(),
                    "foot": zz - STONE_FOOT_M, "thick": np.full(len(xy), thick), "parapet": True,
                    "concrete": False, "mountain": False, "rock": False, "city_wall": True})
    if portas_out is not None and portas_out:
        filled = []
        for g in portas_out:
            if "foot" in g and "top" in g and "clear_h" in g and "toward_a" in g:
                filled.append(g)
                continue
            a, b = np.asarray(g["a"], np.float64)[:2], np.asarray(g["b"], np.float64)[:2]
            along = b - a
            along = along / max(float(dnp.hypot(*along)), 1e-9)
            side = np.array([-along[1], along[0]])

            def _end_wall(p):
                best, bd = None, np.inf
                for w in out:
                    c = w["base"] - w["toward"] * (w["thick"][:, None] / 2)
                    for ei in (0, -1):
                        dd = float(dnp.hypot(*(c[ei] - p)))
                        if dd < bd:
                            bd, best = dd, (w, ei)
                return best, bd

            ea, da = _end_wall(a)
            eb, db = _end_wall(b)
            if ea is None or eb is None or da > 1.0 or db > 1.0:
                continue
            wa, ia = ea
            wb, ib = eb
            twa = np.asarray(wa["toward"][ia], np.float64)[:2]
            twb = np.asarray(wb["toward"][ib], np.float64)[:2]
            if float(dnp.dot(twa, side)) < 0:
                twa = -twa
            if float(dnp.dot(twb, side)) < 0:
                twb = -twb
            # a = end of previous run → into gap along +along; b = start of next → into gap along -along
            into_a = along if (ia == -1 or ia == len(wa["toward"]) - 1) else -along
            into_b = -along if ib == 0 else along
            _square_abutment(wa, ia, twa, into_a)
            _square_abutment(wb, ib, twb, into_b)
            ca = wa["base"] - wa["toward"] * (wa["thick"][:, None] / 2)
            cb = wb["base"] - wb["toward"] * (wb["thick"][:, None] / 2)
            ia = int(np.argmin(dnp.hypot(*(ca - a).T)))
            ib = int(np.argmin(dnp.hypot(*(cb - b).T)))
            rec = _porta_record(ca[ia], cb[ib], wa["toward"][ia], wb["toward"][ib], g["thick"],
                                0.5 * (float(wa["top"][ia]) + float(wb["top"][ib])),
                                0.5 * (float(wa["foot"][ia]) + float(wb["foot"][ib])),
                                frame=frame)
            if rec is not None:
                filled.append(rec)
        portas_out[:] = filled
    return out
