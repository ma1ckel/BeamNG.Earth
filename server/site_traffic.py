"""Site-specific AI navgraph cuts and quiet-road overrides.

Firmistáns DP-0205: the site guardrail closes the village spur mouth; OSM still
joins that spur to DP-0205, so traffic drives into the rail. Drop every graph
edge whose centreline crosses the same cut line as the guardrail.

Firmistáns village access (user 2026-11-25): the narrow road from the forest up
to DP-0205 sees ~1 car/hour and never has parked cars — demote drivability below
the stock spawn floor and clear parking spots in that corridor.

BNE_SITE_TRAFFIC_CUTS=off: none.
"""
import logging
import os

import numpy as np

from site_guardrails import FIRMISTANS_DP0205, _FIRMISTANS_DP0205_CLOSE

log = logging.getLogger("earthd.site_traffic")

ON = os.environ.get("BNE_SITE_TRAFFIC_CUTS", "on") != "off"

# Same polyline as site_guardrails.FIRMISTANS_DP0205 (keep in lockstep).
FIRMISTANS_DP0205_CUT = {
    "id": "firmistans_dp0205_close",
    "bbox": FIRMISTANS_DP0205["bbox"],
    "polylines": (_FIRMISTANS_DP0205_CLOSE,),
    # Metres past each end + lateral reach so a spur centreline a few m off still
    # loses its junction edge.
    "pad_m": 2.0,
}

# Village access marked by the user (SW forest → NE DP-0205 junction): quiet + no parking.
# Demote only local streets (drivability ≤ max_from); leave tertiary DP-0205 alone.
FIRMISTANS_QUIET = {
    "id": "firmistans_quiet_access",
    "bbox": (42.82680, -8.62050, 42.82985, -8.61640),
    "max_drivability": 0.30,   # below trafficUtils minDrivability 0.5 → no random spawns
    "max_from": 0.85,          # only demote residential/unclassified/… (not tertiary 0.9)
    "no_parking": True,
}

CUT_SITES = (FIRMISTANS_DP0205_CUT,)
QUIET_SITES = (FIRMISTANS_QUIET,)
SITES = CUT_SITES              # cut_edges iterates SITES (polylines)


def _site_near_centre(site, frame, cx, cy, window):
    """True when the navgraph window may overlap the site's lat/lon bbox."""
    la0, lo0, la1, lo1 = site["bbox"]
    x = np.array([cx - window, cx - window, cx + window, cx + window], np.float64)
    y = np.array([cy - window, cy + window, cy - window, cy + window], np.float64)
    tla, tlo, _ = frame.enu_to_geodetic(x, y, np.zeros(4))
    if float(np.max(tla)) < la0 or float(np.min(tla)) > la1 or float(np.max(tlo)) < lo0 or float(np.min(tlo)) > lo1:
        return False
    return True


def _line_enu(frame, pts):
    """(n, 2) ENU of a lon/lat chain."""
    lon = np.array([p[0] for p in pts], np.float64)
    lat = np.array([p[1] for p in pts], np.float64)
    e, n, _ = frame.geodetic_to_enu(lat, lon, np.zeros(len(pts)))
    return np.column_stack((e, n))


def _orient(ax, ay, bx, by, cx, cy):
    """Cross-product orientation of C relative to AB (>0 left, <0 right)."""
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(a, b, c, d):
    """True when AB and CD properly cross or touch (inclusive endpoints)."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)
    if o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0:
        # Colinear: overlap if projections intersect.
        return (max(min(ax, bx), min(cx, dx)) <= min(max(ax, bx), max(cx, dx)) + 1e-9
                and max(min(ay, by), min(cy, dy)) <= min(max(ay, by), max(cy, dy)) + 1e-9)
    return (o1 == 0 or o2 == 0 or (o1 > 0) != (o2 > 0)) and (o3 == 0 or o4 == 0 or (o3 > 0) != (o4 > 0))


def _seg_dist(a, b, p):
    """Distance from point p to segment AB."""
    ab = b - a
    L2 = float(ab @ ab) or 1e-12
    t = float(np.clip(((p - a) @ ab) / L2, 0.0, 1.0))
    q = a + t * ab
    return float(np.hypot(*(p - q)))


def _edge_hits_cut(a, b, c0, c1, pad_m):
    """True when edge AB crosses cut C0–C1 or comes within pad_m of it."""
    if _segments_intersect(a, b, c0, c1):
        return True
    # Near-miss: either endpoint within pad, or midpoints within pad of the other seg.
    if min(_seg_dist(c0, c1, a), _seg_dist(c0, c1, b),
           _seg_dist(a, b, c0), _seg_dist(a, b, c1),
           _seg_dist(c0, c1, 0.5 * (a + b))) <= pad_m:
        return True
    return False


def _cut_segments(frame, site):
    """List of ((x0,y0), (x1,y1), pad_m) ENU cut segments for one site."""
    pad = float(site.get("pad_m", 2.0))
    out = []
    for pts in site.get("polylines") or ():
        if len(pts) < 2:
            continue
        line = _line_enu(frame, pts)
        # Extend a little past each end so a connector just beyond the rail still drops.
        d = line[-1] - line[0]
        L = float(np.hypot(*d)) or 1.0
        u = d / L
        c0 = line[0] - pad * u
        c1 = line[-1] + pad * u
        out.append((c0, c1, pad))
    return out


def cut_edges(frame, pending, edges, cx, cy, window):
    """Drop navgraph edges that cross a site traffic cut; return the kept list.

    pending: {name: (x, y)} node positions before z is filled.
    edges: list of edge arrays [a, b, ...].
    """
    if not ON or not edges or not pending:
        return edges
    cuts = []
    for site in CUT_SITES:
        try:
            if not _site_near_centre(site, frame, cx, cy, window):
                continue
            cuts.extend(_cut_segments(frame, site))
        except Exception as ex:
            log.warning("site_traffic: %s: %s: %s", site.get("id"), type(ex).__name__, ex)
    if not cuts:
        return edges
    kept = []
    dropped = 0
    for e in edges:
        a = pending.get(e[0])
        b = pending.get(e[1])
        if a is None or b is None:
            kept.append(e)
            continue
        pa = np.asarray(a[:2], np.float64)
        pb = np.asarray(b[:2], np.float64)
        hit = False
        for c0, c1, pad in cuts:
            if _edge_hits_cut(pa, pb, c0, c1, pad):
                hit = True
                break
        if hit:
            dropped += 1
            continue
        kept.append(e)
    if dropped:
        log.info("site_traffic: dropped %d navgraph edge(s) across site cut(s)", dropped)
    return kept


def _point_in_bbox(lat, lon, bbox):
    la0, lo0, la1, lo1 = bbox
    return la0 <= lat <= la1 and lo0 <= lon <= lo1


def lower_drivability(frame, pending, edges, cx, cy, window):
    """Cap drivability on quiet-site local streets (in place); return edges."""
    if not ON or not edges or not pending:
        return edges
    sites = []
    for site in QUIET_SITES:
        try:
            if site.get("max_drivability") is None:
                continue
            if not _site_near_centre(site, frame, cx, cy, window):
                continue
            sites.append(site)
        except Exception as ex:
            log.warning("site_traffic: %s: %s: %s", site.get("id"), type(ex).__name__, ex)
    if not sites:
        return edges
    n = 0
    for e in edges:
        a = pending.get(e[0])
        b = pending.get(e[1])
        if a is None or b is None:
            continue
        mid = 0.5 * (np.asarray(a[:2], np.float64) + np.asarray(b[:2], np.float64))
        la, lo, _ = frame.enu_to_geodetic(float(mid[0]), float(mid[1]), 0.0)
        driv = float(e[6])
        for site in sites:
            if driv > float(site.get("max_from", 1.0)):
                continue
            if not _point_in_bbox(float(la), float(lo), site["bbox"]):
                continue
            cap = float(site["max_drivability"])
            if driv > cap:
                e[6] = cap
                n += 1
            break
    if n:
        log.info("site_traffic: lowered drivability on %d quiet-road edge(s)", n)
    return edges


def filter_parking(frame, spots):
    """Drop parked-car spot rows that fall inside a no_parking quiet site."""
    if not ON or not spots:
        return spots
    bboxes = [s["bbox"] for s in QUIET_SITES if s.get("no_parking")]
    if not bboxes:
        return spots
    xy = np.array([[r[0], r[1]] for r in spots], np.float64)
    la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    keep = np.ones(len(spots), bool)
    for bbox in bboxes:
        la0, lo0, la1, lo1 = bbox
        keep &= ~((la >= la0) & (la <= la1) & (lo >= lo0) & (lo <= lo1))
    if int((~keep).sum()):
        log.info("site_traffic: cleared %d parking spot(s) in quiet corridors", int((~keep).sum()))
    return [r for r, ok in zip(spots, keep) if ok]
