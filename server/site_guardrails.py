"""Site-specific guardrail polylines (not from OpenStreetMap).

Hand-placed runs where OSM leaves a gap that Street View / PNOA show closed —
e.g. Firmistáns DP-0205 south edge across the village spur mouth. BNE_SITE_GUARDRAILS=off: none.
"""
import hashlib
import logging
import math
import os

import numpy as np

import dmath
import dnp
import geotiles
import guardrails
from guardrails import MODULE_HEIGHT_M, MODULE_LENGTH_M, MODULE_STEP_M

log = logging.getLogger("earthd.site_guardrails")

ON = os.environ.get("BNE_SITE_GUARDRAILS", "on") != "off"

# Firmistáns / DP-0205 spur mouth: one straight run across the asphalt opening
# (user WGS84 2026-11-25 + Street View / PNOA). Ends:
#   (-8.617101, 42.829761) → (-8.616931, 42.829645).
# cull_roads=False: this rail is meant to cross the spur carriageway.
_FIRMISTANS_DP0205_CLOSE = (
    (-8.617101, 42.829761),
    (-8.616931, 42.829645),
)

FIRMISTANS_DP0205 = {
    "id": "firmistans_dp0205_close",
    "bbox": (42.82950, -8.61725, 42.82990, -8.61680),
    "polylines": (_FIRMISTANS_DP0205_CLOSE,),
    "cull_roads": False,
}

SITES = (FIRMISTANS_DP0205,)


def _site_near_box(site, frame, box):
    """True when the tile's ENU box may overlap the site's lat/lon bbox."""
    la0, lo0, la1, lo1 = site["bbox"]
    x0, y0, x1, y1 = map(float, box)
    tla, tlo, _ = frame.enu_to_geodetic(
        np.array([x0, x0, x1, x1], np.float64),
        np.array([y0, y1, y0, y1], np.float64),
        np.zeros(4),
    )
    if float(np.max(tla)) < la0 or float(np.min(tla)) > la1 or float(np.max(tlo)) < lo0 or float(np.min(tlo)) > lo1:
        return False
    return True


def _line_enu(frame, pts):
    """(n, 2) ENU east/north of a lon/lat chain."""
    lon = np.array([p[0] for p in pts], np.float64)
    lat = np.array([p[1] for p in pts], np.float64)
    e, n, _ = frame.geodetic_to_enu(lat, lon, np.zeros(len(pts)))
    return np.column_stack((e, n))


def _at(line, arc, s):
    """Point and unit tangent on the polyline at arc length s."""
    s = float(np.clip(s, 0.0, float(arc[-1])))
    i = int(np.searchsorted(arc, s, side="right") - 1)
    i = max(0, min(i, len(line) - 2))
    t = 0.0 if arc[i + 1] <= arc[i] else (s - arc[i]) / (arc[i + 1] - arc[i])
    p = line[i] + t * (line[i + 1] - line[i])
    d = line[i + 1] - line[i]
    L = float(dnp.norm(d)) or 1.0
    return p, d / L


def _row(group, p, a, b, za, zb, z, rank):
    """One Forest row in guardrails.forest_rows layout (stock Italy modules)."""
    forward = np.array([b[0] - a[0], b[1] - a[1], zb - za], np.float64)
    forward /= max(float(dnp.norm(forward)), 1e-9)
    up = np.array([0.0, 0.0, 1.0]) - forward[2] * forward
    up /= max(float(dnp.norm(up)), 1e-9)
    back = np.cross(up, forward)
    back /= max(float(dnp.norm(back)), 1e-9)
    yaw = math.degrees(dmath.atan2(float(forward[1]), float(forward[0])))
    return [group, float(p[0]), float(p[1]), float(z), yaw, 0.0, MODULE_HEIGHT_M, rank,
            *map(float, forward), *map(float, back), *map(float, up)]


def rows_for_site(site, frame, box, elev, roads=()):
    """Guardrail Forest rows of one site whose module centres fall in box.

    roads: optional build_tile near_roads; modules that cut across a carriageway
    are dropped (same rule as mapped guardrails._across_road).
    """
    if not _site_near_box(site, frame, box):
        return []
    rsegs = (guardrails._road_segments(roads)
             if roads and site.get("cull_roads", True) else None)
    out = []
    for pts in site.get("polylines") or ():
        if len(pts) < 2:
            continue
        line = _line_enu(frame, pts)
        seg = dnp.hypot(*np.diff(line, axis=0).T)
        line = line[np.r_[True, seg > 1e-4]]
        if len(line) < 2:
            continue
        arc = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(line, axis=0).T))]
        total = float(arc[-1])
        if total < 1.0:
            continue
        count = max(1, int(math.floor((total - MODULE_LENGTH_M) / MODULE_STEP_M)) + 1)
        covered = MODULE_LENGTH_M + (count - 1) * MODULE_STEP_M
        start = 0.5 * (total - covered)
        spans = []
        for k in range(count):
            sa = start + k * MODULE_STEP_M
            sb = sa + MODULE_LENGTH_M
            a, _ = _at(line, arc, float(sa))
            b, _ = _at(line, arc, float(sb))
            if float(dnp.hypot(*(b - a))) < 0.05:
                continue
            if rsegs is not None and guardrails._across_road(a, b, rsegs):
                continue
            p = 0.5 * (a + b)
            if not geotiles.box_owns(box, *p):
                continue
            rank_bytes = hashlib.blake2b(
                f"{site.get('id')}:{k}".encode("utf-8"), digest_size=4).digest()
            rank = int.from_bytes(rank_bytes, "big") / 4294967296.0
            spans.append((k, a, b, p, rank))
        if not spans:
            continue
        # Caps: start (1) at first end, run (0) in the middle, end (2) at last.
        for i, (k, a, b, p, rank) in enumerate(spans):
            group = 0
            if i == 0 and len(spans) > 1:
                group = 1
                p, a, b = a, a, b
            elif i == len(spans) - 1 and len(spans) > 1:
                group = 2
                p, a, b = b, a, b
            la, lo, _ = frame.enu_to_geodetic(
                np.array([a[0], p[0], b[0]]), np.array([a[1], p[1], b[1]]), np.zeros(3))
            h = np.asarray(elev(la, lo), np.float64).reshape(-1)
            _, _, zz = frame.geodetic_to_enu(la, lo, h)
            out.append(_row(group, p, a, b, float(zz[0]), float(zz[2]), float(zz[1]), rank))
    return out


def rows(frame, box, elev, roads=()):
    """Forest rows of every site overlapping box (same layout as guardrails.forest_rows)."""
    if not ON:
        return []
    out = []
    for site in SITES:
        try:
            out.extend(rows_for_site(site, frame, box, elev, roads=roads))
        except Exception as ex:
            log.warning("site_guardrails: %s: %s: %s", site.get("id"), type(ex).__name__, ex)
    return out
