"""Site-specific wooden perimeter fences (not from OpenStreetMap).

Hand-placed polylines for properties we want drawn outside the French fence path
(fences.french_rows is France-only). Each site lists open chains of wood panels
(fr_fence_wood) at a target height; gaps between chains are the pedestrian door
(fr_gate_wood leaf) and the always-open vehicle gate (no mesh — drive through).

Firmistáns, Ames (parcel 1319109NH3411N): cadastral outline; road frontage turns
the NW corner, then a wood picket pedestrian gate, then fence up to the portón whose
south end lines up with the garage's south pillars (site_buildings). BNE_SITE_FENCES=off: none.
"""
import logging
import math
import os

import numpy as np

import geotiles
from fences import FR_HEIGHTS, PANEL_M, _forest_rows, _french_panel_row, _on_road, _panels, _yaw
from site_buildings import FIRMISTANS_GARAGE_SOUTH_S_M

log = logging.getLogger("earthd.site_fences")

ON = os.environ.get("BNE_SITE_FENCES", "on") != "off"

# Wood picket pedestrian gate (bne_fr_gate_wood.dae): 1.0 m wide x 1.5 m tall.
G_PED_GATE = "fr_gate_wood"
PED_GATE_H = 1.5

# Cadastre 1319109NH3411N corners (lon, lat), WGS84.
_NW = (-8.619124, 42.827062)
_NE = (-8.617954, 42.826691)
_SE = (-8.618029, 42.826562)
_SW = (-8.619212, 42.826910)

# Road frontage NW → SW stations (m): corner stub, ped door, mid fence, portón, south stub.
# Portón south = garage south pillars (FIRMISTANS_GARAGE_SOUTH_S_M).
_CORNER_M = 2.2
_PED_M = 1.0
_VEH_M = 4.0
_VEH_SOUTH_M = FIRMISTANS_GARAGE_SOUTH_S_M
_VEH_NORTH_M = _VEH_SOUTH_M - _VEH_M


def _along_frontage(s_m):
    """Point s_m metres from NW toward SW along the road frontage (lon, lat)."""
    # Frontage length ~18.38 m; parametric from NW to SW.
    t = s_m / 18.38277800819934
    return (_NW[0] + t * (_SW[0] - _NW[0]), _NW[1] + t * (_SW[1] - _NW[1]))


_FRONT_CORNER_END = _along_frontage(_CORNER_M)
_FRONT_MID_START = _along_frontage(_CORNER_M + _PED_M)
_FRONT_MID_END = _along_frontage(_VEH_NORTH_M)
_FRONT_SOUTH_START = _along_frontage(_VEH_SOUTH_M)

FIRMISTANS_09 = {
    "id": "firmistans_09",
    "style": "wood",
    "height_m": 1.5,
    "bbox": (42.82645, -8.61940, 42.82720, -8.61780),
    "polylines": (
        (
            _NW, _NE,
            (-8.617971, 42.826630),
            (-8.617976, 42.826631),
            _SE, _SW,
        ),
        (_NW, _FRONT_CORNER_END),
        (_FRONT_MID_START, _FRONT_MID_END),
        (_FRONT_SOUTH_START, _SW),
    ),
    # Documented gap stations for tests (NW→SW metres along the frontage).
    "veh_north_m": _VEH_NORTH_M,
    "veh_south_m": _VEH_SOUTH_M,
    "ped_north_m": _CORNER_M,
    "ped_south_m": _CORNER_M + _PED_M,
    # Midpoint of the pedestrian opening: place fr_gate_wood there (closed leaf).
    "ped_gate_s_m": _CORNER_M + 0.5 * _PED_M,
}

# Entrance road muro on the east verge (right when driving toward the Firmistáns
# sign): OSM way 195215113 offset ~3.2 m to the plot side. No OSM building on that
# finca, so doors()/roadside never drew it. Street View is not one height: tall
# unplastered block with pillars on the south stretch, then a much lower stub
# (~0.55 m) toward the village / driveway openings — not a continuous 2 m corridor.
_ENT_ALTO = (
    (-8.618470, 42.828248),
    (-8.618359, 42.828447),
    (-8.618193, 42.828705),
    (-8.618166, 42.828720),
    (-8.618137, 42.828721),
    (-8.618041, 42.828698),
    (-8.617972, 42.828696),
    (-8.617912, 42.828720),
)
# Stop short of the junction with residential 238172943 / track 938058395 —
# continuing north put panels on the crossing carriageway (user 2026-11-24).
_ENT_BAJO = (
    (-8.617860, 42.828760),   # after the recess / portón gap
    (-8.617724, 42.828877),
    (-8.617587, 42.829026),
)

FIRMISTANS_ENTRADA_ALTO = {
    "id": "firmistans_entrada_alto",
    "style": "gl_block",
    "height_m": 1.95,
    "bbox": (42.82815, -8.61870, 42.82878, -8.61780),
    "polylines": (_ENT_ALTO,),
}

FIRMISTANS_ENTRADA_BAJO = {
    "id": "firmistans_entrada_bajo",
    "style": "gl_block",
    "height_m": 0.55,
    # Wide enough to cover both verges so galicia_roadside cannot rebuild a tall
    # gl_block corridor where Street View only has this low stub.
    "bbox": (42.82870, -8.61855, 42.82910, -8.61740),
    "polylines": (_ENT_BAJO,),
}

# Firmistáns street-front gl_block muro: one straight run (user final adjust
# 2026-11-25 from PNOA, NE tip tweaked). cull_roads=False: road paint floods
# this frontage and must not erase the panels.
#   (-8.617441, 42.829358) → (-8.617395, 42.829455)
_FIRMISTANS_31_WALL = (
    (-8.617441, 42.829358),
    (-8.617395, 42.829455),
)

FIRMISTANS_31_WALL = {
    "id": "firmistans_31_wall",
    "style": "gl_block",
    "height_m": 1.20,
    "bbox": (42.82925, -8.61755, 42.82955, -8.61725),
    "polylines": (_FIRMISTANS_31_WALL,),
    "cull_roads": False,
}

# Legacy name kept for tests; empty — replaced by FIRMISTANS_31_WALL.
FIRMISTANS_PORTON = {
    "id": "firmistans_porton",
    "style": "gl_block",
    "height_m": 1.20,
    "bbox": (42.82910, -8.61780, 42.82975, -8.61710),
    "polylines": (),
}

SITES = (FIRMISTANS_09, FIRMISTANS_ENTRADA_ALTO, FIRMISTANS_ENTRADA_BAJO, FIRMISTANS_31_WALL,)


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


def _site_spacing(style, height_m):
    """Panel centre spacing so a full panel's uniform scale reaches height_m."""
    catalog = FR_HEIGHTS.get(style, 1.16)
    target = float(height_m) if height_m else catalog
    return PANEL_M * (target / max(catalog, 1e-6))


def _site_panels(style, line, height_m):
    """Centres along line with spacing matched to the uniform scale for height_m."""
    return _panels(line, spacing=_site_spacing(style, height_m))


def _ped_gate_pending(site, frame, box):
    """One fr_gate_wood leaf centred in the pedestrian opening, facing along the frontage."""
    s = site.get("ped_gate_s_m")
    if s is None:
        return []
    lon, lat = _along_frontage(float(s))
    e, n, _ = frame.geodetic_to_enu(lat, lon, 0.0)
    centre = np.array([float(e), float(n)], np.float64)
    if not geotiles.box_owns(box, *centre):
        return []
    # Tangent NW→SW along the road frontage (same as fence panels).
    a = _line_enu(frame, (_NW, _SW))
    d = a[1] - a[0]
    L = float(math.hypot(*d)) or 1.0
    tangent = d / L
    return [(G_PED_GATE, float(centre[0]), float(centre[1]), _yaw(*tangent), PED_GATE_H, 0.0)]


def rows_for_site(site, frame, box, elev, roads=None):
    """Forest rows of one site whose panel centres fall in box.

    roads: optional build_tile near_roads ((fid, spec, centreline, …), …); panels
    whose centres sit on a carriageway are dropped (same rule as mapped fences).
    """
    if not _site_near_box(site, frame, box):
        return []
    style = site.get("style", "wood")
    if style not in FR_HEIGHTS:
        return []
    height_m = float(site.get("height_m") or FR_HEIGHTS[style])
    pending = []
    for pts in site.get("polylines") or ():
        if len(pts) < 2:
            continue
        line = _line_enu(frame, pts)
        for centre, tangent, length_m in _site_panels(style, line, height_m):
            if geotiles.box_owns(box, *centre):
                pending.append(_french_panel_row(style, centre, tangent, length_m))
    pending.extend(_ped_gate_pending(site, frame, box))
    if not pending:
        return []
    xy = np.array([[p[1], p[2]] for p in pending], np.float64)
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    _, _, z = frame.geodetic_to_enu(lat, lon, np.asarray(elev(lat, lon), np.float64))
    if roads and site.get("cull_roads", True):
        keep = ~_on_road(xy, np.asarray(z, np.float64), roads)
        pending = [p for p, ok in zip(pending, keep) if ok]
        z = np.asarray(z, np.float64)[keep]
        if not pending:
            return []
    return _forest_rows(pending, z)

def rows(frame, box, elev, roads=None):
    """Forest rows [group, x, y, z, yaw, scale, height, rank] of every site overlapping box."""
    if not ON:
        return []
    out = []
    for site in SITES:
        try:
            out.extend(rows_for_site(site, frame, box, elev, roads=roads))
        except Exception as ex:
            log.warning("site_fences: %s: %s: %s", site.get("id"), type(ex).__name__, ex)
    return out
