"""Site-specific building patches (not from OpenStreetMap / Overture alone).

Named housing type 43B (Firmistáns modern villa, Ames/Galicia):
  - house: flat gravel / canto-rodado roof, light grey granite facade, no porch
  - parking (explicit sites only): open 0.50 m wood-edged slab, anthracite Ø~0.14 m
    posts, enclosed wood lavadero under the back of the slab

Reference parcels:
  - 1319109NH3411N (43B prototype) + twin 1319110NH3411N (43C carport)
  - 1219811NH3411N and other flat-roof villas in TYPE_43B_ZONE

When a house in the zone is already planned as flat (or pinned below), it gets the
43B house look. Carports are never invented — only the listed parking sites.

BNE_SITE_BUILDINGS=off: none.
"""
import logging
import math
import os

import numpy as np

log = logging.getLogger("earthd.site_buildings")

ON = os.environ.get("BNE_SITE_BUILDINGS", "on") != "off"

# Named housing type: flat gravel roof modern villa (prototype parcel 1319109).
TYPE_43B = "43B"
# Light cool-grey granite cladding (bne_bld_stone tint 5 — Street View 2026-11-25).
TYPE_43B_GRANITE_TINT = 5
# Traditional Galician dwelling: pitched clay tile, granite rubble, sash windows.
TYPE_GALICIAN = "galician"
# Corridor of modern flat-roof villas west of the Firmistáns road (Ames).
# la0, lo0, la1, lo1 — houses already flat here get the 43B gravel look.
TYPE_43B_ZONE = (42.82640, -8.61955, 42.82790, -8.61835)
TYPE_43B_HOUSE_AREA_M2 = (60.0, 450.0)  # villa-sized; skip sheds and blocks

# Cadastre building 1319109NH3411N garage (lon, lat), closed. South edge along the road
# frontage is at ~11.28 m from the parcel NW corner — site_fences aligns the
# portón's south end to that same station.
FIRMISTANS_GARAGE_RING = (
    (-8.619081, 42.826994),
    (-8.619071, 42.827011),
    (-8.618999, 42.826988),
    (-8.619009, 42.826971),
    (-8.619023, 42.826946),
    (-8.619000, 42.826938),
    (-8.619012, 42.826917),   # south-east corner (portón south alignment)
    (-8.619099, 42.826945),
    (-8.619108, 42.826948),
    (-8.619081, 42.826994),
)
FIRMISTANS_GARAGE_SOUTH_S_M = 11.28

# Neighbour garage — cadastre 1319110NH3411N ring0.
NEIGHBOR_GARAGE_RING = (
    (-8.619134, 42.826855),
    (-8.619122, 42.826875),
    (-8.619063, 42.826856),
    (-8.619074, 42.826836),
    (-8.619100, 42.826791),
    (-8.619160, 42.826810),
    (-8.619134, 42.826855),
)

# Lavadero: strip against the back wall under the slab (as on 43C), depth toward the street.
LAVADERO_DEPTH_M = 3.2
LAVADERO_WALL_HALF_M = 0.10
LAVADERO_INSET_M = 0.10
# 43B only: east wall was past the slab — pull it west in steps while tuning.
LAVADERO_EAST_INSET_43B_M = 2.2

# Open-bay posts: real carport has slim steel columns (anthracite), ~½ the stock canopy post.
POST_RADIUS_M = 0.07          # stock CANOPY_POST_HALF_M is 0.14 → diameter 0.28; half → radius 0.07
POST_SIDES = 10
POST_IN_M = 0.35              # inset from the street-face OBB corners

# LOOKS key: must be "mat|k" (plain mat names fall back to the facade window sheet).
GRAVEL_ROOF = None  # filled lazily: f"{buildings.ROOF_GRAVEL}|0"


def _gravel_roof(bld):
    global GRAVEL_ROOF
    if GRAVEL_ROOF is None:
        GRAVEL_ROOF = f"{bld.ROOF_GRAVEL}|0"
    return GRAVEL_ROOF


FIRMISTANS_PARKING = {
    "id": "firmistans_parking",
    "kind": "parking",
    "type": TYPE_43B,
    "lat": 42.826965,
    "lon": -8.619048,
    "match_m": 10.0,
    "clear_h": 2.30,
    "volume_h": 0.50,
    "ring": FIRMISTANS_GARAGE_RING,
    "lavadero_east_inset_m": LAVADERO_EAST_INSET_43B_M,
    "bbox": (42.82670, -8.61935, 42.82715, -8.61870),
}

# Main dwelling further into the plot (east of the garage / away from the road).
# Tight match + bbox: a loose radius grabbed traditional pitched neighbours
# (Firmistáns Street View house near DP-0205 must stay atlantic pitched).
FIRMISTANS_HOUSE = {
    "id": "firmistans_house",
    "kind": "house",
    "type": TYPE_43B,
    "lat": 42.826899,
    "lon": -8.618816,
    "match_m": 14.0,
    "bbox": (42.82655, -8.61910, 42.82710, -8.61840),
}

# Twin modern house next door (parcel 1319110NH3411N).
NEIGHBOR_PARKING = {
    "id": "firmistans_neighbor_parking",
    "kind": "parking",
    "type": TYPE_43B,
    "lat": 42.826840,
    "lon": -8.619112,
    "match_m": 10.0,
    "clear_h": 2.30,
    "volume_h": 0.50,
    "ring": NEIGHBOR_GARAGE_RING,
    "bbox": (42.82655, -8.61940, 42.82700, -8.61870),
}

NEIGHBOR_HOUSE = {
    "id": "firmistans_neighbor_house",
    "kind": "house",
    "type": TYPE_43B,
    "lat": 42.826755,
    "lon": -8.618875,
    "match_m": 14.0,
    "bbox": (42.82645, -8.61920, 42.82695, -8.61840),
}

# Flat-roof villa NW of the road (cadastre 1219811NH3411N) — same 43B house look.
FLAT_43B_1219811 = {
    "id": "firmistans_1219811",
    "kind": "house",
    "type": TYPE_43B,
    "lat": 42.827650,
    "lon": -8.619153,
    "match_m": 14.0,
    "bbox": (42.82740, -8.61940, 42.82785, -8.61885),
}

# Lugar Firmistáns 31, Ames: one Overture/ML footprint wrongly covers TWO
# buildings (user photogrammetry 2026-11-25) — pink pitched dwelling uphill +
# grey flat annex toward the road. Footprints from user opposite-corner pins
# 2026-11-25: dwelling (-8.617211,42.829367)↔(-8.617111,42.829434);
# annex (-8.617120,42.829181)↔(-8.617013,42.829225).
_FIRMISTANS_31_DWELLING = (
    (-8.617211, 42.829367),
    (-8.617111, 42.829367),
    (-8.617111, 42.829434),
    (-8.617211, 42.829434),
)
_FIRMISTANS_31_ANNEX = (
    (-8.617120, 42.829181),
    (-8.617013, 42.829181),
    (-8.617013, 42.829225),
    (-8.617120, 42.829225),
)

FIRMISTANS_31_SPLIT = {
    "id": "firmistans_31_split",
    "kind": "split",
    "lat": 42.829302,
    "lon": -8.617114,
    "match_m": 28.0,
    "bbox": (42.82910, -8.61735, 42.82955, -8.61690),
    "parts": (
        {"type": TYPE_GALICIAN, "ring": _FIRMISTANS_31_DWELLING, "floors": 2, "height_m": 6.5},
        {"type": "annex", "ring": _FIRMISTANS_31_ANNEX, "floors": 1, "height_m": 3.0},
    ),
}

SITES = (FIRMISTANS_PARKING, FIRMISTANS_HOUSE, NEIGHBOR_PARKING, NEIGHBOR_HOUSE,
         FLAT_43B_1219811, FIRMISTANS_31_SPLIT)


def apply_type_43b_house(spec, bld):
    """Reusable 43B dwelling look: flat gravel roof, light grey granite, no porch."""
    granite = f"{bld.STONE}|{TYPE_43B_GRANITE_TINT}"
    return bld._spec_copy(
        spec,
        roof="flat",
        roof_mat=_gravel_roof(bld),
        facade=granite,
        wall=granite,
        porch=False,          # porches assume a pitched roof
        hf=False,
        skel=False,
        house_type=TYPE_43B,
    )


def apply_galician_house(spec, bld, *, ring=None, floors=None, height_m=None):
    """Traditional Galician look: pitched clay tile, granite rubble, sash windows."""
    stone = f"{bld.STONE_RUBBLE}|0"
    kw = dict(
        roof="gabled",
        roof_mat=f"{bld.ROOF_TILES}|2",
        pitch=32.0,
        wall=stone,
        facade=stone,
        band=bld.BAND_SASH,
        plain=False,
        porch=False,
        hf=False,
        skel=False,
        house_type=TYPE_GALICIAN,
    )
    if ring is not None:
        kw["ring"] = ring
    if floors is not None:
        kw["floors"] = int(floors)
        kw["floor_h"] = float(height_m or spec.height) / max(int(floors), 1)
    if height_m is not None:
        kw["height"] = float(height_m)
    return bld._spec_copy(spec, **kw)


def apply_annex(spec, bld, *, ring=None, floors=1, height_m=3.0):
    """Low flat annex / warehouse (Firmistáns 31 road-side block)."""
    stone = f"{bld.STONE}|0"
    h = float(height_m)
    f = max(int(floors), 1)
    kw = dict(
        roof="flat",
        roof_mat=f"{bld.ROOF_FLAT}|0",
        wall=stone,
        facade=stone,
        band=None,
        plain=True,
        windows=False,
        porch=False,
        hf=False,
        skel=False,
        floors=f,
        floor_h=h / f,
        height=h,
        house_type="annex",
    )
    if ring is not None:
        kw["ring"] = ring
    return bld._spec_copy(spec, **kw)


def patch_items(items, frame, x0, y0):
    """Rewrite matching [(Spec, gmin, gmax)] for Firmistáns parking + 43B house roofs."""
    if not ON or not items:
        return items
    import buildings as bld

    for site in SITES:
        try:
            kind = site.get("kind")
            if kind == "parking":
                _patch_parking(site, items, frame, x0, y0, bld)
            elif kind == "split":
                _patch_split(site, items, frame, x0, y0, bld)
            else:
                _patch_house_roof(site, items, frame, x0, y0, bld)
        except Exception as ex:
            log.warning("site_buildings: %s: %s: %s", site.get("id"), type(ex).__name__, ex)
    try:
        _apply_type_43b_zone(items, frame, x0, y0, bld)
    except Exception as ex:
        log.warning("site_buildings: type 43B zone: %s: %s", type(ex).__name__, ex)
    return items


def _ring_tile(frame, ring_ll, x0, y0):
    """Cadastre lon/lat ring → tile-relative ENU (n, 2), open (no closing duplicate)."""
    lon = np.array([p[0] for p in ring_ll], np.float64)
    lat = np.array([p[1] for p in ring_ll], np.float64)
    e, n, _ = frame.geodetic_to_enu(lat, lon, np.zeros(len(lat)))
    xy = np.column_stack((e - x0, n - y0))
    if len(xy) > 1 and np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    return xy


def _nearest(items, frame, x0, y0, lat, lon, match_m, *, skip_pilotis=False, bbox=None):
    """Nearest footprint centroid within match_m. When bbox is set, centroids outside
    (la0, lo0, la1, lo1) are ignored so a pin cannot steal a far traditional neighbour."""
    te, tn, _ = frame.geodetic_to_enu(float(lat), float(lon), 0.0)
    best_i, best_d = None, float(match_m)
    for i, (spec, gmin, gmax) in enumerate(items):
        if skip_pilotis and getattr(spec, "pilotis", None):
            continue
        ring = np.asarray(spec.ring, np.float64)
        if len(ring) < 3:
            continue
        c = ring.mean(0)
        if bbox is not None:
            cla, clo, _ = frame.enu_to_geodetic(
                np.array([c[0] + x0]), np.array([c[1] + y0]), np.zeros(1))
            la0, lo0, la1, lo1 = bbox
            if float(cla[0]) < la0 or float(cla[0]) > la1 or float(clo[0]) < lo0 or float(clo[0]) > lo1:
                continue
        d = float(math.hypot(c[0] + x0 - te, c[1] + y0 - tn))
        if d < best_d:
            best_i, best_d = i, d
    return best_i, best_d


def _patch_parking(site, items, frame, x0, y0, bld):
    # skip_pilotis: a neighbouring carport already raised must not be retargeted.
    best_i, best_d = _nearest(items, frame, x0, y0, site["lat"], site["lon"], site["match_m"],
                              skip_pilotis=True, bbox=site.get("bbox"))
    if best_i is None:
        return
    spec, gmin, gmax = items[best_i]
    clear_h = float(site["clear_h"])
    volume_h = float(site["volume_h"])
    wood = f"{bld.SIDING}|w0"
    ring = _ring_tile(frame, site["ring"], x0, y0) if site.get("ring") else spec.ring
    new = bld._spec_copy(
        spec,
        ring=ring,
        min_h=clear_h,
        height=volume_h,
        floors=1,
        floor_h=volume_h,
        roof="flat",
        roof_mat=_gravel_roof(bld),
        facade=wood,
        plain=True,
        windows=False,
        door=None,
        porch=False,
        stoop=False,
        shop=False,
        band=None,
        cls="house",
        pilotis=True,
        deck=False,
        lavadero_east_inset=float(site.get("lavadero_east_inset_m") or 0.0),
    )
    items[best_i] = (new, gmin, gmax)
    log.info("site_buildings: %s (%s) slab #%d (d=%.1f m, gravel roof)",
             site["id"], site.get("type") or TYPE_43B, best_i, best_d)


def _patch_house_roof(site, items, frame, x0, y0, bld):
    """Force the named house type (43B flat gravel, or galician pitched tile) on the dwelling."""
    best_i, best_d = _nearest(items, frame, x0, y0, site["lat"], site["lon"], site["match_m"],
                              skip_pilotis=True, bbox=site.get("bbox"))
    if best_i is None:
        return
    spec, gmin, gmax = items[best_i]
    kind = site.get("type") or TYPE_43B
    if kind == TYPE_GALICIAN:
        new = apply_galician_house(spec, bld)
    else:
        new = apply_type_43b_house(spec, bld)
    items[best_i] = (new, gmin, gmax)
    log.info("site_buildings: %s type %s on #%d (d=%.1f m)",
             site["id"], kind, best_i, best_d)


def _patch_split(site, items, frame, x0, y0, bld):
    """Replace one oversized footprint with several hand rings (Firmistáns 31 = 2 buildings)."""
    parts = site.get("parts") or ()
    if len(parts) < 2:
        return
    best_i, best_d = _nearest(items, frame, x0, y0, site["lat"], site["lon"], site["match_m"],
                              skip_pilotis=True, bbox=site.get("bbox"))
    if best_i is None:
        return
    spec, gmin, gmax = items[best_i]
    first = True
    for part in parts:
        ring = _ring_tile(frame, part["ring"], x0, y0)
        ptype = part.get("type") or TYPE_GALICIAN
        floors = part.get("floors")
        height_m = part.get("height_m")
        if ptype == "annex":
            new = apply_annex(spec, bld, ring=ring, floors=floors or 1, height_m=height_m or 3.0)
        else:
            new = apply_galician_house(spec, bld, ring=ring, floors=floors, height_m=height_m)
        if first:
            items[best_i] = (new, gmin, gmax)
            first = False
        else:
            items.append((new, gmin, gmax))
    log.info("site_buildings: %s split → %d parts (d=%.1f m)", site["id"], len(parts), best_d)


def _apply_type_43b_zone(items, frame, x0, y0, bld):
    """Any villa-sized flat-roof house in TYPE_43B_ZONE gets the 43B gravel look.

    Does not invent carports/lavaderos — those stay on explicit parking sites.
    Skips footprints already tagged house_type=43B (pinned sites above).
    """
    la0, lo0, la1, lo1 = TYPE_43B_ZONE
    amin, amax = TYPE_43B_HOUSE_AREA_M2
    skip_cls = {"apartments", "industrial", "warehouse", "garage", "shed", "barn",
                "church", "school", "hospital", "parking", "greenhouse", "hangar",
                "retail", "commercial", "office", "hotel"}
    n = 0
    for i, (spec, gmin, gmax) in enumerate(items):
        if getattr(spec, "pilotis", None):
            continue
        if getattr(spec, "house_type", None) == TYPE_43B:
            continue
        if spec.roof != "flat":
            continue
        ring = np.asarray(spec.ring, np.float64)
        if len(ring) < 3:
            continue
        area = abs(float(bld._area2(ring[:, :2])))
        if not (amin <= area <= amax):
            continue
        cls = (spec.cls or "").lower()
        if cls in skip_cls:
            continue
        c = ring.mean(0)
        la, lo, _ = frame.enu_to_geodetic(float(c[0]) + x0, float(c[1]) + y0, 0.0)
        if not (la0 <= la <= la1 and lo0 <= lo <= lo1):
            continue
        items[i] = (apply_type_43b_house(spec, bld), gmin, gmax)
        n += 1
    if n:
        log.info("site_buildings: type %s zone → %d flat-roof house(s)", TYPE_43B, n)


# Into the plot from the road (≈ NE for Firmistáns). Back wall = max along this.
_LAVADERO_INTO = np.array([0.55, 0.84], np.float64)


def lavadero_rect(ring, depth_m=LAVADERO_DEPTH_M, east_inset_m=0.0):
    """Back-wall lavadero under the carport, as a CCW 4-gon aligned with the roof.

    Same layout as 43C: a strip against the inland face, ~depth_m toward the street,
    full width of the OBB. Leaves the street side open to drive under.
    Uses oriented_box axes (same as the slab) so 43B's jagged cadastre ring stays square.
    east_inset_m: pull the east wall west (43B tuning toward the slab edge).
    """
    import buildings as bld
    r = np.asarray(ring, np.float64)[:, :2]
    if len(r) > 3 and np.allclose(r[0], r[-1]):
        r = r[:-1]
    c, u, hl, hw = bld.oriented_box(r)
    u = np.asarray(u, np.float64)
    v = np.array([-u[1], u[0]], np.float64)  # 90° CCW
    # Depth axis = the OBB axis more aligned with into-the-plot; +depth toward the back.
    if abs(float(np.dot(u, _LAVADERO_INTO))) >= abs(float(np.dot(v, _LAVADERO_INTO))):
        depth_ax, along_ax, depth_h, along_h = u, v, float(hl), float(hw)
    else:
        depth_ax, along_ax, depth_h, along_h = v, u, float(hw), float(hl)
    if float(np.dot(depth_ax, _LAVADERO_INTO)) < 0:
        depth_ax = -depth_ax
    # Keep a right-handed frame for a CCW ring.
    if float(depth_ax[0] * along_ax[1] - depth_ax[1] * along_ax[0]) < 0:
        along_ax = -along_ax
    depth = min(float(depth_m), 2.0 * depth_h * 0.45)
    d0, d1 = depth_h - depth, depth_h
    inset = min(LAVADERO_INSET_M, max(0.0, 2.0 * along_h * 0.04))
    a0, a1 = -along_h + inset, along_h - inset
    east_inset = max(0.0, float(east_inset_m or 0.0))
    if east_inset > 0.0:
        # Move the more-eastern end of the along span toward the west.
        if float(along_ax[0]) >= 0.0:
            a1 -= east_inset
        else:
            a0 += east_inset
        if a1 - a0 < 1.0:  # keep a usable room width
            mid = 0.5 * (a0 + a1)
            a0, a1 = mid - 0.5, mid + 0.5
    corners = np.array([
        c + depth_ax * d0 + along_ax * a0,
        c + depth_ax * d1 + along_ax * a0,
        c + depth_ax * d1 + along_ax * a1,
        c + depth_ax * d0 + along_ax * a1,
    ], np.float64)
    return corners


def draw_lavadero(m, ring, z0, z1, tok, east_inset_m=0.0):
    """Four solid wood walls (ground → soffit) enclosing the back-wall lavadero."""
    import buildings as bld
    rect = lavadero_rect(ring, east_inset_m=east_inset_m)
    if bld._area2(rect) < 0:
        rect = rect[::-1]
    half = LAVADERO_WALL_HALF_M
    for i in range(4):
        a, b = rect[i], rect[(i + 1) % 4]
        d = b - a
        length = float(math.hypot(*d))
        if length < 0.25:
            continue
        u = d / length
        mid = (a + b) * 0.5
        bld._box(m, mid, u, length * 0.5, half, z0, z1, tok)


def _point_in_ring(p, ring):
    """True if (e, n) is inside the CCW/CW ring (ray cast)."""
    x, y = float(p[0]), float(p[1])
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def open_bay_posts(ring, east_inset_m=0.0):
    """Street-corner posts of the open carport, including L-jog tips (skip lavadero).

    Keeps the OBB street extremes plus ring vertices on the street half — that restores
    the outer L-corner post under the cantilever (removed when we cut down to 2 posts).
    """
    import buildings as bld
    r = np.asarray(ring, np.float64)[:, :2]
    if len(r) > 3 and np.allclose(r[0], r[-1]):
        r = r[:-1]
    if bld._area2(r) < 0:
        r = r[::-1]
    lav = lavadero_rect(r, east_inset_m=east_inset_m)
    c, u, hl, hw = bld.oriented_box(r)
    u = np.asarray(u, np.float64)
    v = np.array([-u[1], u[0]], np.float64)
    if abs(float(np.dot(u, _LAVADERO_INTO))) >= abs(float(np.dot(v, _LAVADERO_INTO))):
        depth_ax, along_ax, depth_h, along_h = u, v, float(hl), float(hw)
    else:
        depth_ax, along_ax, depth_h, along_h = v, u, float(hw), float(hl)
    if float(np.dot(depth_ax, _LAVADERO_INTO)) < 0:
        depth_ax = -depth_ax
    # Street face of the OBB (opposite the back / lavadero), inset like canopy posts.
    street_d = -depth_h + POST_IN_M
    cand = [
        c + depth_ax * street_d + along_ax * (-along_h + POST_IN_M),
        c + depth_ax * street_d + along_ax * (along_h - POST_IN_M),
    ]
    # Outer L-jog tip (most-east street vertex) — OBB corners miss this cantilever.
    street_verts = [p for p in r if float((p - c) @ depth_ax) <= -0.05 * depth_h]
    if street_verts:
        tip = max(street_verts, key=lambda p: float(p[0]))
        inward = c - tip
        nrm = float(math.hypot(*inward)) or 1.0
        cand.append(tip + inward / nrm * POST_IN_M)
    posts = []
    for p in cand:
        p = np.asarray(p, np.float64)
        if _point_in_ring(p, lav):
            continue
        if min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in lav) < 0.45:
            continue
        if any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.85 for q in posts):
            continue
        posts.append(p)
    return np.asarray(posts, np.float64).reshape(-1, 2)


def _anthracite_tok(spec):
    """LOOKS token for dark anthracite steel posts."""
    import buildings as bld
    look = bld.custom_look(bld.METALWALL, bld.COLOR_NAMES["anthracite"])
    return bld._Looks(getattr(spec, "seed", 0.5) or 0.5)[look]


def draw_cylinder(m, c, radius, z0, z1, tok, sides=POST_SIDES):
    """Vertical n-gon prism approximating a steel post."""
    uv = ((0.002, 0.995), (0.012, 0.995), (0.012, 0.999), (0.002, 0.999))
    pts = []
    for i in range(sides):
        a = 2.0 * math.pi * i / sides
        pts.append((float(c[0]) + radius * math.cos(a), float(c[1]) + radius * math.sin(a)))
    for i in range(sides):
        a, b = pts[i], pts[(i + 1) % sides]
        m.quad((a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1), *uv, tok)


def draw_slab_and_posts(m, spec, gmin, gmax, roof_tok, post_tok, lite=False):
    """Solid roof slab on thin anthracite cylinders — lavadero walls wood (post_tok)."""
    import buildings as bld
    r = np.asarray(spec.ring, np.float64)[:, :2]
    if len(r) > 3 and np.allclose(r[0], r[-1]):
        r = r[:-1]
    if bld._area2(r) < 0:
        r = r[::-1]
    mh = float(spec.min_h or 0.0)
    slab = max(0.35, float(spec.height or 0.50))
    z_bot = bld.base_z(spec, gmin, gmax) + mh
    z_top = z_bot + slab
    # Gravel UVs at the material's own repeat (OWN_UV_M), else ROOF_UV_M.
    uv_m = float(bld.OWN_UV_M.get(bld.ROOF_GRAVEL, (bld.ROOF_UV_M, bld.ROOF_UV_M))[0])
    uv = [(p[0] / uv_m, p[1] / uv_m) for p in r]
    m.poly([(p[0], p[1], z_top) for p in r], uv, roof_tok)
    m.poly([(p[0], p[1], z_bot) for p in r[::-1]], uv[::-1], post_tok)
    edge_uv = ((0.002, 0.995), (0.012, 0.995), (0.012, 0.999), (0.002, 0.999))
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        m.quad((a[0], a[1], z_bot), (b[0], b[1], z_bot), (b[0], b[1], z_top), (a[0], a[1], z_top),
               *edge_uv, post_tok)
    east_inset = float(getattr(spec, "lavadero_east_inset", 0.0) or 0.0)
    posts = open_bay_posts(r, east_inset_m=east_inset)
    if lite and len(posts) > 4:
        posts = posts[::max(1, len(posts) // 4)]
    steel = _anthracite_tok(spec)
    z0 = gmin - bld.FOUNDATION_M
    for p in posts:
        draw_cylinder(m, p, POST_RADIUS_M, z0, z_bot, steel)
    # Enclosed lavadero against the back wall — all four wood walls.
    if not lite:
        draw_lavadero(m, r, z0, z_bot, post_tok, east_inset_m=east_inset)


def draw_pilotis(m, spec, gmin, z_soffit, tok, lite=False):
    """Legacy hook: same slim anthracite cylinders as draw_slab_and_posts."""
    import buildings as bld
    ring = np.asarray(spec.ring, np.float64)[:, :2]
    east_inset = float(getattr(spec, "lavadero_east_inset", 0.0) or 0.0)
    posts = open_bay_posts(ring, east_inset_m=east_inset)
    if lite and len(posts) > 4:
        posts = posts[::max(1, len(posts) // 4)]
    steel = _anthracite_tok(spec)
    for p in posts:
        draw_cylinder(m, p, POST_RADIUS_M, gmin - bld.FOUNDATION_M, z_soffit, steel)
