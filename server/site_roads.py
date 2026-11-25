"""Site-specific road surface overrides (map tags lag the ground truth).

Firmistáns, Ames (Bugallido): village tracks were rebuilt with asphalt / concrete
in 2021–2022 (POS+ 2020) but many OSM ways are still highway=track without
surface=asphalt — BeamNG.Earth then draws dirt strips. Force paved inside the
village asphalt zone; west of the user transition pins (Cotarelo ring included)
roads stay dirt — and are force-dirtied so photo-surface / stale paved facts
cannot keep them asphalt. BNE_SITE_ROADS=off: none.
"""
import os

import numpy as np

ON = os.environ.get("BNE_SITE_ROADS", "on") != "off"

# West edge of asphalt → dirt (user WGS84 2026-11-25), south → north:
#   Firmistáns 47, 58A, 59, 25 (Espadanal). East of the edge (higher lon) is
#   asphalt; west into Cotarelo / the woods stays unpaved.
FIRMISTANS_ASPHALT_WEST = (
    (42.826071, -8.620000),
    (42.828827, -8.619574),
    (42.829966, -8.619679),
    (42.833148, -8.619408),
)

# Soft bounds of the hamlet asphalt pocket + Cotarelo dirt ring.
FIRMISTANS_LAT0 = 42.8250
FIRMISTANS_LAT1 = 42.8336
FIRMISTANS_LON0 = -8.6230   # west edge of Cotarelo ring (OSM way 83198046)
FIRMISTANS_LON1 = -8.6155   # east edge (toward DP-0205 / village centre)

FIRMISTANS = {
    "id": "firmistans",
    # Bounding box used for quick reject (west = Cotarelo ring).
    "bbox": (FIRMISTANS_LAT0, FIRMISTANS_LON0, FIRMISTANS_LAT1, FIRMISTANS_LON1),
    "surface": "asphalt",
    # Every drivable class that OSM still tags as track/unpaved in the hamlet.
    "classes": ("track", "service", "unclassified", "residential", "path",
                "living_street", "unknown", "tertiary", "secondary"),
}

SITES = (FIRMISTANS,)


def asphalt_west_lon(lat):
    """Westmost asphalt longitude at lat (interpolated along user transition pins)."""
    pts = FIRMISTANS_ASPHALT_WEST
    la = float(lat)
    if la <= pts[0][0]:
        return pts[0][1]
    if la >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        la0, lo0 = pts[i]
        la1, lo1 = pts[i + 1]
        if la0 <= la <= la1:
            t = 0.0 if la1 <= la0 else (la - la0) / (la1 - la0)
            return lo0 + t * (lo1 - lo0)
    return pts[-1][1]


def in_asphalt_zone(lon, lat):
    """True when (lon, lat) sits on the asphalt side of the Firmistáns transitions."""
    la, lo = float(lat), float(lon)
    if la < FIRMISTANS_LAT0 or la > FIRMISTANS_LAT1 or lo > FIRMISTANS_LON1:
        return False
    return lo >= asphalt_west_lon(la)


def in_dirt_corridor(lon, lat):
    """True when (lon, lat) is on the Cotarelo / woods side of the transitions."""
    la, lo = float(lat), float(lon)
    if la < FIRMISTANS_LAT0 or la > FIRMISTANS_LAT1:
        return False
    if lo < FIRMISTANS_LON0 or lo > FIRMISTANS_LON1:
        return False
    return lo < asphalt_west_lon(la)


def _way_span(feats, i):
    """(a, b) coord slice of feature i, or None."""
    try:
        a = int(feats.coord_off[feats.ring_off[feats.part_off[i]]])
        b = int(feats.coord_off[feats.ring_off[feats.part_off[i + 1]]])
    except Exception:
        return None
    if b <= a:
        return None
    return a, b


def _mid_lonlat(feats, i):
    """(lon, lat) near the middle of feature i, or None."""
    span = _way_span(feats, i)
    if span is None:
        return None
    a, b = span
    ll = np.asarray(feats.lonlat[a:b], np.float64)
    if len(ll) < 1:
        return None
    m = ll[(len(ll) - 1) // 2]
    return float(m[0]), float(m[1])


def _hits_asphalt(ll):
    """True when every vertex sits on the asphalt side of the transitions.

    Midpoint-only matching paved whole village→woods tracks whose centre was still
    east of the pins, so forced asphalt sat on top of the dirt west of them
    (user 2026-11-25). All-vertices keeps forest legs unpaved; a tip that only
    clips the village edge never forces the rest.
    """
    if ll is None or len(ll) < 1:
        return False
    for lo, la in ll:
        if not in_asphalt_zone(float(lo), float(la)):
            return False
    return True


def _hits_dirt(ll):
    """True when most of the way sits on the Cotarelo dirt side of the transitions.

    Majority (not all-vertices): the Cotarelo ring (OSM 83198046) tips touch the
    asphalt zone at Espadanal / Firmistáns 47, but the body is woods track and
    must stay dirt — photo-surface and stale paved facts otherwise keep it asphalt
    (user 2026-11-25).
    """
    if ll is None or len(ll) < 1:
        return False
    west = 0
    for lo, la in ll:
        lo, la = float(lo), float(la)
        if la < FIRMISTANS_LAT0 or la > FIRMISTANS_LAT1:
            return False
        if lo < FIRMISTANS_LON0 or lo > FIRMISTANS_LON1:
            return False
        if in_dirt_corridor(lo, la):
            west += 1
    return west * 2 >= len(ll)


def _cls_of(feats, i):
    cls_a = feats.attrs.get("class")
    if cls_a is None or i >= len(cls_a):
        return ""
    return str(cls_a[i]).lower()


def _way_ll(feats, i):
    """(ll ndarray, cls) for feature i, or (None, None)."""
    if not ON or feats is None:
        return None, None
    span = _way_span(feats, i)
    if span is None:
        return None, None
    a, b = span
    ll = np.asarray(feats.lonlat[a:b], np.float64).reshape(-1, 2)
    if len(ll) < 1:
        return None, None
    return ll, _cls_of(feats, i)


def matching_site(feats, i):
    """Site dict that covers feature i for asphalt force, or None.

    Dirt-corridor force is handled by surface_override / patch_specs directly
    (same site id, surface \"dirt\").
    """
    ll, cls = _way_ll(feats, i)
    if ll is None:
        return None
    for site in SITES:
        allowed = site.get("classes")
        if allowed and cls and cls not in allowed:
            continue
        if site["id"] == "firmistans":
            if _hits_asphalt(ll):
                return site
            continue
        la0, lo0, la1, lo1 = site["bbox"]
        lon, lat = ll[:, 0], ll[:, 1]
        if bool(np.any((lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1))):
            return site
    return None


def surface_override(feats, i):
    """Mapped surface string to force, or None to keep the map / photo value."""
    ll, cls = _way_ll(feats, i)
    if ll is None:
        return None
    for site in SITES:
        allowed = site.get("classes")
        if allowed and cls and cls not in allowed:
            continue
        if site["id"] == "firmistans":
            if _hits_asphalt(ll):
                return "asphalt"
            if _hits_dirt(ll):
                return "dirt"
            return None
        la0, lo0, la1, lo1 = site["bbox"]
        lon, lat = ll[:, 0], ll[:, 1]
        if bool(np.any((lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1))):
            return site["surface"]
    return None


def patch_specs(feats, specs):
    """Return specs with Firmistáns dirt/gravel forced to paved asphalt (village)
    and Cotarelo-ring paved forced back to dirt (west of the transition pins).

    Runs on every road_specs read so a revisit-cache entry made before the override
    still draws the right surface.
    """
    if not ON or not specs:
        return specs
    out = list(specs)
    changed = False
    for i, sp in enumerate(out):
        if sp is None:
            continue
        forced = surface_override(feats, i)
        if forced == "asphalt":
            if sp.kind == "paved" and (sp.surf or "asphalt") == "asphalt":
                continue
            out[i] = sp._replace(kind="paved", surf="asphalt")
            changed = True
        elif forced == "dirt":
            if sp.kind == "dirt" and (sp.surf or "dirt") == "dirt":
                continue
            out[i] = sp._replace(kind="dirt", surf="dirt")
            changed = True
    return out if changed else specs
