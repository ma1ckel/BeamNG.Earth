"""Site-specific road surface overrides (map tags lag the ground truth).

Firmistáns, Ames (Bugallido): village tracks were rebuilt with asphalt / concrete
in 2021–2022 (POS+ 2020) but many OSM ways are still highway=track without
surface=asphalt — BeamNG.Earth then draws dirt strips. Force paved inside the
village bbox.

Applied both in _map_surface_value (facts) and as a post-pass on road_specs so
stale disk facts still render asphalt. BNE_SITE_ROADS=off: none.
"""
import os

import numpy as np

ON = os.environ.get("BNE_SITE_ROADS", "on") != "off"

# Firmistáns village + access roads (covers the dirt-looking asphalt branch).
# la0, lo0, la1, lo1 — generous so long access tracks whose mid-point sits outside
# the hamlet still pave when any vertex is inside.
FIRMISTANS = {
    "id": "firmistans",
    "bbox": (42.8250, -8.6215, 42.8292, -8.6155),
    "surface": "asphalt",
    # Every drivable class that OSM still tags as track/unpaved in the hamlet.
    "classes": ("track", "service", "unclassified", "residential", "path",
                "living_street", "unknown", "tertiary", "secondary"),
}

SITES = (FIRMISTANS,)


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


def _hits_bbox(ll, bbox):
    """True when any vertex of lonlat (n,2) lies inside (la0, lo0, la1, lo1)."""
    la0, lo0, la1, lo1 = bbox
    lon = ll[:, 0]
    lat = ll[:, 1]
    return bool(np.any((lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)))


def _cls_of(feats, i):
    cls_a = feats.attrs.get("class")
    if cls_a is None or i >= len(cls_a):
        return ""
    return str(cls_a[i]).lower()


def matching_site(feats, i):
    """Site dict that covers feature i, or None."""
    if not ON or feats is None:
        return None
    span = _way_span(feats, i)
    if span is None:
        return None
    a, b = span
    ll = np.asarray(feats.lonlat[a:b], np.float64).reshape(-1, 2)
    if len(ll) < 1:
        return None
    cls = _cls_of(feats, i)
    for site in SITES:
        allowed = site.get("classes")
        if allowed and cls and cls not in allowed:
            continue
        if _hits_bbox(ll, site["bbox"]):
            return site
    return None


def surface_override(feats, i):
    """Mapped surface string to force, or None to keep the map / photo value."""
    site = matching_site(feats, i)
    return None if site is None else site["surface"]


def patch_specs(feats, specs):
    """Return specs with Firmistáns (etc.) dirt/gravel forced to paved asphalt.

    Runs on every road_specs read so a revisit-cache entry made before the override
    still draws asphalt in the hamlet.
    """
    if not ON or not specs:
        return specs
    out = list(specs)
    changed = False
    for i, sp in enumerate(out):
        if sp is None or sp.kind == "paved":
            continue
        if matching_site(feats, i) is None:
            continue
        out[i] = sp._replace(kind="paved", surf="asphalt")
        changed = True
    return out if changed else specs
