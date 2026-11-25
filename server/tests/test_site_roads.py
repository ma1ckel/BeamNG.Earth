"""Firmistáns / site road surface overrides."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import site_roads


def _feats(lon, lat, cls="track", n=3):
    """Minimal Features-like object with one mid-point way at (lon, lat)."""
    lon = float(lon)
    lat = float(lat)
    ll = np.array([[lon - 0.00008, lat], [lon, lat], [lon + 0.00008, lat]], np.float64)[:n]
    return SimpleNamespace(
        lonlat=ll,
        coord_off=np.array([0, len(ll)], np.int64),
        ring_off=np.array([0, 1], np.int64),
        part_off=np.array([0, 1], np.int64),
        attrs={"class": np.array([cls])},
        ids=np.array(["w1"]),
    )


class SiteRoadsTest(unittest.TestCase):
    def test_firmistans_track_forced_asphalt(self):
        feats = _feats(-8.6185, 42.8269, "track")
        self.assertEqual(site_roads.surface_override(feats, 0), "asphalt")

    def test_long_way_hits_when_any_vertex_inside(self):
        # Mid-point outside the old tight bbox idea; first vertex inside Firmistáns.
        ll = np.array([
            [-8.6185, 42.8269],   # inside
            [-8.6300, 42.8200],   # outside
            [-8.6400, 42.8100],
        ], np.float64)
        feats = SimpleNamespace(
            lonlat=ll,
            coord_off=np.array([0, 3], np.int64),
            ring_off=np.array([0, 1], np.int64),
            part_off=np.array([0, 1], np.int64),
            attrs={"class": np.array(["track"])},
            ids=np.array(["w2"]),
        )
        self.assertEqual(site_roads.surface_override(feats, 0), "asphalt")

    def test_outside_bbox_untouched(self):
        feats = _feats(-8.55, 42.90, "track")
        self.assertIsNone(site_roads.surface_override(feats, 0))

    def test_wrong_class_skipped(self):
        feats = _feats(-8.6185, 42.8269, "motorway")
        self.assertIsNone(site_roads.surface_override(feats, 0))

    def test_off_switch(self):
        feats = _feats(-8.6185, 42.8269, "track")
        with patch.object(site_roads, "ON", False):
            self.assertIsNone(site_roads.surface_override(feats, 0))

    def test_patch_specs_forces_paved_on_dirt(self):
        feats = _feats(-8.6185, 42.8269, "track")
        Spec = __import__("roads").Spec
        dirt = Spec(width=3.5, kind="dirt", urban=False, cls="track", oneway=False)
        paved = Spec(width=5.5, kind="paved", urban=True, cls="residential", oneway=False)
        out = site_roads.patch_specs(feats, [dirt, paved])
        self.assertEqual(out[0].kind, "paved")
        self.assertEqual(out[0].surf, "asphalt")
        self.assertIs(out[1], paved)


if __name__ == "__main__":
    unittest.main()
