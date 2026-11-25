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
        # East of the transition pins (43B corridor).
        feats = _feats(-8.6185, 42.8269, "track")
        self.assertEqual(site_roads.surface_override(feats, 0), "asphalt")

    def test_west_of_transitions_stays_dirt(self):
        """User pins: asphalt ends; Cotarelo / forest west is force-dirtied."""
        for lon, lat in (
            (-8.6205, 42.826071),   # west of Firmistáns 47
            (-8.6202, 42.828827),   # west of 58A
            (-8.6203, 42.829966),   # west of 59
            (-8.6200, 42.833148),   # west of 25 / Espadanal
        ):
            with self.subTest(lon=lon, lat=lat):
                self.assertEqual(site_roads.surface_override(_feats(lon, lat, "track"), 0), "dirt")
                self.assertFalse(site_roads.in_asphalt_zone(lon, lat))
                self.assertTrue(site_roads.in_dirt_corridor(lon, lat))

    def test_east_of_transitions_is_asphalt(self):
        for lat, lon in site_roads.FIRMISTANS_ASPHALT_WEST:
            # A few metres east of each pin (higher lon).
            east = lon + 0.00015
            with self.subTest(lon=east, lat=lat):
                self.assertTrue(site_roads.in_asphalt_zone(east, lat))
                self.assertEqual(site_roads.surface_override(_feats(east, lat, "track"), 0), "asphalt")

    def test_forest_track_clipping_village_not_paved(self):
        # Tip inside old bbox west fringe, midpoint deep in the woods → dirt.
        ll = np.array([
            [-8.620000, 42.826071],  # transition tip
            [-8.622000, 42.826000],
            [-8.624000, 42.825900],  # midpoint ~ forest
        ], np.float64)
        feats = SimpleNamespace(
            lonlat=ll,
            coord_off=np.array([0, 3], np.int64),
            ring_off=np.array([0, 1], np.int64),
            part_off=np.array([0, 1], np.int64),
            attrs={"class": np.array(["track"])},
            ids=np.array(["w2"]),
        )
        self.assertIsNone(site_roads.surface_override(feats, 0))

    def test_straddling_track_not_paved_over_dirt(self):
        """Village→woods way: midpoint still east of the pin must not pave the dirt leg."""
        pin_lon = -8.620000
        ll = np.array([
            [pin_lon + 0.0010, 42.826071],  # village (east)
            [pin_lon + 0.0003, 42.826071],  # midpoint still east → old bug paved all
            [pin_lon - 0.0015, 42.826071],  # dirt west of user pin
        ], np.float64)
        feats = SimpleNamespace(
            lonlat=ll,
            coord_off=np.array([0, 3], np.int64),
            ring_off=np.array([0, 1], np.int64),
            part_off=np.array([0, 1], np.int64),
            attrs={"class": np.array(["track"])},
            ids=np.array(["w3"]),
        )
        self.assertTrue(site_roads.in_asphalt_zone(ll[1, 0], ll[1, 1]))
        # One dirt vertex of three → not majority dirt, not all-asphalt → leave map/photo.
        self.assertIsNone(site_roads.surface_override(feats, 0))

    def test_cotarelo_ring_forced_dirt(self):
        """OSM track 83198046: tips touch asphalt zone, body through Cotarelo stays dirt."""
        ll = np.array([
            [-8.619872, 42.826099],  # south tip in asphalt zone (near 47)
            [-8.621950, 42.827787],  # Cotarelo mid
            [-8.621165, 42.829440],
            [-8.620582, 42.830529],
            [-8.619347, 42.833166],  # north tip near Espadanal / DP-0205
        ], np.float64)
        feats = SimpleNamespace(
            lonlat=ll,
            coord_off=np.array([0, 5], np.int64),
            ring_off=np.array([0, 1], np.int64),
            part_off=np.array([0, 1], np.int64),
            attrs={"class": np.array(["track"])},
            ids=np.array(["83198046"]),
        )
        self.assertEqual(site_roads.surface_override(feats, 0), "dirt")
        Spec = __import__("roads").Spec
        paved = Spec(width=3.5, kind="paved", urban=False, cls="track", oneway=False)
        out = site_roads.patch_specs(feats, [paved])
        self.assertEqual(out[0].kind, "dirt")
        self.assertEqual(out[0].surf, "dirt")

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

    def test_asphalt_west_lon_interpolates(self):
        lo = site_roads.asphalt_west_lon(42.828827)
        self.assertAlmostEqual(lo, -8.619574, places=5)


if __name__ == "__main__":
    unittest.main()
