"""Site-specific perimeter fences (site_fences.py): Firmistáns parcel 09."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fences
import geodesy
import site_buildings
import site_fences


class FirmistansFenceTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(42.82690, -8.61880, 0.0)
        self.elev = lambda la, lo: np.full(np.shape(la), 42.0)

    def _box_around_site(self, pad_m=30.0):
        site = site_fences.FIRMISTANS_09
        pts = [p for line in site["polylines"] for p in line]
        lon = np.array([p[0] for p in pts], np.float64)
        lat = np.array([p[1] for p in pts], np.float64)
        e, n, _ = self.frame.geodetic_to_enu(lat, lon, np.zeros(len(lat)))
        return (float(e.min()) - pad_m, float(n.min()) - pad_m,
                float(e.max()) + pad_m, float(n.max()) + pad_m)

    def test_wood_panels_follow_the_cadastral_outline(self):
        got = site_fences.rows_for_site(site_fences.FIRMISTANS_09, self.frame,
                                        self._box_around_site(), self.elev)
        self.assertGreater(len(got), 50)
        self.assertLess(len(got), 140)
        woods = [r for r in got if r[0] == "fr_fence_wood"]
        gates = [r for r in got if r[0] == "fr_gate_wood"]
        self.assertEqual(len(woods) + len(gates), len(got))
        self.assertEqual(len(gates), 1)
        self.assertAlmostEqual(gates[0][6], 1.5, places=2)

    def test_porton_south_aligns_with_garage_south(self):
        self.assertAlmostEqual(site_fences.FIRMISTANS_09["veh_south_m"],
                               site_buildings.FIRMISTANS_GARAGE_SOUTH_S_M, places=2)
        self.assertAlmostEqual(
            site_fences.FIRMISTANS_09["veh_south_m"] - site_fences.FIRMISTANS_09["veh_north_m"],
            site_fences._VEH_M, places=2)

    def test_pedestrian_gate_sits_in_the_door_gap(self):
        box = self._box_around_site()
        got = site_fences.rows_for_site(site_fences.FIRMISTANS_09, self.frame, box, self.elev)
        gates = [r for r in got if r[0] == "fr_gate_wood"]
        self.assertEqual(len(gates), 1)
        lon, lat = site_fences._along_frontage(site_fences.FIRMISTANS_09["ped_gate_s_m"])
        e, n, _ = self.frame.geodetic_to_enu(lat, lon, 0.0)
        self.assertAlmostEqual(gates[0][1], e, places=1)
        self.assertAlmostEqual(gates[0][2], n, places=1)
        # Fence panels stay clear of the leaf centre; only the gate fills the opening.
        woods = np.array([[r[1], r[2]] for r in got if r[0] == "fr_fence_wood"], np.float64)
        d = np.hypot(woods[:, 0] - e, woods[:, 1] - n)
        self.assertTrue((d >= 0.4).all())

    def test_vehicle_gap_stays_open(self):
        box = self._box_around_site()
        got = site_fences.rows_for_site(site_fences.FIRMISTANS_09, self.frame, box, self.elev)
        xy = np.array([[r[1], r[2]] for r in got], np.float64)
        lon, lat = site_fences._along_frontage(
            0.5 * (site_fences.FIRMISTANS_09["veh_north_m"] + site_fences.FIRMISTANS_09["veh_south_m"]))
        e, n, _ = self.frame.geodetic_to_enu(lat, lon, 0.0)
        d = np.hypot(xy[:, 0] - e, xy[:, 1] - n)
        self.assertTrue((d >= 1.8).all(), msg="portón still has a panel within 1.8 m of mid")

    def test_nw_corner_has_fence_before_the_door(self):
        box = self._box_around_site()
        got = site_fences.rows_for_site(site_fences.FIRMISTANS_09, self.frame, box, self.elev)
        xy = np.array([[r[1], r[2]] for r in got], np.float64)
        lon, lat = site_fences._along_frontage(site_fences._CORNER_M * 0.5)
        e, n, _ = self.frame.geodetic_to_enu(lat, lon, 0.0)
        d = np.hypot(xy[:, 0] - e, xy[:, 1] - n)
        self.assertLess(float(d.min()), 1.6)

    def test_far_tile_draws_nothing(self):
        e, n, _ = self.frame.geodetic_to_enu(42.82690, -8.61880, 0.0)
        box = (e + 800.0, n - 50.0, e + 900.0, n + 50.0)
        self.assertEqual(site_fences.rows_for_site(site_fences.FIRMISTANS_09, self.frame, box, self.elev), [])

    def test_off_switch(self):
        prev = site_fences.ON
        try:
            site_fences.ON = False
            self.assertEqual(site_fences.rows(self.frame, self._box_around_site(), self.elev), [])
        finally:
            site_fences.ON = prev

    def test_spacing_matches_target_height(self):
        spacing = site_fences._site_spacing("wood", 1.5)
        self.assertAlmostEqual(spacing, fences.PANEL_M * (1.5 / fences.FR_HEIGHTS["wood"]), places=6)


class FirmistansEntradaFenceTest(unittest.TestCase):
    """East-verge muro on the Firmistáns entrance road (tall south, low north)."""

    def setUp(self):
        self.frame = geodesy.EnuFrame(42.82870, -8.61800, 0.0)
        self.elev = lambda la, lo: np.full(np.shape(la), 55.0)

    def _box_for(self, site, pad_m=40.0):
        pts = [p for line in site["polylines"] for p in line]
        lon = np.array([p[0] for p in pts], np.float64)
        lat = np.array([p[1] for p in pts], np.float64)
        e, n, _ = self.frame.geodetic_to_enu(lat, lon, np.zeros(len(lat)))
        return (float(e.min()) - pad_m, float(n.min()) - pad_m,
                float(e.max()) + pad_m, float(n.max()) + pad_m)

    def test_entrada_alto_is_tall_gl_block(self):
        site = site_fences.FIRMISTANS_ENTRADA_ALTO
        got = site_fences.rows_for_site(site, self.frame, self._box_for(site), self.elev)
        self.assertGreaterEqual(len(got), 15)
        self.assertTrue(all(r[0] == "fr_fence_gl_block" for r in got))
        # Short jog segments scale a bit lower; the run as a whole is the tall muro.
        self.assertGreater(float(np.median([r[6] for r in got])), 1.5)

    def test_entrada_bajo_is_low_gl_block(self):
        site = site_fences.FIRMISTANS_ENTRADA_BAJO
        got = site_fences.rows_for_site(site, self.frame, self._box_for(site), self.elev)
        self.assertGreaterEqual(len(got), 8)
        self.assertTrue(all(r[0] == "fr_fence_gl_block" for r in got))
        self.assertLess(float(np.median([r[6] for r in got])), 0.7)

    def test_entrada_bajo_stops_before_the_junction(self):
        # Last vertex must stay south of residential 238172943 / track join.
        pts = [p for line in site_fences.FIRMISTANS_ENTRADA_BAJO["polylines"] for p in line]
        self.assertLess(max(p[1] for p in pts), 42.82910)

    def test_panels_on_a_carriageway_are_culled(self):
        site = site_fences.FIRMISTANS_ENTRADA_BAJO
        box = self._box_for(site)
        free = site_fences.rows_for_site(site, self.frame, box, self.elev, roads=None)
        self.assertGreater(len(free), 0)
        # Fake a road whose centreline is the fence itself — every panel is on it.
        pts = site_fences._line_enu(self.frame, site["polylines"][0])
        centreline = np.column_stack((pts, np.full(len(pts), 55.0)))

        class _Spec:
            width = 8.0

        roads = [("cross", _Spec(), centreline, None)]
        culled = site_fences.rows_for_site(site, self.frame, box, self.elev, roads=roads)
        self.assertEqual(culled, [])

    def test_rows_includes_entrada_in_site_list(self):
        ids = {s["id"] for s in site_fences.SITES}
        self.assertIn("firmistans_entrada_alto", ids)
        self.assertIn("firmistans_entrada_bajo", ids)
        self.assertNotIn("firmistans_entrada", ids)

    def test_old_plaza_porton_wall_removed(self):
        """Legacy portón site is empty; the muro lives as firmistans_31_wall."""
        ids = {s["id"] for s in site_fences.SITES}
        self.assertNotIn("firmistans_porton", ids)
        self.assertIn("firmistans_31_wall", ids)
        self.assertEqual(site_fences.FIRMISTANS_PORTON["polylines"], ())

    def test_firmistans_31_street_wall(self):
        """Straight gl_block muro on the user segment (same recipe as the guardrail)."""
        site = site_fences.FIRMISTANS_31_WALL
        self.assertEqual(len(site["polylines"]), 1)
        self.assertIs(site.get("cull_roads"), False)
        a = site["polylines"][0][0]
        b = site["polylines"][0][-1]
        self.assertEqual(a, (-8.617441, 42.829358))
        self.assertEqual(b, (-8.617395, 42.829455))
        frame = geodesy.EnuFrame(42.829358, -8.617441, 0.0)
        e1, n1, _ = frame.geodetic_to_enu(42.829358, -8.617441, 0.0)
        e2, n2, _ = frame.geodetic_to_enu(42.829455, -8.617395, 0.0)
        ab = np.array([e2 - e1, n2 - n1], np.float64)
        L = float(np.hypot(*ab)) or 1.0
        u = ab / L
        box = (float(min(e1, e2)) - 20.0, float(min(n1, n2)) - 20.0,
               float(max(e1, e2)) + 20.0, float(max(n1, n2)) + 20.0)
        got = site_fences.rows_for_site(site, frame, box, self.elev)
        self.assertGreaterEqual(len(got), 4)
        self.assertTrue(all(r[0] == "fr_fence_gl_block" for r in got))
        xy = np.array([[r[1], r[2]] for r in got], np.float64)
        rel = xy - np.array([e1, n1])
        along = rel @ u
        across = rel[:, 0] * u[1] - rel[:, 1] * u[0]
        self.assertTrue((along > -1.0).all() and (along < L + 1.0).all())
        self.assertTrue((np.abs(across) < 1.0).all())
        self.assertGreater(L, 10.0)
        self.assertLess(L, 15.0)
        # Survives a fake carriageway over the segment.
        roads = [(0, type("S", (), {"width": 8.0})(),
                  np.array([[e1, n1, 0.0], [e2, n2, 0.0]], np.float64))]
        kept = site_fences.rows_for_site(site, frame, box, self.elev, roads=roads)
        self.assertEqual(len(kept), len(got))


if __name__ == "__main__":
    unittest.main()
