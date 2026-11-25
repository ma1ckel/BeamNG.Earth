"""Site-specific guardrails (site_guardrails.py): Firmistáns DP-0205 mouth."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import geodesy
import guardrails
import site_guardrails


class FirmistansDp0205GuardrailTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(42.829761, -8.617101, 0.0)
        self.elev = lambda la, lo: np.full(np.shape(la), 140.0)

    def _box_for(self, site, pad_m=40.0):
        pts = [p for line in site["polylines"] for p in line]
        lon = np.array([p[0] for p in pts], np.float64)
        lat = np.array([p[1] for p in pts], np.float64)
        e, n, _ = self.frame.geodetic_to_enu(lat, lon, np.zeros(len(lat)))
        return (float(e.min()) - pad_m, float(n.min()) - pad_m,
                float(e.max()) + pad_m, float(n.max()) + pad_m)

    def test_straight_line_across_spur_mouth(self):
        site = site_guardrails.FIRMISTANS_DP0205
        self.assertEqual(len(site["polylines"]), 1)
        self.assertIs(site.get("cull_roads"), False)
        a = site["polylines"][0][0]
        b = site["polylines"][0][-1]
        self.assertEqual(a, (-8.617101, 42.829761))
        self.assertEqual(b, (-8.616931, 42.829645))
        got = site_guardrails.rows_for_site(site, self.frame, self._box_for(site), self.elev)
        # ~19 m run → several Italy modules with start/end caps.
        self.assertGreaterEqual(len(got), 5)
        self.assertTrue(all(int(r[0]) in (0, 1, 2) for r in got))
        self.assertTrue(all(len(r) == 17 for r in got))
        self.assertTrue(all(abs(r[6] - guardrails.MODULE_HEIGHT_M) < 1e-9 for r in got))
        # Modules sit on the user segment (within a few metres of the chord).
        e1, n1, _ = self.frame.geodetic_to_enu(42.829761, -8.617101, 0.0)
        e2, n2, _ = self.frame.geodetic_to_enu(42.829645, -8.616931, 0.0)
        ab = np.array([e2 - e1, n2 - n1], np.float64)
        L = float(np.hypot(*ab)) or 1.0
        u = ab / L
        xy = np.array([[r[1], r[2]] for r in got], np.float64)
        rel = xy - np.array([e1, n1])
        along = rel @ u
        across = rel[:, 0] * u[1] - rel[:, 1] * u[0]
        self.assertTrue((along > -1.0).all() and (along < L + 1.0).all())
        self.assertTrue((np.abs(across) < 1.0).all())
        self.assertGreater(L, 15.0)
        self.assertLess(L, 25.0)

    def test_keeps_modules_across_spur_carriageway(self):
        """cull_roads=False: the rail must cross the spur asphalt, not vanish."""
        site = site_guardrails.FIRMISTANS_DP0205
        box = self._box_for(site)
        free = site_guardrails.rows_for_site(site, self.frame, box, self.elev, roads=())
        e1, n1, _ = self.frame.geodetic_to_enu(42.829761, -8.617101, 0.0)
        e2, n2, _ = self.frame.geodetic_to_enu(42.829645, -8.616931, 0.0)

        class Spec:
            width = 8.0

        # Spur-aligned carriageway under the user segment.
        spur = np.array([[e1, n1, 0.0], [e2, n2, 0.0]], np.float64)
        kept = site_guardrails.rows_for_site(
            site, self.frame, box, self.elev, roads=((1, Spec(), spur),))
        self.assertEqual(len(kept), len(free))
        self.assertGreaterEqual(len(kept), 5)

    def test_off_switch(self):
        prev = site_guardrails.ON
        try:
            site_guardrails.ON = False
            self.assertEqual(
                site_guardrails.rows(self.frame, self._box_for(site_guardrails.FIRMISTANS_DP0205),
                                     self.elev), [])
        finally:
            site_guardrails.ON = prev

    def test_far_tile_draws_nothing(self):
        e, n, _ = self.frame.geodetic_to_enu(42.829761, -8.617101, 0.0)
        box = (e + 800.0, n - 50.0, e + 900.0, n + 50.0)
        self.assertEqual(
            site_guardrails.rows_for_site(site_guardrails.FIRMISTANS_DP0205, self.frame, box, self.elev),
            [])


if __name__ == "__main__":
    unittest.main()
