"""Site-specific AI navgraph cuts (site_traffic.py): Firmistáns DP-0205 spur."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geodesy
import navgraph
import site_guardrails
import site_traffic
from test_roads import features, flat, rules


class FirmistansTrafficCutTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(42.829761, -8.617101, 0.0)

    def test_cut_matches_guardrail_polyline(self):
        self.assertEqual(site_traffic.FIRMISTANS_DP0205_CUT["polylines"],
                         site_guardrails.FIRMISTANS_DP0205["polylines"])
        a, b = site_traffic.FIRMISTANS_DP0205_CUT["polylines"][0]
        self.assertEqual(a, (-8.617101, 42.829761))
        self.assertEqual(b, (-8.616931, 42.829645))

    def _t_junction_feats(self):
        """Main road split at J + spur from S through the cut to J."""
        e0, n0, _ = self.frame.geodetic_to_enu(42.829761, -8.617101, 0.0)
        e1, n1, _ = self.frame.geodetic_to_enu(42.829645, -8.616931, 0.0)
        mid = 0.5 * np.array([e0 + e1, n0 + n1])
        along = np.array([e1 - e0, n1 - n0], np.float64)
        along /= float(np.hypot(*along)) or 1.0
        perp = np.array([-along[1], along[0]])
        # Junction on the DP-0205 side of the rail; spur crosses the cut to reach it.
        junc = mid + 8.0 * perp
        west = junc - 40.0 * along
        east = junc + 40.0 * along
        south = mid - 30.0 * perp
        lines = [
            [(float(west[0]), float(west[1])), (float(junc[0]), float(junc[1]))],
            [(float(junc[0]), float(junc[1])), (float(east[0]), float(east[1]))],
            [(float(south[0]), float(south[1])), (float(junc[0]), float(junc[1]))],
        ]
        con = [(0, "W", 0.0, 0.0), (0, "J", 1.0, 1.0),
               (1, "J", 0.0, 0.0), (1, "E", 1.0, 1.0),
               (2, "S", 0.0, 0.0), (2, "J", 1.0, 1.0)]
        f = features(lines, ["tertiary", "tertiary", "residential"])
        a0 = int(f.coord_off[f.ring_off[f.part_off[0]]])
        for i, p in enumerate([west, junc, junc, east, south, junc]):
            la, lo, _ = self.frame.enu_to_geodetic(float(p[0]), float(p[1]), 0.0)
            f.lonlat[a0 + i] = (float(lo), float(la))
        f.rules["connectors"] = rules(con)
        return f, (float(mid[0]), float(mid[1]))

    def test_drops_spur_edge_across_the_cut(self):
        """T-junction: spur edge through the rail is dropped; main road stays."""
        f, centre = self._t_junction_feats()
        g = navgraph.build(self.frame, [f], flat, centre, window=200.0)
        spur_links = [e for e in g["edges"] if "cS" in e[:2]]
        self.assertEqual(spur_links, [], msg=f"spur still linked: {spur_links}")
        main_links = [e for e in g["edges"] if "cW" in e[:2] or "cE" in e[:2]]
        self.assertTrue(main_links, "main road must stay connected")

    def test_off_switch_keeps_the_spur(self):
        f, centre = self._t_junction_feats()
        with mock.patch.object(site_traffic, "ON", False):
            g = navgraph.build(self.frame, [f], flat, centre, window=200.0)
        self.assertTrue(any("cS" in e[:2] for e in g["edges"]))

    def test_cut_edges_direct(self):
        """Unit: cut_edges drops a pending edge that crosses the rail."""
        e0, n0, _ = self.frame.geodetic_to_enu(42.829761, -8.617101, 0.0)
        e1, n1, _ = self.frame.geodetic_to_enu(42.829645, -8.616931, 0.0)
        mid = 0.5 * np.array([e0 + e1, n0 + n1])
        along = np.array([e1 - e0, n1 - n0], np.float64)
        along /= float(np.hypot(*along)) or 1.0
        perp = np.array([-along[1], along[0]])
        a = mid - 10.0 * perp
        b = mid + 10.0 * perp
        pending = {"a": (float(a[0]), float(a[1])), "b": (float(b[0]), float(b[1])),
                   "c": (float(mid[0] + 30 * along[0]), float(mid[1] + 30 * along[1])),
                   "d": (float(mid[0] + 50 * along[0]), float(mid[1] + 50 * along[1]))}
        edges = [["a", "b", 0, 1, 1, 10.0, 1.0, 3.0],
                 ["c", "d", 0, 1, 1, 10.0, 1.0, 3.0]]
        kept = site_traffic.cut_edges(self.frame, pending, edges, float(mid[0]), float(mid[1]), 200.0)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0][:2], ["c", "d"])

    def test_quiet_access_lowers_drivability_and_clears_parking(self):
        site = site_traffic.FIRMISTANS_QUIET
        self.assertLessEqual(site["max_drivability"], 0.5)
        self.assertTrue(site["no_parking"])
        # Mid-corridor point inside the quiet bbox.
        la = 0.5 * (site["bbox"][0] + site["bbox"][2])
        lo = 0.5 * (site["bbox"][1] + site["bbox"][3])
        frame = geodesy.EnuFrame(la, lo, 0.0)
        e, n, _ = frame.geodetic_to_enu(la, lo, 0.0)
        pending = {"a": (float(e) - 5.0, float(n)), "b": (float(e) + 5.0, float(n)),
                   "c": (float(e) + 500.0, float(n) + 500.0), "d": (float(e) + 520.0, float(n) + 520.0)}
        edges = [["a", "b", 0, 1, 1, 10.0, 0.8, 3.0],   # residential in quiet box
                 ["c", "d", 0, 1, 1, 10.0, 0.9, 3.0]]  # far away / tertiary-like
        site_traffic.lower_drivability(frame, pending, edges, float(e), float(n), 200.0)
        self.assertAlmostEqual(edges[0][6], 0.30, places=2)
        self.assertAlmostEqual(edges[1][6], 0.90, places=2)
        spots = [[float(e), float(n), 0.0, 0.0],
                 [float(e) + 800.0, float(n) + 800.0, 0.0, 0.0]]
        kept = site_traffic.filter_parking(frame, spots)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0][:2], spots[1][:2])


if __name__ == "__main__":
    unittest.main()
