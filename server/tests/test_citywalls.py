"""Historic city walls (citywalls.py): OSM barrier=city_wall / historic=citywalls as tall stone curtains,
cut at roads; field stone walls stay in fences.stone_walls; 3dmr suppression drops procedural runs under a model."""
import json
import os
import sys
import unittest
from collections import namedtuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import buildings  # noqa: E402
import citywalls  # noqa: E402
import fences  # noqa: E402
import geodesy  # noqa: E402
import mapgeom  # noqa: E402
import roadmesh  # noqa: E402
from test_wallsolid import edge_counts  # noqa: E402

Spec = namedtuple("Spec", "width")
GROUND = 5.0


class CityWallTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(43.012, -7.558, 0.0)   # (Lugo)

    def line(self, tags, xy, cls="city_wall", fid="cw-1", level=None, height=None, kind=mapgeom.LINE):
        xy = np.asarray(xy, np.float64)
        lat, lon, _ = self.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
        attrs = {"subtype": np.array(["barrier"]), "class": np.array([cls]),
                 "tags": np.array([json.dumps(tags)])}
        if level is not None:
            attrs["level"] = np.array([level], np.float64)
        if height is not None:
            attrs["height"] = np.array([height], np.float64)
        return mapgeom.Features(
            layer="infrastructure", ids=np.array([fid]), kind=np.array([kind], np.uint8),
            part_off=np.array([0, 1], np.int64), ring_off=np.array([0, 1], np.int64),
            coord_off=np.array([0, len(xy)], np.int64), lonlat=np.column_stack((lon, lat)), attrs=attrs)

    def walls(self, feats, box=(0.0, 0.0, 100.0, 100.0), roads=(), suppress=()):
        return citywalls.walls(self.frame, lambda key: feats, box,
                               lambda la, lo: np.full(np.shape(la), GROUND), roads=roads, suppress=suppress)

    def test_detects_city_wall_tags(self):
        self.assertTrue(citywalls.is_city_wall({"barrier": "city_wall"}))
        self.assertTrue(citywalls.is_city_wall({"historic": "citywalls"}))
        self.assertTrue(citywalls.is_city_wall({"barrier": "wall", "wall": "castle_wall"}))
        self.assertFalse(citywalls.is_city_wall({"barrier": "wall", "wall": "dry_stone"}))
        self.assertFalse(citywalls.is_city_wall({"barrier": "fence"}))

    def test_dims_use_mapped_height_and_thickness(self):
        # Lugo OSM height=12 is the top of 8–12 m; render the ~10 m average curtain
        h, t = citywalls.dims({"barrier": "city_wall", "height": "12", "wall:thickness": "4.2"})
        self.assertEqual((h, t), (citywalls.H_DEFAULT, 4.2))
        h, t = citywalls.dims({"barrier": "city_wall"})
        self.assertEqual((h, t), (citywalls.H_DEFAULT, citywalls.THICK_DEFAULT))
        # short mapped curtains stay as tagged; implausible falls back
        h, _ = citywalls.dims({"barrier": "city_wall", "height": "6"})
        self.assertEqual(h, 6.0)
        h, _ = citywalls.dims({"barrier": "city_wall", "height": "80"})
        self.assertEqual(h, citywalls.H_DEFAULT)

    def test_a_city_wall_stands_tall_along_its_line(self):
        got = self.walls(self.line({"barrier": "city_wall", "height": "12", "wall:thickness": "4.2"},
                                   [[10.0, 50.0], [90.0, 50.0]]))
        self.assertEqual(len(got), 1)
        w = got[0]
        self.assertTrue(np.allclose(w["top"], GROUND + citywalls.H_DEFAULT, atol=0.01))
        self.assertTrue(np.allclose(w["thick"], 4.2, atol=0.01))
        self.assertTrue(w["parapet"] and w.get("city_wall"))
        mid = w["base"] - w["toward"] * (4.2 / 2)
        self.assertTrue(np.allclose(mid[:, 1], 50.0, atol=1e-6))

    def test_field_stone_walls_are_not_city_walls(self):
        f = self.line({"barrier": "wall", "wall": "dry_stone"}, [[10.0, 50.0], [90.0, 50.0]], cls="wall")
        self.assertEqual(self.walls(f), [])
        self.assertEqual(len(fences.stone_walls(self.frame, lambda key: f, (0.0, 0.0, 100.0, 100.0),
                                                lambda la, lo: np.full(np.shape(la), GROUND))), 1)

    def test_a_road_through_the_wall_cuts_a_porta(self):
        road = ("road-1", Spec(6.0), np.array([[50.0, 0.0, GROUND], [50.0, 100.0, GROUND]]), None)
        got = self.walls(self.line({"barrier": "city_wall", "height": "12"}, [[10.0, 50.0], [90.0, 50.0]]),
                         roads=[road])
        self.assertEqual(len(got), 2)
        gap = 3.0 + citywalls.ROAD_GAP_M
        for w in got:
            self.assertTrue((np.abs(w["base"][:, 0] - 50.0) >= gap - 1e-6).all())

    def test_a_road_alongside_does_not_open_the_curtain(self):
        # complete city walls (Lugo) are ringed by parallel streets — proximity must not chew holes
        along = ("ring-1", Spec(8.0), np.array([[10.0, 53.0, GROUND], [90.0, 53.0, GROUND]]), None)
        got = self.walls(self.line({"barrier": "city_wall", "height": "12"}, [[10.0, 50.0], [90.0, 50.0]]),
                         roads=[along])
        self.assertEqual(len(got), 1)
        mid = got[0]["base"] - got[0]["toward"] * (got[0]["thick"][:, None] / 2)
        self.assertGreaterEqual(float(np.hypot(*(mid[-1] - mid[0]))), 70.0)

    def test_a_narrow_pedestrian_porta_still_gets_an_arch(self):
        # Porta de Santiago ~3.8 m: wall opens and the gate mesh must span it (roadmesh used to skip span<4)
        g = {
            "a": np.array([48.1, 50.0]), "b": np.array([51.9, 50.0]),
            "toward": np.array([0.0, 1.0]), "toward_a": np.array([0.0, 1.0]), "toward_b": np.array([0.0, 1.0]),
            "thick": 4.2, "top": GROUND + citywalls.H_DEFAULT, "foot": GROUND - 0.3,
            "clear_h": citywalls.porta_clear_h(3.8, citywalls.H_DEFAULT),
        }
        self.assertLess(float(np.hypot(*(g["b"] - g["a"]))), 4.0)
        self.assertAlmostEqual(g["clear_h"], 0.5 * citywalls.H_DEFAULT)
        P, T, UV, M = [], [], [], []
        nv = roadmesh._city_gates([g], (0.0, 0.0, 0.0), P, T, UV, M, 0)
        self.assertGreater(nv, 0)
        P = np.concatenate(P)
        mid = 0.5 * (g["a"] + g["b"])
        z_soffit = g["foot"] + g["clear_h"]
        # soffit sits on the wall faces (±thick/2), not on the centreline
        at_arch = (np.abs(P[:, 0] - mid[0]) < 1.0) & (np.abs(P[:, 2] - z_soffit) < 0.5)
        self.assertTrue(at_arch.any(), "narrow porta has soffit stone over the opening")

    def test_porta_clear_h_narrow_vs_wide(self):
        # on a 10 m curtain: gap < 5 m → half-height; gap >= 5 m → ⅚ (wide carriageway)
        self.assertAlmostEqual(citywalls.porta_clear_h(3.8, 10.0), 5.0)   # Santiago
        self.assertAlmostEqual(citywalls.porta_clear_h(4.0, 10.0), 5.0)
        self.assertAlmostEqual(citywalls.porta_clear_h(11.0, 10.0), 10.0 * 5.0 / 6.0)  # Odoario
        self.assertAlmostEqual(citywalls.porta_clear_h(12.0, 10.0), 10.0 * 5.0 / 6.0)
        self.assertGreaterEqual(citywalls.porta_clear_h(3.0, 6.0), citywalls.PORTA_CLEAR_H)

    def test_known_porta_aguirre_matches_survey(self):
        # Obispo Aguirre: real 10 m wide × 8.15 m to keystone (Turismo de Galicia)
        lat, lon = 43.00855, -7.55676
        frame = geodesy.EnuFrame(lat, lon)
        known = citywalls._known_porta_at(frame, (0.0, 0.0))
        self.assertIsNotNone(known)
        self.assertAlmostEqual(known[0], 10.0)
        self.assertAlmostEqual(known[1], 8.15)

    def test_known_porta_san_pedro_pin_is_in_the_notch(self):
        # Turismo 43°00′36.9″N 7°33′11.9″W — must not use the old 43.0125 pin (tower slit)
        lat, lon = 43.01025, -7.553306
        frame = geodesy.EnuFrame(lat, lon)
        known = citywalls._known_porta_at(frame, (0.0, 0.0))
        self.assertIsNotNone(known)
        self.assertAlmostEqual(known[0], 3.70)
        self.assertAlmostEqual(known[1], 4.85)

    def test_bastion_bay_centre_moves_off_the_tower_nose(self):
        # two outward cubos with a recessed bay between; pin on the left cubo, road through the bay (San Pedro).
        # pad points pull the ring centroid inside (below) so +y is outward — a short curtain alone would not.
        pad = np.array([[10.0, -80.0 + 0.1 * i] for i in range(5)], np.float64)
        curtain = np.array([[0.0, 0.0], [2.0, 1.5], [4.0, 2.0], [6.0, 1.5], [8.0, 0.2],
                            [10.0, 0.0], [12.0, 0.2], [14.0, 1.5], [16.0, 2.0], [18.0, 1.5], [20.0, 0.0]],
                           np.float64)
        xy = np.vstack([pad, curtain])
        tip = len(pad) + 2          # left cubo nose in the curtain
        Spec = __import__("collections").namedtuple("Spec", "width")
        road = ("r", Spec(4.0), np.array([[10.0, -5.0, 0.0], [10.0, 5.0, 0.0]]), None)
        mid = citywalls._bastion_bay_centre(xy, tip, roads=[road], min_bay_m=2.0)
        self.assertGreater(mid, tip)                 # off the left cubo nose toward the bay
        self.assertLess(mid, len(pad) + 8)           # before the right cubo nose
        g = {
            "a": np.array([-5.0, 0.0]), "b": np.array([5.0, 0.0]),
            "toward": np.array([0.0, 1.0]), "toward_a": np.array([0.0, 1.0]), "toward_b": np.array([0.0, 1.0]),
            "thick": 4.2, "top": GROUND + 10.0, "foot": GROUND - 0.3, "clear_h": 8.15,
        }
        P, T, UV, M = [], [], [], []
        nv = roadmesh._city_gates([g], (0.0, 0.0, 0.0), P, T, UV, M, 0)
        self.assertGreater(nv, 0)
        P = np.concatenate(P)
        # abutments = clear + 2 quoins → opening recovers the surveyed 10 m
        gap = 10.0 + 2.0 * citywalls.PORTA_PILLAR_M
        self.assertAlmostEqual(citywalls.porta_opening_w(gap), 10.0, places=2)

    def test_a_road_gap_records_an_arched_porta(self):
        # curtain along x, road across at x=50: two runs and one porta spanning the gap (Odoario-sized)
        road = ("road-1", Spec(8.0), np.array([[50.0, 0.0, GROUND], [50.0, 100.0, GROUND]]), None)
        portas = []
        got = citywalls.walls(self.frame, lambda key: self.line(
            {"barrier": "city_wall", "height": "12", "wall:thickness": "4.2"}, [[10.0, 50.0], [90.0, 50.0]]),
            (0.0, 0.0, 100.0, 100.0), lambda la, lo: np.full(np.shape(la), GROUND),
            roads=[road], portas_out=portas)
        self.assertEqual(len(got), 2)
        self.assertEqual(len(portas), 1)
        g = portas[0]
        gap = float(np.hypot(*(g["b"] - g["a"])))
        self.assertTrue(citywalls.PORTA_GAP_M[0] <= gap <= citywalls.PORTA_GAP_M[1])
        wall_h = float(g["top"] - g["foot"])
        self.assertAlmostEqual(g["clear_h"], citywalls.porta_clear_h(gap, wall_h))
        self.assertIn("toward_a", g)
        self.assertIn("toward_b", g)
        mesh = roadmesh.tunnel([], (0.0, 0.0, 0.0), walls=got, gates=portas)
        self.assertIsNotNone(mesh)
        P, T = np.asarray(mesh[0], np.float64), np.asarray(mesh[1])
        self.assertGreater(len(P), 20)
        self.assertGreater(len(T), 20)
        # opening under the arch: no stone near the road centre at driving height
        mid = 0.5 * (g["a"] + g["b"])
        z_drive = GROUND + 2.0
        near = np.hypot(P[:, 0] - mid[0], P[:, 1] - mid[1]) < 1.5
        at_drive = near & (np.abs(P[:, 2] - (z_drive - 0.0)) < 0.6)
        self.assertFalse(at_drive.any(), "carriageway under the porta stays open")

    def test_sharp_corners_split_the_curtain(self):
        # a right-angle cheek (Porta Nova): one polyline becomes two runs so the thick offset does not fold over
        got = self.walls(self.line({"barrier": "city_wall", "height": "12", "wall:thickness": "4.2"},
                                   [[10.0, 50.0], [40.0, 50.0], [40.0, 80.0]]))
        self.assertGreaterEqual(len(got), 2)

    def test_osmm_layer_minus_one_is_kept(self):
        # Lugo's relation carries layer=-1 for map draw order, not a buried wall
        got = self.walls(self.line({"barrier": "city_wall", "height": "12"}, [[10.0, 50.0], [90.0, 50.0]],
                                   level=-1.0))
        self.assertEqual(len(got), 1)

    def test_suppress_under_a_3dmr_model(self):
        got = self.walls(self.line({"barrier": "city_wall", "height": "12"}, [[10.0, 50.0], [90.0, 50.0]]),
                         suppress=[("lugo", 50.0, 50.0, 20.0)])
        self.assertEqual(len(got), 2)
        for w in got:
            self.assertTrue((np.hypot(w["base"][:, 0] - 50.0, w["base"][:, 1] - 50.0) >= 20.0 - 1e-6).all())

    def test_off_switch(self):
        old = citywalls.ON
        citywalls.ON = False
        try:
            self.assertEqual(self.walls(self.line({"barrier": "city_wall"}, [[10.0, 50.0], [90.0, 50.0]])), [])
        finally:
            citywalls.ON = old

    def test_the_mesh_is_a_closed_stone_solid(self):
        got = self.walls(self.line({"barrier": "city_wall", "height": "10"},
                                   [[10.0, 50.0], [40.0, 60.0], [90.0, 40.0]]))
        mesh = roadmesh.tunnel([], (0.0, 0.0, 0.0), walls=got)
        P, T = np.asarray(mesh[0], np.float64), np.asarray(mesh[1])
        self.assertEqual([e for e, n in edge_counts(P, T).items() if n != 2], [], "open edges")
        # stone face (2) and coping (3) on a thick curtain; field walls are face-only
        self.assertTrue(set(np.asarray(mesh[4]).tolist()) <= {2, 3}, "stone materials")

    def test_building_city_wall_spec_is_stone_without_windows(self):
        ring = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 4.0], [0.0, 4.0], [0.0, 0.0]])
        sp = buildings.plan(ring, {"city_wall": True, "height": 12.0,
                                   "tags": {"barrier": "city_wall", "height": "12"}})
        self.assertEqual(sp.cls, "city_wall")
        self.assertEqual(sp.height, 12.0)
        self.assertFalse(sp.windows)
        self.assertIn("bne_bld_stone", sp.facade)


if __name__ == "__main__":
    unittest.main()
