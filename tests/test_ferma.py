"""Ferma device-deck emitter tests (pure Python; no Ferma binary needed).

The live solve is validated separately on a machine with the Ferma binaries
(comb resonator mode 1 ~31 kHz, matching the plane-stress solver within a
couple of %); here we check the emitted deck is well-formed.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soidlc.parser import parse                            # noqa: E402
from soidlc.elaborate import Elaborator                    # noqa: E402
from soidlc import ferma_emit, ferma_fem                   # noqa: E402

_EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "examples", "comb_resonator.soidl")


def _island():
    with open(_EX) as f:
        elab = Elaborator(parse(f.read()))
    elab.elaborate_device(None)
    return elab, ferma_fem.moving_island(elab)


class TestEmit(unittest.TestCase):
    def setUp(self):
        self.elab, self.ss = _island()
        self.deck = ferma_emit.device_modal_deck(self.ss, self.elab.process,
                                                 modes=3, base_um=20,
                                                 refine_um=4)

    def test_deck_structure(self):
        d = self.deck
        for token in ("use structural", "material si = elastic(E:",
                      "part device = body(shape:", "support fix = fixed(on:",
                      "analysis tune = modal(modes: 3)"):
            self.assertIn(token, d, token)
        self.assertNotIn("modal = modal", d)         # 'modal' name is reserved

    def test_material_from_process(self):
        dev = self.elab.process.device()
        self.assertIn("E: %s GPa" % ferma_emit._num(dev.E / 1e9), self.deck)
        self.assertIn("rho: %s kg/m^3" % ferma_emit._num(dev.rho), self.deck)

    def test_rectangles_are_boxes(self):
        # the comb resonator is all axis-aligned rectangles -> box(), no extrude
        self.assertIn("box(min:", self.deck)
        self.assertNotIn("extrude(", self.deck)

    def test_fingers_dropped_by_default(self):
        n_dev = sum(1 for s in self.ss if s.layer == "DEVICE")
        n_kept = sum(1 for s in self.ss
                     if s.layer == "DEVICE" and "finger" not in s.label)
        self.assertEqual(self.deck.count("solid p"), n_kept)
        self.assertLess(n_kept, n_dev)               # fingers were there

    def test_anchored_shapes_are_fixed(self):
        # the support line fixes exactly the anchored solids' bottom faces
        kept = [s for s in self.ss if s.layer == "DEVICE"
                and "finger" not in s.label]
        n_anchored = sum(1 for s in kept if s.mech == "anchored")
        fix_line = [l for l in self.deck.splitlines()
                    if l.startswith("support fix")][0]
        self.assertEqual(fix_line.count(".zmin"), n_anchored)
        self.assertGreater(n_anchored, 0)

    def test_lump_fingers_grows_backbones(self):
        import re

        def footprint(deck):
            a = 0.0
            for m in re.finditer(r"size: \[([-.\d]+) um, ([-.\d]+) um", deck):
                a += float(m.group(1)) * float(m.group(2))
            return a
        drop = ferma_emit.device_modal_deck(self.ss, self.elab.process,
                                            lump_fingers=False)
        lump = ferma_emit.device_modal_deck(self.ss, self.elab.process,
                                            lump_fingers=True)
        # same solids (fingers never re-added as solids), but backbones grew to
        # carry the finger mass -> larger total box footprint
        self.assertEqual(lump.count("solid p"), drop.count("solid p"))
        self.assertGreater(footprint(lump), footprint(drop) * 1.01)

    def test_general_polygon_uses_extrude(self):
        # a rotated/odd polygon should fall back to extrude(polygon(...))
        from soidlc import geometry as G
        tri = G.Polygon([(0, 0), (10, 0), (0, 8)])
        self.assertFalse(ferma_emit._is_axis_rect(tri))
        s = ferma_emit._solid("t", tri, 25.0)
        self.assertIn("extrude(profile: polygon(points:", s)


class TestDriver(unittest.TestCase):
    def test_unavailable_ferma_raises(self):
        elab, ss = _island()
        fem = ferma_fem.FermaFEM(ferma="/nonexistent/ferma")
        self.assertFalse(fem.available())
        with self.assertRaises(RuntimeError):
            fem.modal(ss, elab.process)

    def test_analyze_skips_without_binary(self):
        # the --fem-engine ferma step warns and is skipped, never crashes
        elab, _ = _island()

        class _Art:
            report = []
            warnings = []
            model = {}
        art = _Art()
        ferma_fem.analyze(elab, art,
                          ferma=ferma_fem.FermaFEM(ferma="/nonexistent/ferma"))
        self.assertTrue(any("ferma" in w.lower() for w in art.warnings))
        self.assertEqual(art.report, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
