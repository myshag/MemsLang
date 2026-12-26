"""GDSII export, read back with a minimal reader of its own."""
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from soidlc import compile_file, compile_source, gds             # noqa: E402
from soidlc import geometry as G                                 # noqa: E402
from soidlc.elaborate import ElabError                           # noqa: E402

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def read(path):
    """(cell name, units, {layer: [ring, ...]}) of a flat one-cell file."""
    with open(path, "rb") as f:
        data = f.read()
    pos, cell, units, layer, out = 0, None, None, None, {}
    kinds = []
    while pos < len(data):
        n, kind, _ = struct.unpack(">HBB", data[pos:pos + 4])
        body = data[pos + 4:pos + n]
        kinds.append(kind)
        if kind == 0x06:
            cell = body.rstrip(b"\0").decode()
        elif kind == 0x03:
            units = tuple((v & ((1 << 56) - 1)) / (1 << 56) * 16.0 ** ((v >> 56) - 64)
                          for v in struct.unpack(">2Q", body))
        elif kind == 0x0D:
            layer = struct.unpack(">h", body)[0]
        elif kind == 0x10:
            v = struct.unpack(f">{len(body) // 4}i", body)
            out.setdefault(layer, []).append(list(zip(v[::2], v[1::2])))
        pos += n
    assert kinds[0] == 0x00 and kinds[-1] == 0x04 and pos == len(data)
    return cell, units, out


def area(rings):
    return sum(abs(G.signed_area(r[:-1])) for r in rings) * 1e-6      # um^2


class TestBoundaries(unittest.TestCase):
    def same_area(self, poly, tol=1e-9):
        rings = gds.boundaries(poly)
        got = sum(abs(G.signed_area(r)) for r in rings) * 1e-6
        self.assertAlmostEqual(got / poly.area(), 1.0, delta=tol)
        for r in rings:
            self.assertLess(len(r), gds.MAX_POINTS)
        return rings

    def test_simple_polygon_is_kept_whole(self):
        self.assertEqual(len(self.same_area(G.rect(300, 4))), 1)

    def test_holes_are_cut_out(self):
        holes = [list(reversed(G.rect(5, 5, x, y).exterior))
                 for x in (-20, 0, 20) for y in (-20, 7, 20)]
        self.same_area(G.Polygon(G.rect(80, 80).exterior, holes))

    def test_ring(self):
        self.same_area(G.annulus(200, 20, 64), 1e-5)

    def test_too_many_points_for_one_boundary(self):
        self.assertGreater(len(self.same_area(G.circle(150, 400), 1e-5)), 1)

    def test_abutting_on_half_a_nanometre(self):
        a, b = 0.0005, 0.0005 - 1e-17
        self.assertEqual(gds._snap(a), gds._snap(b))


class TestExport(unittest.TestCase):
    def compile(self, src):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return compile_source(src, out_prefix=os.path.join(d.name, "x"))

    def source(self, name="comb_resonator"):
        with open(os.path.join(EX, name + ".soidl")) as f:
            return f.read()

    def test_file_holds_the_drawn_layers(self):
        with tempfile.TemporaryDirectory() as d:
            art = compile_file(os.path.join(EX, "pressure_sensor.soidl"),
                               out_prefix=os.path.join(d, "x"))
            cell, units, layers = read(art.files["gds"])
        self.assertEqual(cell, "pressure_sensor")
        self.assertAlmostEqual(units[0], 1e-3)              # 1 nm in um
        self.assertAlmostEqual(units[1] * 1e9, 1.0)         # 1 nm in m
        for m in art.elab.process.masks:
            want = sum(s.polygon.area() for s in art.result.shapes
                       if s.layer == m.shapes)
            self.assertGreater(want, 0)
            self.assertAlmostEqual(area(layers[m.gds]), want, places=3)
        self.assertEqual({m.name: m.gds for m in art.elab.process.masks},
                         {"SOID": 1, "TRENCH": 2, "PADMETAL": 3})

    def test_layer_numbers_from_the_source(self):
        src = self.source().replace("etch(DEVICE, through)",
                                    "etch(DEVICE, through, gds = 2)")
        art = self.compile(src)
        self.assertEqual([(m.name, m.gds) for m in art.elab.process.masks],
                         [("SOID", 2), ("TRENCH", 1), ("PADMETAL", 3)])
        self.assertEqual(list(read(art.files["gds"])[2]), [2])
        self.assertTrue(any("gds    layer 2/0 = SOID" in r for r in art.report))

    def test_bad_mask_options(self):
        for old, new, word in (
                ("etch(DEVICE, through)", "etch(DEVICE, gds = 1.5)", "whole number"),
                ("etch(DEVICE, through)", "etch(DEVICE, gsd = 5)", "'gds'"),
                ("deposit(METAL)", "deposit(METAL, thru)", "unknown option"),
                ("deposit(METAL)", "deposit(DEVICE)", "both draw DEVICE")):
            with self.assertRaises(ElabError) as cm:
                compile_source(self.source().replace(old, new))
            self.assertIn(word, str(cm.exception))
        twice = self.source().replace("DEVICE, through)", "DEVICE, gds = 7)") \
                    .replace("deposit(METAL)", "deposit(METAL, gds = 7)")
        with self.assertRaises(ElabError) as cm:
            compile_source(twice)
        self.assertIn("already used by SOID", str(cm.exception))

    def test_shapes_without_a_mask_are_reported(self):
        src = self.source("pressure_sensor")
        line = next(l for l in src.splitlines() if "deposit(METAL)" in l)
        art = self.compile(src.replace(line, ""))
        self.assertTrue(any("draws METAL" in w for w in art.warnings))

    def test_etched_geometry_is_refused(self):
        art = compile_source(self.source("accelerometer"))
        art.process.ctx.etch_bias = 0.1
        etched = art.elab.elaborate_device()
        with self.assertRaises(ValueError):
            gds.write_gds(etched, art.process, os.devnull, "x")

    def test_the_mask_of_a_process_with_a_recipe_is_as_drawn(self):
        src = self.source()
        with_recipe = src.replace("  rules {", "  recipe SOID { cd_bias = "
                                  "0.2 um }\n  rules {", 1)
        no_solve = [l for l in with_recipe.splitlines()
                    if not l.strip().startswith(("solve", "require"))]
        plain = [l for l in no_solve if "cd_bias" not in l]
        a, b = (self.compile("\n".join(x)) for x in (no_solve, plain))
        self.assertLess(a.result.model["f0"].value, b.result.model["f0"].value)
        with open(a.files["gds"], "rb") as fa, open(b.files["gds"], "rb") as fb:
            self.assertEqual(fa.read(), fb.read())

    def test_same_source_same_file(self):
        a, b = (self.compile(self.source()).files["gds"] for _ in range(2))
        with open(a, "rb") as fa, open(b, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


if __name__ == "__main__":
    unittest.main()
