"""Mistakes the compiler must refuse: each used to compile without a word."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from soidlc import compile_source, drc                          # noqa: E402
from soidlc import geometry as G                                # noqa: E402
from soidlc.elaborate import ElabError                          # noqa: E402
from soidlc.units import DIMLESS, LENGTH, Quantity              # noqa: E402

EX = os.path.join(os.path.dirname(__file__), "..", "examples")
with open(os.path.join(EX, "comb_resonator.soidl")) as _f:
    COMB = _f.read()
# the same device without the solver: fast, and nothing moves under the test
FIXED = COMB.replace("solve S.L", "// solve").replace("solve D1.N", "// solve") \
            .replace("require stroke_max", "// require")


def edit(old, new, src=FIXED):
    assert src.count(old) >= 1, old
    return src.replace(old, new, 1)


def add(line, src=FIXED):
    return edit("  net DRIVE", f"  {line}\n  net DRIVE", src)


def line_of(src, text):
    return src[:src.index(text)].count("\n") + 1


class Base(unittest.TestCase):
    def refused(self, src, *words):
        """The source does not mean anything: no geometry is built."""
        with self.assertRaises(ElabError) as cm:
            compile_source(src)
        for w in words:
            self.assertIn(w, str(cm.exception))
        return str(cm.exception)

    def violated(self, src, *words):
        """The device is built, but breaks a rule it states."""
        art = compile_source(src)
        text = "\n".join(art.errors)
        for w in words:
            self.assertIn(w, text)
        return art


class TestNames(Base):
    def test_the_reference_is_clean(self):
        art = compile_source(FIXED)
        self.assertEqual((art.errors, art.warnings), ([], []))

    def test_misspelt_component_parameter(self):
        src = edit("n_beams = 2", "n_beems = 2")
        msg = self.refused(src, "no parameter 'n_beems'",
                           "did you mean 'n_beams'?")
        self.assertIn(f"line {line_of(src, 'n_beems')}: ", msg)

    def test_misspelt_primitive_parameter(self):
        self.refused(add("inst A = anchor(w = 9 um, hh = 9 um) at (0, 0);"),
                     "no parameter 'hh'", "needs 'h'")

    def test_every_mistake_is_reported_at_once(self):
        src = add("require f_rez(M) >= 1 kHz;\n  constraint blabla(M);")
        msg = self.refused(src, "unknown function f_rez()", "'f_res'",
                           "unknown constraint blabla()")
        self.assertEqual(len(msg.splitlines()), 2)

    def test_unknown_function_in_check(self):
        self.refused(add("check f_rez(M) >= 1 kHz;"), "f_rez()")

    def test_undefined_names(self):
        self.refused(add("require stroke_max(V_driv) >= 1 um;"),
                     "undefined name 'V_driv'", "'V_drive'")
        self.refused(add("require f_res(Q) >= 1 kHz;"), "instance names")
        self.refused(add("param a = b;"), "undefined name 'b'")

    def test_unknown_component_and_bad_word(self):
        self.refused(add("inst X = plat(9 um, 9 um) at (0, 0);"), "'plate'")
        self.refused(add("inst X = beam(9 um, 9 um, dir = z) at (0, 0);"),
                     "dir is one of x, y")

    def test_references(self):
        self.refused(edit("rotor -> M.left", "rotor -> M.lft"), "not a side")
        self.refused(edit("rotor -> M.left", "rotr -> M.left"), "no port 'rotr'")
        self.refused(edit("corners(M)", "corners(W)"), "no instance 'W'")
        self.refused(edit("= D1.stator", "= D9.stator"), "no instance 'D9'")
        self.refused(edit("= D1.stator", "= D1.statr"), "no port 'statr'")

    def test_duplicates(self):
        self.refused(add("inst M = anchor(9 um, 9 um) at (0, 0);"),
                     "'M' is declared twice")
        self.refused(add("param V_drive = 5 V;"), "declared twice")

    def test_process_section(self):
        self.refused(edit("rho = 2330", "roh = 2330"), "'rho'")
        self.refused(edit("aspect_ratio_max", "aspect_ratio"),
                     "'aspect_ratio_max'")
        self.refused(edit("etch(BOX", "etch(BX"), "layer of the stack")
        self.refused(edit("process.DEVICE.thickness", "process.DEVCE.thickness"),
                     "no layer 'DEVCE'")

    def test_solve_target(self):
        self.refused(add("solve S.Len such that f_res(M, S) == 20 kHz;"),
                     "no parameter 'Len'")
        self.refused(add("solve M.W such that f_res(M, S) == 20 kHz;"),
                     "M is a primitive")

    def test_misplaced_statement(self):
        self.refused(edit("  mech port rotor;",
                          "  mech port rotor;\n  constraint anchored(rotor);"),
                     "belongs in a device")

    def test_imported_file_is_named(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "mine.soidl"), "w") as f:
                f.write("component c(L = 9 um) {\n"
                        "  geometry { beam(LL, 4 um) at (0, 0); }\n}\n")
            src = add("inst X = c() at (0, 0);") + '\nimport "mine.soidl";\n'
            with self.assertRaises(ElabError) as cm:
                compile_source(src, base_dir=d)
        self.assertIn("mine.soidl:2: undefined name 'LL'", str(cm.exception))


class TestDimensions(Base):
    def test_component_argument(self):
        self.refused(edit("w = 4 um, n", "w = 4 kHz, n"),
                     "guided_beam(): w must be a length, got 4000 [freq]")
        self.refused(edit("w = 4 um, n", "w = 4, n"), "4 without a unit")

    def test_primitive_argument_and_position(self):
        self.refused(edit("plate(300 um,", "plate(300,"), "plate(): W")
        self.refused(edit("300 um) at (0, 0)", "300 um) at (5, 0)"),
                     "the x coordinate must be a length")

    def test_voltage_given_as_frequency(self):
        src = COMB.replace("V_drive   = 30 V", "V_drive   = 30 kHz")
        self.violated(src, "stroke_max() takes a voltage as argument 1",
                      "the spec cannot be evaluated")

    def test_comparison(self):
        self.violated(add("require f_res(M, S) >= 5 um;"),
                      "cannot compare freq with length")
        self.refused(add("check f_res(M, S) >= 5 um;"), "freq with length")

    def test_arithmetic(self):
        src = add("param a = 1 um + 1 V;")
        msg = self.refused(src, "cannot add length + voltage",
                           "`1 um + 1 V`")
        self.assertIn(f"line {line_of(src, 'param a')}: ", msg)

    def test_layer_and_rule(self):
        self.refused(edit("E = 169 GPa", "E = 169 um"), "E must be a pressure")
        self.refused(edit("hole_size      = 5 um", "hole_size = 5"),
                     "release.hole_size must be a length")


class TestStatements(Base):
    def test_constraint_contradicting_geometry(self):
        self.violated(add("constraint released(D1.stator);"),
                      "D1.stator is anchored, not released")
        self.violated(add("constraint anchored(M);"),
                      "M is released, not anchored")

    def test_failed_check_is_an_error_and_warn_a_warning(self):
        self.violated(add("check f_res(M, S) >= 1 MHz;"), "check failed")
        art = compile_source(add('check f_res(M, S) >= 1 MHz warn "slow";'))
        self.assertEqual(art.errors, [])
        self.assertTrue(any("slow" in w for w in art.warnings), art.warnings)

    def test_check_within_and_report(self):
        ok = compile_source(add("check f_res(M, S) == 29 kHz within 5%;"))
        self.assertEqual(ok.errors, [])
        self.violated(add("check f_res(M, S) == 20 kHz within 5%;"),
                      "check failed")
        art = compile_source(add("check area() report;"))
        self.assertEqual(art.errors, [])
        self.assertTrue(any("check  area():" in r for r in art.report))

    def test_component_check(self):
        art = self.violated(edit("w = 4 um, n", "w = 1.5 um, n"),
                            "flexures.soidl:", "guided_beam: w >= 2 um")
        self.assertEqual(len([e for e in art.errors if "w >= 2" in e]), 1)

    def test_requirement_that_cannot_be_evaluated(self):
        self.violated(add("require pull_in() <= 40 V;"), "cannot be evaluated")

    def test_unreachable_solve_target(self):
        self.violated(add("solve S.L such that f_res(M, S) == 9 MHz within 1%;"),
                      "no value found")

    def test_derived_value_is_usable(self):
        art = compile_source(edit("derive F = 0.5 * dCdx;",
                                  "derive F = 0.5 * dCdx;\n  check F > 0;"))
        self.assertEqual(art.errors, [])
        self.assertFalse(any("dCdx)" in r for r in art.report), art.report)

    def test_density_comes_from_the_process(self):
        a = compile_source(FIXED).model["m"].value
        b = compile_source(edit("rho = 2330", "rho = 4660")).model["m"].value
        self.assertAlmostEqual(b / a, 2.0, places=6)


def dev(poly, owner="a"):
    return G.Shape("DEVICE", poly, "s", "released", owner)


class TestDesignRules(Base):
    AR = {"aspect_ratio_max": Quantity(20.0, DIMLESS)}      # 25 um -> 1.25 um
    FOOT = {"footing_margin": Quantity(1e-6, LENGTH)}       # -> 2 um

    def errs(self, polys, rules):
        return drc.check([dev(p) for p in polys], 25.0, rules)[0]

    def test_gap_in_a_device(self):
        # the comb's gap, 2 um at an aspect ratio of 12.5, closed to 50
        self.violated(edit("g = 2 um", "g = 0.5 um"), "aspect_ratio_max = 20",
                      "narrowest is 0.5 um", "aspect ratio 50")

    def test_gap_limit(self):
        for g, bad in ((1.2, True), (1.25, False), (3.0, False)):
            pair = [G.rect(10, 50), G.rect(10, 50, 10 + g, 0)]
            self.assertEqual(bool(self.errs(pair, self.AR)), bad, g)

    def test_filled_gap_is_not_a_gap(self):
        pair = [G.rect(10, 50), G.rect(10, 50, 11, 0)]
        self.assertTrue(self.errs(pair, self.AR))
        self.assertEqual(self.errs(pair + [G.rect(8, 60, 5.5, 0)], self.AR), [])

    def test_abutting_and_diagonal_shapes(self):
        self.assertEqual(self.errs(
            [G.rect(10, 50), G.rect(10, 50, 10, 0)], self.AR), [])
        self.assertEqual(self.errs(
            [G.rect(10, 10), G.rect(10, 10, 10.5, 10.5)], self.AR), [])

    def test_gap_inside_one_polygon(self):
        slot = G.Polygon(G.rect(40, 40).exterior,
                         [list(reversed(G.rect(1, 20).exterior))])
        self.assertTrue(self.errs([slot], self.AR))
        fold = G.wire([(0, 0), (0, 50), (4, 50), (4, 0)], 3.2)   # 0.8 um slit
        self.assertTrue(self.errs([fold], self.AR))
        slanted = [G.rect(60, 5).rotated(30),
                   G.rect(60, 5, 0, 6).rotated(30)]
        self.assertTrue(self.errs(slanted, self.AR))

    def test_width(self):
        self.assertTrue(self.errs([G.rect(1.5, 50)], self.FOOT))
        self.assertEqual(self.errs([G.rect(2.0, 50)], self.FOOT), [])
        # a thin strip lying on a plate is not thin silicon
        self.assertEqual(self.errs(
            [G.rect(1.5, 50), G.rect(80, 80)], self.FOOT), [])
        self.assertEqual(self.errs(
            [G.rect(1.5, 50), G.rect(1.5, 50, 1.5, 0)], self.FOOT), [])

    def test_undercut_detaches_a_small_anchor(self):
        src = add("inst A = anchor(3 um, 9 um) at (0, 400 um);")
        self.violated(src, "release.undercut = 1.5 um", "(A)")


if __name__ == "__main__":
    unittest.main()
