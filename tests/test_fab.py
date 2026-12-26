"""As-fabricated model: the CD bias of the structural etch in the geometry and
the models, and the `recipe` of a process that sets it, with its tolerances."""
import math
import os
import re
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soidlc import compile_source, drc, etch, fab, plasma    # noqa: E402
from soidlc import geometry as G                             # noqa: E402
from soidlc.elaborate import ElabError, Elaborator           # noqa: E402
from soidlc.parser import parse                              # noqa: E402
from soidlc.primitives import PRIMITIVES, PrimitiveCtx       # noqa: E402
from soidlc.recipe_physics import zhang2023                  # noqa: E402

_EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "examples")


def _src(name="comb_resonator"):
    with open(os.path.join(_EX, name + ".soidl")) as f:
        return f.read()


def _with(recipe):
    """fabricated_resonator with another recipe body."""
    return re.sub(r"recipe SOID \{.*?\n  \}\n",
                  lambda _: "recipe SOID { %s }\n" % recipe,
                  _src("fabricated_resonator"), flags=re.S)


def _elab(bias=0.0, src=None):
    e = Elaborator(parse(src or _src()))
    e.process.ctx.etch_bias = bias
    return e, e.elaborate_device(None)


def _f0(res):
    return res.model["f0"].value


def _fluxes(**kw):
    """Zhang et al.'s recipe, their film: its plasma comes solved."""
    return zhang2023(plasma=plasma.FermaPlasma(
        ferma="/none", ferma_icp="/none", etch_reactor=plasma.ICP180_ETCH,
        passivation_reactor=plasma.ICP180_PASSIVATION),
        **kw).fluxes().growth_scaled(0.7)


class TestBiasMechanism(unittest.TestCase):
    def test_flexure_narrows_by_two_bias(self):
        def w(res):
            return min(min(x1 - x0, y1 - y0) for x0, y0, x1, y1 in (
                s.polygon.bbox() for s in res.shapes if "beam" in s.label))
        self.assertAlmostEqual(w(_elab(0.0)[1]) - w(_elab(0.25)[1]), 0.5, 6)

    def test_lumped_f0_drops_and_is_monotonic(self):
        f = [_f0(_elab(b)[1]) for b in (-0.1, 0.0, 0.05, 0.1, 0.2)]
        self.assertEqual(f, sorted(f, reverse=True))
        # 0.1 um/side on a 4 um flexure is several percent (k ~ w^3);
        # that the lumped k moved at all proves derive's etched(w) is live
        self.assertLess(f[3] / f[1], 0.95)

    def test_every_silicon_primitive_loses_area(self):
        # an anchor and a stop are blocks far wider than the bias; a trench,
        # pads and tracks are not the structural etch's
        args = {"beam": (100, 4), "plate": (100, 100)}
        for name in ("beam", "plate", "comb", "meander", "parallel_plate",
                     "chevron", "hot_arm", "ring", "disk"):
            area = [sum(s.polygon.area() for s in PRIMITIVES[name](
                args.get(name, ()), {}, PrimitiveCtx(etch_bias=b)))
                for b in (0.0, 0.2)]
            self.assertLess(area[1], area[0], name)

    def test_parallel_plate_gap_opens_by_two_bias(self):
        def gap(b):
            ss = PRIMITIVES["parallel_plate"]((), {"g": 3}, PrimitiveCtx(etch_bias=b))
            box = {s.label: s.polygon.bbox() for s in ss}
            # and the plates stay on their bars
            self.assertAlmostEqual(box["rotor_plate"][1],
                                   box["plate_rotor_bar"][3], 9)
            return box["stator_plate"][1] - box["rotor_plate"][3]
        self.assertAlmostEqual(gap(0.0), 3.0, 9)
        self.assertAlmostEqual(gap(0.2), 3.4, 9)

    def test_design_rules_look_at_the_drawing(self):
        # combs drawn at 2 um: too narrow for 25 / 12 even if etching opens them
        src = _src().replace("aspect_ratio_max = 20", "aspect_ratio_max = 12")
        e, _ = _elab(0.2, src)
        self.assertTrue(any("aspect_ratio_max" in x for x in e.errors))


class TestCalibrate(unittest.TestCase):
    def test_mean_width_resolves_less_than_a_cell(self):
        nx, nz, dx = 40, 30, 0.1
        for half in (0.52, 0.55, 0.58):            # walls inside a cell
            phi = [half - abs((i + 0.5) * dx - 2.0) if j < 25 else -1.0
                   for j in range(nz) for i in range(nx)]
            r = etch.EtchResult(phi, nx, nz, dx, nz, [(1.5, 2.5)], depths=[2.0])
            self.assertAlmostEqual(etch.mean_width(r), 2 * half, 9)

    def test_an_etch_that_stops_short_says_so(self):
        # the published 10 s passivation does not take a 2 um trench down
        b = fab.calibrate(_fluxes(cycles=20), trench_w=2.0, depth=10.0, dx=0.1)
        self.assertFalse(b.reached_box)
        self.assertLess(b.depth_um, 9.0)

    def test_shorter_passivation_loses_more_silicon(self):
        a, b = (fab.calibrate(_fluxes(cycles=15, t_pass=t), trench_w=3.0,
                              depth=5.0, dx=0.1).lateral_um for t in (6.0, 9.0))
        self.assertGreater(a, b)


class TestGaps(unittest.TestCase):
    """Which gap a wall was etched through decides its bias."""
    TABLE = ((3.0, 0.05), (10.0, 0.12), (50.0, 0.20))

    def test_table_is_linear_between_its_gaps_and_flat_beyond(self):
        ctx = PrimitiveCtx(bias_table=self.TABLE)
        for gap, want in ((1.0, 0.05), (3.0, 0.05), (6.5, 0.085),
                          (10.0, 0.12), (30.0, 0.16), (50.0, 0.20),
                          (math.inf, 0.20)):
            self.assertAlmostEqual(ctx.bias(gap), want, 12)
        self.assertAlmostEqual(ctx.gap(3.0), 3.1, 12)
        self.assertAlmostEqual(ctx.solid(4.0, 10.0), 3.76, 12)
        self.assertAlmostEqual(ctx.bias(), 0.20, 12)          # an open field
        ctx.facing = [(3.0, 30.0), (math.inf, 10.0)]
        self.assertAlmostEqual(ctx.bias(), (0.05 * 3 + 0.20) / 4, 12)
        ctx.as_drawn = True
        self.assertEqual((ctx.bias(), ctx.solid(4.0), ctx.etched),
                         (0.0, 4.0, False))

    def test_facing_gaps_of_a_layout(self):
        def shape(x0, x1, y0, y1, label, site, mech="released"):
            return G.Shape("DEVICE", G.rect_corner(x0, y0, x1 - x0, y1 - y0),
                           label, mech, site=site)
        # two beams 8 um apart between anchors; far to the right, nothing
        shapes = [shape(0, 4, 0, 100, "beam", 0),
                  shape(12, 16, 0, 100, "beam", 1),
                  shape(-20, 20, -20, 0, "anchor", 2, "anchored"),
                  shape(-20, 20, 100, 120, "anchor", 3, "anchored"),
                  shape(-23, -21, 0, 100, "wall", 4, "anchored")]
        got = drc.facing_gaps(shapes, ("beam",))
        self.assertEqual(sorted(got), [0, 1])
        for site, gaps in ((0, {8.0, 21.0}), (1, {8.0, math.inf})):
            self.assertEqual({round(g, 6) for g, _ in got[site]}, gaps)
            # both long sides count in full, the buried ends do not
            self.assertAlmostEqual(sum(l for _, l in got[site]), 200.0, 6)

    def test_beams_and_fingers_get_their_own_bias(self):
        src = _with("cd_bias(3 um) = 0.05 um; cd_bias(10 um) = 0.12 um; "
                    "cd_bias(50 um) = 0.20 um")
        art = compile_source(src)
        self.assertEqual(art.errors, [])

        def width(res, label):
            return {round(min(x1 - x0, y1 - y0), 3) for x0, y0, x1, y1 in (
                s.polygon.bbox() for s in res.shapes if s.label == label)}
        self.assertEqual(width(art.elab.drawn, "beam"), {5.0})
        self.assertEqual(width(art.result, "rotor_finger"), {4.0 - 2 * 0.05})
        # a pair's beams have 7 um between them and open field outside; the
        # short tie that joins them has open field on both sides
        tie, w = sorted(width(art.result, "beam"))
        self.assertAlmostEqual(tie, 5.0 - 2 * 0.20, 3)
        self.assertGreater((5.0 - w) / 2, 0.12)
        self.assertLess((5.0 - w) / 2, 0.20)
        # and the stiffness formula is about the same beam as the geometry
        k = [float(re.search(r"k\.x = (\S+)", r)[1]) for r in art.report
             if "guided_beam.k.x" in r]
        L = float(re.search(r"S\.L = (\S+) um", "\n".join(art.report))[1])
        self.assertAlmostEqual(
            k[0] / (2 * 169e9 * 15e-6 * (w / L) ** 3), 1.0, delta=2e-3)

    def test_one_bias_for_all_gaps_is_the_old_behaviour(self):
        art = compile_source(_with("cd_bias = 0.1 um"))
        for s, d in zip(art.result.shapes, art.elab.drawn.shapes):
            if s.label in ("beam", "rotor_finger"):
                a, b = (min(q[2] - q[0], q[3] - q[1]) for q in
                        (s.polygon.bbox(), d.polygon.bbox()))
                self.assertAlmostEqual(b - a, 0.2, 9)


class TestRecipe(unittest.TestCase):
    def test_measured_bias_and_its_range(self):
        art = compile_source(_with("cd_bias = 0.10 um within 0.03 um"))
        self.assertEqual(art.errors, [])
        s = art.elab.spread
        self.assertAlmostEqual(s.low[0][1], 0.07, 9)
        self.assertAlmostEqual(s.high[0][1], 0.13, 9)
        self.assertAlmostEqual(_f0(art.result), 20000, delta=200)
        at = [float(re.search(r"f = (\S+)", x)[1]) for x in art.report
              if "at a CD bias" in x]
        self.assertGreater(at[0], 20100)
        self.assertLess(at[1], 19900)
        # the model and the bias are the nominal ones again
        self.assertEqual(art.process.ctx.bias_table, s.nominal)
        # the drawn flexures are wider than the etched ones
        self.assertGreater(
            sum(x.polygon.area() for x in art.elab.drawn.shapes),
            sum(x.polygon.area() for x in art.result.shapes))

    def test_a_requirement_must_hold_over_the_range(self):
        art = compile_source(_with("cd_bias = 0.10 um within 40%").replace(
            ">= 17 kHz", ">= 19.7 kHz"))
        self.assertEqual(len(art.errors), 1, art.errors)
        self.assertIn(">= 19.7 kHz", art.errors[0])
        self.assertIn("at a CD bias of +0.140", art.errors[0])

    def test_bad_recipes(self):
        full = re.search(r"recipe SOID \{(.*?)\n  \}\n",
                         _src("fabricated_resonator"), re.S)[1]
        for body, word in (
                ("cd_bias = 0.1 V", "must be a length"),
                ("cd_bias = 0.1 um; cycles = 5", "missing reactor, coil"),
                ("cd_bias = 0.1 um; cd_bias(3 um) = 0.2 um", "given twice"),
                ("cd_bias(3 um) = 0.1 um; cd_bias = 0.2 um", "either for all"),
                ("cd_bias(3 um) = 0.1 um; cd_bias(3 um) = 0.2 um",
                 "given twice"),
                ("cd_bias(3 V) = 0.1 um", "gap must be a length"),
                ("cd_bias(0 um) = 0.1 um", "must be positive"),
                (full.replace("coil        =", "coil(3 um) ="),
                 "takes no argument"),
                ("cd_bias = 0.1 um; cd_bias = 0.2 um", "given twice"),
                ("cycels = 5", "'cycles'"),
                ("coil = 700 W", "missing reactor, cycles"),
                ("etch = 5 s", "etch is a step"),
                (full.replace("icp180", "icp18"), "one of bosch, icp180"),
                (full.replace("within 2%", "within 9 s"), "makes no sense"),
                (full.replace("within 2%", "within 1 W"), "must be a time"),
                (full.replace("cycles      = 50", "cycles = 0"), "positive"),
                (full.replace("flow = 100 sccm", "flow = 100 mTorr"),
                 "must be a gas flow")):
            with self.assertRaises(ElabError, msg=body) as cm:
                compile_source(_with(body))
            self.assertIn(word, str(cm.exception))
        with self.assertRaises(ElabError) as cm:
            compile_source(_src("fabricated_resonator").replace(
                "recipe SOID", "recipe PADMETAL"))
        self.assertIn("only the etch of DEVICE", str(cm.exception))
        with self.assertRaises(ElabError) as cm:
            compile_source(_src().replace("undercut       = 1.5 um",
                                          "undercut = 1.5 um within 5%"))
        self.assertIn("takes no `within`", str(cm.exception))

    def test_without_ferma_an_unsolved_plasma_is_an_error(self):
        none = plasma.FermaPlasma(ferma="/none", ferma_icp="/none",
                                  etch_reactor=plasma.ICP180_ETCH,
                                  passivation_reactor=plasma.ICP180_PASSIVATION)
        e = Elaborator(parse(_src("fabricated_resonator").replace("700 W",
                                                                  "650 W")))
        with self.assertRaises(ElabError) as cm:
            fab.apply(e, ferma=none)
        self.assertIn("ferma", str(cm.exception))
        self.assertIn("cd_bias", str(cm.exception))


class TestSpread(unittest.TestCase):
    """How the range is put together, with a stand-in for the etch: 0.1 um at
    8 s of passivation and a 3 um gap, 0.02 less per second more, 0.01 less
    per um of gap, 0.01 more on the coarse grid, 0.31 um of depth per cycle."""

    def spread(self, src):
        def run(values, ferma, depth, gap, dx):
            t = values["passivation.time"].value
            b = 0.1 - 0.02 * (t - 8.0) - 0.01 * (gap - 3.0)
            if dx > 3.0 / fab._FINE + 1e-9:
                b += 0.01
            d = min(depth, 0.31 * values["cycles"].value)
            self.widths.add(round(gap, 6))
            return fab.CDBias(b, 0.0, gap, gap + 2 * b, d, d >= depth)
        self.widths = set()
        e = Elaborator(parse(src))
        with mock.patch.object(fab, "_run_recipe", run):
            fab.apply(e)
        return e

    def source(self, measured=True):
        s = _src("fabricated_resonator").replace("within 2%", "within 0.5 s")
        return s if measured else re.sub(r"    cd_bias.*\n", "", s)

    def table(self, t):
        return [round(b, 6) for _, b in t]

    def test_tolerances_shift_the_measured_bias(self):
        e = self.spread(self.source())
        self.assertEqual(self.table(e.spread.nominal), [0.05, 0.10, 0.15])
        self.assertEqual(self.table(e.spread.low), [0.02, 0.07, 0.11])
        self.assertEqual(self.table(e.spread.high), [0.08, 0.13, 0.19])
        self.assertEqual(self.widths, {3.0})        # the narrowest gap
        self.assertEqual(e.warnings + e.errors, [])
        self.assertEqual(e.process.ctx.bias_table, e.spread.nominal)

    def test_a_computed_bias_covers_the_gaps_and_warns(self):
        e = self.spread(self.source(measured=False))
        self.assertEqual([g for g, _ in e.spread.nominal], [3, 6, 12, 15])
        self.assertEqual(self.table(e.spread.nominal), [0.1, 0.07, 0.01, -0.02])
        # +- 0.01 of the grid and +- 0.01 of the passivation's time
        self.assertEqual(self.table(e.spread.low), [0.08, 0.05, -0.01, -0.04])
        self.assertEqual(self.table(e.spread.high), [0.12, 0.09, 0.03, 0.0])
        self.assertEqual(len(e.warnings), 1)
        self.assertIn("Do not design to it", e.warnings[0])

    def test_not_reaching_the_oxide_is_an_error(self):
        src = self.source()
        e = self.spread(src.replace("cycles      = 50", "cycles = 40"))
        self.assertEqual(len(e.errors), 1)
        self.assertIn("only 12.4 of 15.0 um deep", e.errors[0])
        # reached as set, not at the low end of the tolerance
        e = self.spread(src.replace("cycles      = 50",
                                    "cycles = 50 within 10%"))
        self.assertEqual(len(e.errors), 1)
        self.assertIn("cycles at the low end", e.errors[0])

    def test_a_gap_narrower_than_any_measured_is_a_warning(self):
        art = compile_source(_with("cd_bias(5 um) = 0.05 um"))
        self.assertTrue(any("a gap of 3 um" in w and "5 um the CD bias" in w
                            for w in art.warnings), art.warnings)


class TestReference(unittest.TestCase):
    def test_example_lands_on_target_after_the_etch(self):
        art = compile_source(_src("fabricated_resonator"))
        self.assertEqual(art.errors, [])
        self.assertEqual(art.warnings, [])
        self.assertAlmostEqual(_f0(art.result), 20000, delta=200)
        self.assertTrue(any("3 um, is etched 14.9 of 15.0" in r
                            for r in art.report), art.report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
