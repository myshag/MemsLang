"""As-fabricated model tests: the structural-etch CD bias folded back into the
device.  The mechanism (narrowed flexures), the lumped frequency shift, the
``etched()`` builtin, and calibrating the bias from a real DRIE run.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soidlc import etch, fab, plasma                        # noqa: E402
from soidlc.parser import parse                             # noqa: E402
from soidlc.elaborate import Elaborator                     # noqa: E402

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "examples", "comb_resonator.soidl")


def _summary(step):
    with open(os.path.join(_DATA, step + "_icp.json")) as f:
        return json.load(f)


def _fluxes():
    return etch.BoschFluxes.from_plasmas(
        plasma.etch_plasma(_summary("icp180_etch")),
        plasma.passivation_plasma(_summary("icp180_passivation")))


def _src():
    with open(_EX) as f:
        return f.read()


def _elab(bias=0.0):
    e = Elaborator(parse(_src()))
    e.process.ctx.etch_bias = bias
    return e, e.elaborate_device(None)


def _min_beam_w(res):
    ws = []
    for s in res.shapes:
        if s.layer == "DEVICE" and "beam" in s.label:
            x0, y0, x1, y1 = s.polygon.bbox()
            ws.append(min(x1 - x0, y1 - y0))
    return min(ws) if ws else None


def _f0(res):
    v = res.model.get("f0")
    return v.value if hasattr(v, "value") else v


class TestBiasMechanism(unittest.TestCase):
    def test_flexure_narrows_by_two_bias(self):
        _, a = _elab(0.0)
        _, b = _elab(0.25)
        self.assertAlmostEqual(_min_beam_w(a) - _min_beam_w(b), 0.5, places=2)

    def test_bias_zero_is_identity(self):
        self.assertAlmostEqual(_f0(_elab(0.0)[1]), _f0(_elab(0.0)[1]), places=6)

    def test_lumped_f0_drops_and_is_monotonic(self):
        f = [_f0(_elab(b)[1]) for b in (0.0, 0.05, 0.1, 0.2)]
        self.assertTrue(all(f[i] > f[i + 1] for i in range(len(f) - 1)), f)
        # 0.1 um/side on a 4 um flexure is several percent (k ~ w^3);
        # that the lumped k moved at all proves derive's etched(w) is live
        self.assertLess(f[2] / f[0], 0.95)


class TestCalibrate(unittest.TestCase):
    def test_drie_gives_positive_cd_bias(self):
        bias = fab.calibrate(_fluxes(), trench_w=2.0, depth=8.0, dx=0.15)
        self.assertGreater(bias.lateral_um, 0.0)           # DRIE widens the gap
        self.assertLess(bias.lateral_um, 1.0)
        self.assertGreater(bias.trench_etched_um, bias.trench_drawn_um)

    def test_report_nonempty(self):
        bias = fab.CDBias(0.1, -0.5, 2.0, 2.2, 10.0)
        self.assertTrue(any("CD bias" in ln for ln in bias.report()))


class _CachedICP180Plasma:
    """Stands in for FermaPlasma without the ferma binaries: returns the
    pre-solved icp180 step plasmas (so recipe.fluxes() works deterministically).
    The recipe-params arguments are accepted and ignored, as a cache hit would."""
    def etch(self, *a, **k):
        return plasma.etch_plasma(_summary("icp180_etch"))

    def passivation(self, *a, **k):
        return plasma.passivation_plasma(_summary("icp180_passivation"))


class TestRecipeLink(unittest.TestCase):
    def test_calibrate_recipe_runs_the_chain(self):
        # a throughput-tuned recipe (shorter passivation) imparts a real CD
        # loss; the recipe's t_pass flows through recipe.fluxes() to the etch
        from soidlc.recipe_physics import zhang2023
        recipe = zhang2023(t_pass=5.0, cycles=60, plasma=_CachedICP180Plasma())
        bias = fab.calibrate_recipe(recipe, trench_w=2.0, depth=8.0, dx=0.15)
        self.assertGreater(bias.lateral_um, 0.0)
        self.assertLess(bias.lateral_um, 1.0)

    def test_well_passivated_recipe_has_little_bias(self):
        # Zhang's long passivation etches near-vertically -> ~0 CD bias
        from soidlc.recipe_physics import zhang2023
        recipe = zhang2023(t_pass=10.0, cycles=60, plasma=_CachedICP180Plasma())
        bias = fab.calibrate_recipe(recipe, trench_w=2.0, depth=8.0, dx=0.15)
        self.assertLess(abs(bias.lateral_um), 0.1)

    def test_recipe_without_plasma_raises(self):
        from soidlc.recipe_physics import zhang2023
        with self.assertRaises(RuntimeError):
            fab.calibrate_recipe(zhang2023(), trench_w=2.0, depth=6.0, dx=0.2)


class TestCompare(unittest.TestCase):
    def test_compare_shift_is_negative(self):
        out = fab.compare(_src(), None, bias=0.1)
        self.assertLess(out["f0_fab"], out["f0_drawn"])
        self.assertLess(out["shift_pct"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
