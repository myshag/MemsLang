"""As-fabricated device: close the loop from the etch process back to the model.

The compiler draws geometry ideally, but a DRIE etch narrows every flexure by a
lateral CD bias.  Because a bending flexure's stiffness goes as width^3, a
sub-tenth-micron CD loss is a several-percent frequency error.  This demo:

  1. calibrates the CD bias from a real DRIE run (icp180 recipe);
  2. compares the comb resonator as-drawn vs as-fabricated;
  3. runs design closure WITH the bias so the drawn flexure comes out
     pre-compensated -- draw it naive and the etched part misses spec; draw it
     compensated and the etched part lands on target.

Run:  python3 examples/fab_demo.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soidlc import etch, fab, plasma, closure, recipe_physics  # noqa: E402
from soidlc.parser import parse                               # noqa: E402
from soidlc.elaborate import Elaborator                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "comb_resonator.soidl")) as _f:
    SRC = _f.read()
_DATA = os.path.join(os.path.dirname(HERE), "tests", "data")


def _recipe(t_pass):
    """The Zhang-2023 recipe on the ICP180 reactor at a given passivation time,
    its plasma solved live by Ferma (ferma/ferma_icp) when the binaries are
    present, else from cache."""
    ferma = plasma.FermaPlasma(etch_reactor=plasma.ICP180_ETCH,
                               passivation_reactor=plasma.ICP180_PASSIVATION,
                               cache_dir=os.path.join(HERE, "..", "out",
                                                      "ferma_cache"))
    return recipe_physics.zhang2023(t_pass=t_pass, cycles=60, plasma=ferma)


def _cached_fluxes(recipe):
    """Pre-solved icp180 summaries (tests/data) + the recipe's step times -- the
    fallback when the ferma binaries are not on PATH."""
    def s(step):
        with open(os.path.join(_DATA, step + "_icp.json")) as f:
            return json.load(f)
    return etch.BoschFluxes.from_plasmas(
        plasma.etch_plasma(s("icp180_etch")),
        plasma.passivation_plasma(s("icp180_passivation")),
        t_etch=recipe.t_etch, t_pass=recipe.t_pass, cycles=recipe.cycles)


def _bias_for(t_pass):
    recipe = _recipe(t_pass)
    try:                                      # the link: recipe -> Ferma -> etch
        return fab.calibrate_recipe(recipe, trench_w=2.0, depth=10.0, dx=0.1), "Ferma"
    except RuntimeError:                       # no ferma binaries here -> cache
        return fab.calibrate(_cached_fluxes(recipe), trench_w=2.0, depth=10.0,
                             dx=0.1), "cache"


def _f0(res):
    v = res.model.get("f0")
    return v.value if hasattr(v, "value") else v


# 1. the link: the CD bias follows the recipe (recipe -> Ferma plasma -> etch) -
print("1. CD bias vs recipe (recipe -> Ferma ICP plasma -> feature-scale etch):")
for tp in (10.0, 5.0):
    b, src = _bias_for(tp)
    print("   passivation %.0f s -> CD bias %+.3f um/side   [plasma: %s]"
          % (tp, b.lateral_um, src))
# take the throughput-tuned recipe (shorter passivation) for the rest
bias, _ = _bias_for(5.0)
print("   -> a well-passivated recipe etches vertically (~0 bias); a shorter")
print("      passivation trades sidewall control for speed and loses CD.")

# 2. as-drawn vs as-fabricated -----------------------------------------------
cmp = fab.compare(SRC, None, bias)
print("\n2. comb resonator, declared flexures (as-drawn vs as-fabricated):")
print("   f0 as-drawn      = %.0f Hz" % cmp["f0_drawn"])
print("   f0 as-fabricated = %.0f Hz  (%+.2f%% from %.3f um/side CD loss)"
      % (cmp["f0_fab"], cmp["shift_pct"], bias.lateral_um))


# 3. design closure with and without the etch bias ---------------------------
def solved_L(etch_bias):
    e = Elaborator(parse(SRC))
    e.process.ctx.etch_bias = etch_bias
    ov = closure.run(e, None)
    res = e.elaborate_device(None, overrides=ov)
    L = ov.get("S.L")
    return (L.um if hasattr(L, "um") else L), _f0(res)


def as_built_f0(drawn_L_um, etch_bias):
    """f0 of the etched part when the flexure is DRAWN at drawn_L_um."""
    from soidlc.units import Quantity
    e = Elaborator(parse(SRC))
    e.process.ctx.etch_bias = etch_bias
    res = e.elaborate_device(None,
                             overrides={"S.L": Quantity(drawn_L_um * 1e-6,
                                                        (1, 0, 0, 0))})
    return _f0(res)


L_naive, _ = solved_L(0.0)                    # closure ignoring the etch
L_comp, f_comp = solved_L(bias.lateral_um)    # closure aware of the etch
miss = as_built_f0(L_naive, bias.lateral_um)  # draw naive, then etch it

print("\n3. design closure for a 20 kHz target:")
print("   ignoring the etch:   draw S.L = %.1f um" % L_naive)
print("     -> but the ETCHED part is %.0f Hz (%.1f%% off 20 kHz)"
      % (miss, 100 * (miss / 20000 - 1)))
print("   etch-aware closure:  draw S.L = %.1f um  (pre-compensated %+.1f um)"
      % (L_comp, L_comp - L_naive))
print("     -> the ETCHED part is %.0f Hz (on target)" % f_comp)
