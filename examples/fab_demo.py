"""What the etch does to a design, and what the `recipe` of a process changes.

fabricated_resonator.soidl states how its device layer is etched, so the
compiler designs the part that leaves the etcher.  This demo takes the recipe
out again to show the difference:

  1. the CD bias the recipe gives, and with a longer passivation;
  2. the same device designed as if the etch were perfect, then etched;
  3. designed with the recipe, over the whole range of its CD bias.

Run:  python3 examples/fab_demo.py     (about a minute, seconds when cached)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from soidlc import closure, compile_source, fab               # noqa: E402
from soidlc.elaborate import Elaborator                       # noqa: E402
from soidlc.parser import parse                               # noqa: E402

with open(os.path.join(HERE, "fabricated_resonator.soidl")) as _f:
    SRC = _f.read()
_RECIPE = re.compile(r"  recipe SOID \{.*?\n  \}\n", re.S)


def bias_of(src):
    e = Elaborator(parse(src))
    fab.apply(e)
    return e.spread


print("1. The recipe's CD bias (um per side, + = silicon lost):")
for t in ("8 s", "9 s"):
    s = bias_of(SRC.replace("time = 8 s within 2%", "time = %s within 2%%" % t))
    print("   passivation %s: %+.3f (%+.3f .. %+.3f)"
          % (t, s.nominal, s.low, s.high))

spread = bias_of(SRC)
perfect = Elaborator(parse(_RECIPE.sub("", SRC)))
drawn = closure.run(perfect)
fab.set_bias(perfect, spread.high)
print("\n2. Designed for a perfect etch: S.L = %.1f um; etched at %+.3f um it "
      "is at %.0f Hz" % (drawn["S.L"].um, spread.high,
                         perfect.elaborate_device(overrides=drawn)
                         .model["f0"].value))

print("\n3. Designed with the recipe:")
for line in compile_source(SRC).report:
    if line.startswith(("fab", "closure: solved")):
        print("   " + line)
