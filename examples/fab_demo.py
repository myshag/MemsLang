"""What the etch does to a design, and what the `recipe` of a process changes.

fabricated_resonator.soidl states how its device layer is etched, so the
compiler designs the part that leaves the etcher.  This demo designs the same
device with less and less knowledge of the etch, and puts every design through
the etch of the full recipe:

  1. the recipe as it is: a CD bias for each gap;
  2. one bias for all gaps, the one of the comb's;
  3. no recipe: the etch taken as perfect.

Run:  python3 examples/fab_demo.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from soidlc import closure, fab                               # noqa: E402
from soidlc.elaborate import Elaborator                       # noqa: E402
from soidlc.parser import parse                               # noqa: E402

with open(os.path.join(HERE, "fabricated_resonator.soidl")) as _f:
    SRC = _f.read()
_RECIPE = re.compile(r"recipe SOID \{.*?\n  \}\n", re.S)


def designed(src):
    """The drawn length of the flexures."""
    e = Elaborator(parse(src))
    fab.apply(e)
    return closure.run(e)


def etched(design):
    """The design's frequency after the recipe's etch, Hz."""
    e = Elaborator(parse(SRC))
    fab.apply(e)
    e.measure_gaps(overrides=design)
    return e.elaborate_device(overrides=design).model["f0"].value


for what, src in (
        ("a bias for each gap", SRC),
        ("the comb's for all", _RECIPE.sub(
            "recipe SOID { cd_bias = 0.05 um }\n", SRC)),
        ("a perfect etch", _RECIPE.sub("", SRC))):
    d = designed(src)
    print("designed for %-20s draw S.L = %.1f um -> etched %.0f Hz"
          % (what + ":", d["S.L"].um, etched(d)))
