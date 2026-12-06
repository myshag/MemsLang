"""Solve a device's modal analysis with Ferma's 3D FEM and compare to soidlc's
own 2D plane-stress solver.

Ferma (https://github.com/AIOS2/ferma) is the engine soidlc already drives for
the etch plasma; here it also solves the structure.  Being full 3D, it sees
out-of-plane and torsional modes the plane-stress solver cannot.

Run (needs the ferma binary on PATH or in FERMA):
    python3 examples/ferma_fem_demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soidlc.parser import parse                            # noqa: E402
from soidlc.elaborate import Elaborator                    # noqa: E402
from soidlc import ferma_fem                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "comb_resonator.soidl")) as f:
    elab = Elaborator(parse(f.read()))
elab.elaborate_device(None)

fem = ferma_fem.FermaFEM()
if not fem.available():
    print("ferma binary not found (set FERMA or put it on PATH) -- skipping.")
    sys.exit(0)

print("solving the comb-resonator shuttle modal analysis with Ferma (3D) ...")
print("(comb-finger mass lumped back onto the backbones)")
res = ferma_fem.modal_device(elab, fem, modes=2, base_um=28, refine_um=5)
for ln in res.report():
    print("   " + ln)

print("""
vs soidlc's 2D plane-stress solver (fem.modal): mode 1 ~30.5 kHz.
   Lumping the comb-finger mass back onto the backbones (each backbone box grown
   so its added volume equals its fingers') moves Ferma's mode 1 from 30.99 kHz
   (fingers massless, +1.6%) to 30.09 kHz (-1.3%) -- onto the right side of the
   plane-stress value, the two 3D-vs-2D formulations now agreeing to ~1%.
   Ferma's 2nd mode is an OUT-OF-PLANE mode the plane-stress solver cannot see.""")
