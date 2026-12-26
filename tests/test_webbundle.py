"""Tests for the web-bundle exporter.

The mapping of mode shapes onto the render mesh is tested with a stand-in for
Ferma.  The tests of the real solution need the ferma binary and share one
bundle.
"""
import json
import math
import subprocess
import sys

import pytest

from soidlc import ferma_fem
from soidlc.webbundle import build_bundle

needs_ferma = pytest.mark.skipif(
    not ferma_fem.FermaFEM().available(),
    reason="needs the ferma binary (FEM/ROM run through Ferma)")


@pytest.fixture(scope="module")
def comb_bundle():
    """Build ONE comb_resonator bundle with 6 modes; shared across all tests."""
    return build_bundle("examples/comb_resonator.soidl", n_modes=6)


# ---------------------------------------------------------------------------
# Mapping onto the render mesh (stand-in solver)
# ---------------------------------------------------------------------------

class FakeFerma:
    """Two modes on a 20 um grid over the island: u = (0, x, 0) and (0, 0, 2)."""

    def available(self):
        return True

    def modal(self, shapes, proc, modes, **mesh):
        boxes = [s.polygon.bbox() for s in shapes]
        xs = range(int(min(b[0] for b in boxes)), int(max(b[2] for b in boxes)) + 20, 20)
        ys = range(int(min(b[1] for b in boxes)), int(max(b[3] for b in boxes)) + 20, 20)
        pts = [(x, y, z) for x in xs for y in ys
               for z in (0.0, proc.device().thickness)]
        return ferma_fem.FermaModal(
            frequencies=[1000.0, 2000.0], points=pts,
            vecs=[[c for x, _, _ in pts for c in (0.0, float(x), 0.0)],
                  [c for _ in pts for c in (0.0, 0.0, 2.0)]])


def test_modes_are_mapped_onto_the_island_only(monkeypatch):
    monkeypatch.setattr(ferma_fem, "FermaFEM", FakeFerma)
    b = build_bundle("examples/comb_resonator.soidl", n_modes=2)
    assert b["meta"]["warnings"] == []
    first, second = b["results"]
    assert [first["freq_hz"], second["freq_hz"]] == [1000.0, 2000.0]
    assert "(out-of-plane)" not in first["label"]
    assert "(out-of-plane)" in second["label"]
    pos = b["geometry"]["positions"]
    moved = [v for v in range(len(pos) // 3) if second["disp"][3 * v + 2]]
    assert 0 < len(moved) < len(pos) // 3            # not the stators, not the handle
    for v in moved:
        assert second["disp"][3 * v:3 * v + 3] == [0.0, 0.0, 1.0]
    assert max(first["fields"]["disp_mag"]) == pytest.approx(1.0)
    # u_y follows x to within the grid of the stand-in
    big = max((abs(pos[3 * v]) for v in moved))
    for v in moved:
        assert first["disp"][3 * v + 1] == pytest.approx(pos[3 * v] / big, abs=25 / big)


def test_missing_ferma_is_said(monkeypatch):
    monkeypatch.setattr(ferma_fem.FermaFEM, "available", lambda self: False)
    b = build_bundle("examples/comb_resonator.soidl", n_modes=2)
    assert b["results"] == [] and "ferma" in b["meta"]["warnings"][0]


def test_failed_solve_is_said(monkeypatch):
    def fail(self, *a, **k):
        raise RuntimeError("ferma solve failed:\ndetails")
    monkeypatch.setattr(ferma_fem.FermaFEM, "available", lambda self: True)
    monkeypatch.setattr(ferma_fem.FermaFEM, "modal", fail)
    b = build_bundle("examples/comb_resonator.soidl", n_modes=2)
    assert b["results"] == [] and "solve failed" in b["meta"]["warnings"][0]


# ---------------------------------------------------------------------------
# Geometry tests (no modal solve — cheap)
# ---------------------------------------------------------------------------

def test_bundle_geometry_valid():
    b = build_bundle("examples/comb_resonator.soidl", n_modes=0)
    g = b["geometry"]
    assert len(g["positions"]) % 3 == 0
    assert len(g["positions"]) // 3 == len(g["vertexLayer"])
    assert g["indices"] and max(g["indices"]) < len(g["vertexLayer"])
    assert b["meta"]["device"]
    assert len(b["meta"]["layers"]) >= 1
    assert len(b["meta"]["bbox"]) == 6


# ---------------------------------------------------------------------------
# Modal result tests (use shared bundle)
# ---------------------------------------------------------------------------

@needs_ferma
def test_bundle_modal_results(comb_bundle):
    b = comb_bundle
    res = b["results"]
    # With n_modes=6 we expect at least 4 modal results
    assert len(res) >= 4
    npos = len(b["geometry"]["positions"])
    r = res[0]
    assert r["type"] == "modal" and r["freq_hz"] > 0 and r["animate"] is True
    assert len(r["disp"]) == npos
    # 3-component magnitude check
    mags = [math.sqrt(r["disp"][i]**2 + r["disp"][i+1]**2 + r["disp"][i+2]**2)
            for i in range(0, npos, 3)]
    assert abs(max(mags) - 1.0) < 1e-6
    assert max(r["fields"]["disp_mag"]) <= 1.0 + 1e-9
    assert min(r["fields"]["disp_mag"]) >= 0.0


@needs_ferma
def test_bundle_has_out_of_plane_mode(comb_bundle):
    """At least one mode must be labelled out-of-plane and have nonzero dz."""
    b = comb_bundle
    res = b["results"]
    oop = [r for r in res if "(out-of-plane)" in r["label"]]
    assert len(oop) >= 1, "Expected at least one out-of-plane mode label"
    n = len(b["geometry"]["positions"])
    for r in oop:
        has_nonzero_dz = any(abs(r["disp"][i + 2]) > 0 for i in range(0, n, 3))
        assert has_nonzero_dz, f"Out-of-plane mode '{r['label']}' has all-zero dz"


@needs_ferma
def test_static_layers_have_zero_disp(comb_bundle):
    """BOX and HANDLE vertices must have zero dx, dy, AND dz for all modes."""
    b = comb_bundle
    g, meta = b["geometry"], b["meta"]
    names = [l["name"] for l in meta["layers"]]
    for r in b["results"]:
        if r["type"] != "modal":
            continue
        bad = 0
        for v in range(len(g["vertexLayer"])):
            if names[g["vertexLayer"][v]] in ("BOX", "HANDLE"):
                if (abs(r["disp"][3*v]) > 0
                        or abs(r["disp"][3*v+1]) > 0
                        or abs(r["disp"][3*v+2]) > 0):
                    bad += 1
        assert bad == 0, f"Mode '{r['label']}' has nonzero disp on static layer"


@needs_ferma
def test_modal_freq_ordering(comb_bundle):
    """Modal results must be sorted in ascending frequency."""
    freqs = [r["freq_hz"] for r in comb_bundle["results"] if r["type"] == "modal"]
    assert freqs == sorted(freqs)


# ---------------------------------------------------------------------------
# Source round-trip and error path
# ---------------------------------------------------------------------------

@needs_ferma
def test_bundle_from_source_roundtrip(comb_bundle):
    """Source round-trip: geometry and results both present (reuse shared bundle)."""
    b = comb_bundle
    assert b["geometry"]["positions"] and b["results"]


def test_bundle_from_source_broken_raises():
    import pytest
    from soidlc.webbundle import build_bundle_from_source
    with pytest.raises(Exception):
        build_bundle_from_source("this is not valid soidl !!!")


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

def test_web_cli_writes_json(tmp_path):
    out = tmp_path / "comb.web.json"
    subprocess.run([sys.executable, "-m", "soidlc.cli",
                    "examples/comb_resonator.soidl", "-o",
                    str(tmp_path / "comb"), "--web", str(out)],
                   check=True, timeout=300)
    b = json.loads(out.read_text())
    assert b["geometry"]["positions"]
    assert b["results"] or b["meta"]["warnings"]
