"""Pytest configuration and shared fixtures.

Background: the ARPACK eigensolver (scipy / LAPACK) crashes on its second
invocation when called inside a Starlette/ASGI TestClient on macOS with
Python 3.14 + scipy 1.17.  The crash manifests as SIGBUS/SIGSEGV (exit 139)
after the first FEM solve finishes.

Work-around applied here:
  * A session-scoped ``_warm_bundle_cache`` autouse fixture pre-compiles
    comb_resonator ONCE outside the ASGI layer (plain Python call) so that
    the ``_BUNDLES`` dict is already populated before any test requests it
    through the TestClient.  This means neither ``test_bundle_ok`` nor
    ``test_bundle_cached`` trigger a second ARPACK solve inside the ASGI
    transport, and ``test_compile_endpoint_ok`` is the FIRST (and only)
    ASGI-driven FEM call in the session.
"""
import os
import tempfile

import pytest

# solved etches are kept for the session, not in the user's cache
_CACHE = tempfile.TemporaryDirectory()
os.environ["SOIDLC_CACHE"] = _CACHE.name

# One OpenMP thread per process when pytest-xdist runs several of them: the
# etch solver takes every core otherwise, and the processes then spend their
# time waiting for each other (minutes instead of seconds).
if "PYTEST_XDIST_WORKER" in os.environ:
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "asgi_fem: marks tests that run FEM via the ASGI test client "
        "(may crash on macOS Python 3.14 + scipy if a second FEM solve "
        "is attempted in the same TestClient session)",
    )


@pytest.fixture(scope="session", autouse=True)
def _warm_bundle_cache():
    """Pre-populate _BUNDLES for comb_resonator before any test runs.

    This ensures that TestClient calls to /api/bundle/comb_resonator return
    immediately from cache (no ARPACK eigensolver invoked through ASGI),
    leaving the ASGI FEM slot available for test_compile_endpoint_ok.
    """
    try:
        from webapp.backend import app as backend
        from soidlc import webbundle

        path = os.path.join(backend.EXAMPLES, "comb_resonator.soidl")
        mtime = os.path.getmtime(path)
        b = webbundle.build_bundle(path, n_modes=6)
        backend._BUNDLES["comb_resonator"] = (mtime, b)
    except Exception:
        # If the warm-up fails (e.g. no webapp installed), tests that need
        # it will surface their own failures.
        pass
