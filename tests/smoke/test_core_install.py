"""Smoke tests for a core-only install (no extras, no interop).

CI runs this file in an isolated environment with only the package's core
dependencies plus pytest, so it catches imports that are satisfied only
transitively (e.g. via ``unxt`` in the ``interop`` extra). Keep it
self-contained: no fixtures from ``conftest.py`` and no optional dependencies.

Skipped unless ``PHASECURVEFIT_SMOKE_TESTS=1`` (set by the CI smoke job), so the
full test matrix doesn't repeat them.
"""

import importlib
import importlib.util
import os

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf

pytestmark = pytest.mark.skipif(
    os.environ.get("PHASECURVEFIT_SMOKE_TESTS") != "1",
    reason="core-only smoke tests; set PHASECURVEFIT_SMOKE_TESTS=1 to run",
)


@pytest.mark.parametrize(
    "name", ["metrics", "neighbors", "nn", "orderers", "strats", "tracks", "w"]
)
def test_public_submodules_import(name):
    """Each public submodule imports with core dependencies only."""
    importlib.import_module(f"phasecurvefit.{name}")


def test_numpyro_module_names_its_extra():
    """Without NumPyro, the module says which extra to install."""
    if importlib.util.find_spec("numpyro") is not None:
        pytest.skip("NumPyro is installed")
    with pytest.raises(ImportError, match=r"phasecurvefit\[numpyro\]"):
        importlib.import_module("phasecurvefit.numpyro")


def _shuffled_line(n=20):
    """Points along +x moving in +x, in shuffled order."""
    perm = np.random.default_rng(0).permutation(n)
    x = jnp.linspace(0.0, 1.0, n)[perm]
    pos = {"x": x, "y": jnp.zeros(n)}
    vel = {"x": jnp.ones(n), "y": jnp.zeros(n)}
    return pos, vel


@pytest.mark.parametrize(
    "make_orderer",
    [
        # Start at an end of the line: with no ``max_dist`` the walk would
        # otherwise reach one end and then jump back to the other half.
        lambda start: pcf.orderers.LocalFlowOrderer(metric_scale=0.1, start_idx=start),
        lambda _: pcf.orderers.MSTOrderer(k=5),
    ],
    ids=["localflow", "mst"],
)
def test_order_recovers_a_line(make_orderer):
    """`order` puts shuffled points on a line back in monotonic order."""
    pos, vel = _shuffled_line()
    start = int(jnp.argmin(pos["x"]))
    result = pcf.order(pos, vel, make_orderer(start))

    indices = np.asarray(result.indices)
    assert np.all(indices >= 0), "an orderer skipped points (-1 sentinel)"
    xs = np.asarray(pos["x"])[indices]
    diffs = np.diff(xs)
    assert len(xs) == len(pos["x"])
    assert np.all(diffs > 0) or np.all(diffs < 0)


def test_autoencoder_trains():
    """The README quickstart pipeline runs end to end and gives finite losses."""
    pos, vel = _shuffled_line()
    key = jr.key(0)
    result = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer(metric_scale=0.1))

    trainer = pcf.nn.TrackTrainer()
    plan = pcf.nn.Plan(encoder=2, decoder=100, joint=2)
    state = trainer.init(key, pos, vel, result, plan=plan)
    state, info = trainer.run(state, trainer.prepare(pos, vel, result))
    losses = info.loss
    fit = trainer.result(state, pos, vel, result)

    assert fit.gamma.shape == (len(pos["x"]),)
    assert np.all(np.isfinite(np.asarray(losses)))
