"""Shared fixtures for benchmark tests."""

import jax.numpy as jnp
import pytest

import phasecurvefit as pcf


def pytest_collection_modifyitems(config, items):
    """Modify benchmark tests to have longer timeout."""
    # For benchmark tests, disable the default timeout since they can take a while
    for item in items:
        # All tests in the benchmarks directory get extended timeout
        if "benchmarks" in str(item.path):
            # Apply a much longer timeout (30 minutes)
            item.add_marker(pytest.mark.timeout(1800))


def _stream_2d(n_points, t_max):
    """Build an ``n_points`` sinusoidal 2D stream over ``t`` in ``[0, t_max]``."""
    t = jnp.linspace(0, t_max, n_points)
    pos = {"x": t, "y": 0.5 * jnp.sin(t)}
    vel = {"x": jnp.ones(n_points), "y": 0.5 * jnp.cos(t)}
    return pos, vel


@pytest.fixture
def simple_2d_stream():
    """Create a simple 2D stream (50 points) as ``(positions, velocities)``."""
    return _stream_2d(50, 10)


@pytest.fixture
def medium_2d_stream():
    """Create a medium 2D stream (100 points) as ``(positions, velocities)``."""
    return _stream_2d(100, 20)


@pytest.fixture
def large_2d_stream():
    """Create a large 2D stream (500 points) as ``(positions, velocities)``."""
    return _stream_2d(500, 50)


@pytest.fixture
def simple_3d_stream():
    """Create a simple 3D stream (50 points) as ``(positions, velocities)``."""
    n_points = 50
    t = jnp.linspace(0, 10, n_points)

    pos = {
        "x": t,
        "y": 0.5 * jnp.sin(t),
        "z": 0.3 * jnp.cos(2 * t),
    }
    vel = {
        "x": jnp.ones(n_points),
        "y": 0.5 * jnp.cos(t),
        "z": -0.6 * jnp.sin(2 * t),
    }

    return pos, vel


@pytest.fixture
def simple_wlf_result(simple_2d_stream):
    """Create a phase-flow walk result."""
    pos, vel = simple_2d_stream
    return pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())


@pytest.fixture
def medium_wlf_result(medium_2d_stream):
    """Create a phase-flow walk result for 100 points."""
    pos, vel = medium_2d_stream
    return pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())


def _autoencoder(walk_result, key):
    normalizer = pcf.nn.StandardScalerNormalizer(
        walk_result.positions, walk_result.velocities
    )
    return pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key)


@pytest.fixture
def simple_autoencoder(simple_wlf_result, rng_key):
    """Create a simple autoencoder."""
    return _autoencoder(simple_wlf_result, rng_key)


@pytest.fixture
def medium_autoencoder(medium_wlf_result, rng_key):
    """Create autoencoder for medium dataset."""
    return _autoencoder(medium_wlf_result, rng_key)


def _train_track(walk_result, plan, key, trainer=None):
    """Train a fresh autoencoder on ``walk_result``; return ``(result, losses)``."""
    trainer = pcf.nn.TrackTrainer() if trainer is None else trainer
    q, p = walk_result.positions, walk_result.velocities
    state = trainer.init(key, q, p, walk_result, plan=plan)
    state, info = trainer.run(state, trainer.prepare(q, p, walk_result))
    return trainer.result(state, q, p, walk_result), info.loss


@pytest.fixture
def train_track():
    """Return the function that trains a fresh autoencoder, to benchmark."""
    return _train_track


@pytest.fixture
def trained_autoencoder(simple_wlf_result, rng_key):
    """Create and train an autoencoder."""
    plan = pcf.nn.Plan(encoder=5, joint=5)
    result, _ = _train_track(simple_wlf_result, plan, rng_key)
    return result.model, result
