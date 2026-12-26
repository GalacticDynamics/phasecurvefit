"""`train_ordering_net` with unvisited tracers: masked, jit/vmap-safe training."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf

N = 40
CFG = pcf.nn.OrderingTrainingConfig(n_epochs=20, batch_size=8, show_pbar=False)


def _data(n_visited):
    t = jnp.linspace(0, 3, N)
    ws = jnp.stack([jnp.cos(t), jnp.sin(t), t, -jnp.sin(t), jnp.cos(t), 0 * t], 1)
    idx = jnp.concat([jnp.arange(n_visited), -jnp.ones(N - n_visited, int)])
    return ws, idx, t


def _net():
    return pcf.nn.OrderingNet(in_size=6, key=jr.key(0))


def _train(ws, idx, t, key=None):
    if key is None:
        key = jr.key(3)
    return pcf.nn.train_ordering_net(_net(), ws, idx, CFG, chord=t, key=key)[2]


@pytest.mark.trains_everywhere
@pytest.mark.parametrize("n_visited", [N, 28])
def test_jit_matches_eager(n_visited):
    ws, idx, t = _data(n_visited)
    eager = _train(ws, idx, t)
    jitted = jax.jit(_train)(ws, idx, t)
    assert jitted.shape == (CFG.n_epochs,)
    assert np.all(np.isfinite(jitted))
    # One path, eager or traced: the same padded program and RNG streams.
    np.testing.assert_allclose(jitted, eager, rtol=1e-4, atol=1e-5)


def test_padding_content_is_ignored():
    ws, idx, t = _data(28)
    ws2 = ws.at[28:].set(1e3)  # unvisited rows must not leak into the training
    a = jax.jit(_train)(ws, idx, t)
    b = jax.jit(_train)(ws2, idx, t.at[28:].set(-5.0))
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_vmap_over_keys_and_counts():
    ws, _, t = _data(N)
    counts = jnp.array([N, 30, 20])
    idxs = jax.vmap(lambda k: jnp.where(jnp.arange(N) < k, jnp.arange(N), -1))(counts)
    keys = jr.split(jr.key(3), 3)
    losses = jax.jit(jax.vmap(lambda i, k: _train(ws, i, t, k)))(idxs, keys)
    assert losses.shape == (3, CFG.n_epochs)
    assert np.all(np.isfinite(losses))
    # The fully visited member matches the eager, sliced result.
    np.testing.assert_allclose(
        losses[0], _train(ws, idxs[0], t, keys[0]), rtol=1e-4, atol=1e-5
    )


def test_no_ordered_tracers_raises_eagerly():
    ws, _, t = _data(N)
    idx = -jnp.ones(N, int)
    with pytest.raises(ValueError, match="no ordered tracers"):
        _train(ws, idx, t)


def test_no_ordered_tracers_raises_under_jit():
    """All-unvisited input is not silently trained on when traced."""
    ws, _, t = _data(N)
    idx = -jnp.ones(N, int)
    with pytest.raises(Exception, match="no ordered tracers"):
        jax.block_until_ready(jax.jit(lambda i: _train(ws, i, t))(idx))


def test_relabelling_the_tracers_leaves_the_training_unchanged():
    """The negatives' bounds come from the ordered tracers, wherever they sit.

    The same ordered rows, in the same order, under a different tracer labelling
    (unordered rows shuffled in around them) is the same training problem.
    """
    ws, idx, t = _data(28)
    perm = jr.permutation(jr.key(7), N)  # new label of tracer i is perm[i]
    ws2 = jnp.zeros_like(ws).at[perm].set(ws)
    t2 = jnp.zeros_like(t).at[perm].set(t)
    idx2 = jnp.where(idx >= 0, perm[jnp.maximum(idx, 0)], -1)
    np.testing.assert_allclose(
        _train(ws, idx, t), _train(ws2, idx2, t2), rtol=1e-4, atol=1e-5
    )
