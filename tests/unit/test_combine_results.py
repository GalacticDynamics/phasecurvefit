"""`combine_results` against a plain-Python reference, on arbitrary index lists."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phasecurvefit._src.algorithm import WalkLocalFlowResult, combine_results


def _result(n, indices, gamma_range):
    return WalkLocalFlowResult(
        positions={"x": jnp.arange(n, dtype=float)},
        velocities={"x": jnp.ones(n)},
        indices=jnp.asarray(indices, jnp.int32),
        gamma_range=gamma_range,
        velocity_aware=False,
    )


def _reference(fwd, bwd, n):
    """Backward tail reversed, start, forward tail: first occurrences, -1 padded."""
    raw = [*bwd[1:][::-1], fwd[0], *fwd[1:]]
    kept = list(dict.fromkeys(i for i in raw if i >= 0))
    return kept + [-1] * (n - len(kept))


def _walk(rng, n, start, *, repeats):
    """Draw a walk of random length starting at ``start``, padded with -1."""
    body = rng.integers(0, n, n - 1) if repeats else rng.permutation(n)
    body = body[body != start][: n - 1] if not repeats else body
    body = np.concatenate([body, -np.ones(n, int)])[: n - 1]
    body[int(rng.integers(0, n)) :] = -1
    return np.concatenate([[start], body]).astype(int)


@pytest.mark.parametrize("repeats", [False, True], ids=["permutation", "repeats"])
def test_matches_reference_eager_jit_and_vmap(repeats):
    """First occurrences in order, -1 padding, identical eagerly, jitted and vmapped."""
    rng = np.random.default_rng(0)
    n = 12
    fwds, bwds = [], []
    for _ in range(40):
        start = int(rng.integers(0, n))
        fwds.append(_walk(rng, n, start, repeats=repeats))
        bwds.append(_walk(rng, n, start, repeats=repeats))
    want = np.array([_reference(f, b, n) for f, b in zip(fwds, bwds, strict=True)])

    def run(f, b):
        return combine_results(
            _result(n, f, (0.0, 1.0)), _result(n, b, (-1.0, 0.0))
        ).indices

    eager = np.stack([run(f, b) for f, b in zip(fwds, bwds, strict=True)])
    np.testing.assert_array_equal(eager, want)
    fj, bj = jnp.asarray(fwds), jnp.asarray(bwds)
    np.testing.assert_array_equal(jax.jit(jax.vmap(run))(fj, bj), want)
