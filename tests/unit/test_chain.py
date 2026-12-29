"""Tests for ChainOrderer and the ``prior=`` ordering contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import spearmanr

import phasecurvefit as pcf
from phasecurvefit._src.orderers.localflow import _resolve_start_idx


def _line(n: int = 20):
    pos = {"x": jnp.linspace(0.0, 5.0, n), "y": jnp.zeros(n)}
    vel = {"x": jnp.ones(n), "y": jnp.zeros(n)}
    return pos, vel


def test_chain_of_two_runs():
    pos, vel = _line()
    chain = pcf.orderers.ChainOrderer(
        pcf.orderers.LocalFlowOrderer(), pcf.orderers.LocalFlowOrderer()
    )
    result = pcf.order(pos, vel, chain)
    assert int(result.n_visited) == 20


def test_or_operator_equals_explicit_chain():
    a, b, c = (
        pcf.orderers.LocalFlowOrderer(),
        pcf.orderers.MSTOrderer(k=5, jump_cap=3.0),
        pcf.orderers.LocalFlowOrderer(),
    )
    # Identity comparison: eqx.Module __eq__ can yield arrays, not bools.
    sugar = (a | b | c).stages
    explicit = pcf.orderers.ChainOrderer(a, b, c).stages
    assert len(sugar) == len(explicit)
    assert all(x is y for x, y in zip(sugar, explicit, strict=True))


def test_or_operator_flattens():
    a, b, c = (
        pcf.orderers.LocalFlowOrderer(),
        pcf.orderers.LocalFlowOrderer(),
        pcf.orderers.LocalFlowOrderer(),
    )
    assert len((a | b | c).stages) == 3


def test_three_stage_chain_orders():
    pos, vel = _line()
    chain = (
        pcf.orderers.LocalFlowOrderer()
        | pcf.orderers.MSTOrderer(k=5, jump_cap=3.0)
        | pcf.orderers.LocalFlowOrderer()
    )
    result = pcf.order(pos, vel, chain)
    assert int(result.n_visited) == 20


def test_prior_is_threaded_to_stages():
    pos, vel = _line()
    seen = []
    walk = pcf.orderers.LocalFlowOrderer()

    class Recorder(pcf.orderers.AbstractOrderer):
        def _init(self, key, q, p, prior, weights, /):
            seen.append(prior)
            return walk._init(key, q, p, None, weights)

        def num_steps(self, n_obs, /):
            return walk.num_steps(n_obs)

        def _run(self, state, q, p, num_steps, weights, /):
            return walk._run(state, q, p, num_steps, weights)

        def _project(self, state, q, p, prior, weights, /):
            return walk._project(state, q, p, prior, weights)

    pcf.order(pos, vel, pcf.orderers.ChainOrderer(Recorder(), Recorder()))
    assert seen[0] is None
    assert isinstance(seen[1], pcf.orderers.OrderingResult)


def test_empty_chain_raises():
    with pytest.raises(ValueError, match="at least one stage"):
        pcf.orderers.ChainOrderer()


def test_existing_orderers_accept_and_ignore_prior():
    pos, vel = _line()
    prior = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())
    plain = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=5, jump_cap=3.0))
    with_init = pcf.order(
        pos, vel, pcf.orderers.MSTOrderer(k=5, jump_cap=3.0), prior=prior
    )
    assert jnp.array_equal(plain.indices, with_init.indices)


def _rho(result, truth):
    idx = np.asarray(result.ordering)
    return abs(spearmanr(truth[idx], np.arange(idx.size)).statistic)


class TestLocalFlowStartFromInit:
    """The walk should take its start point from a prior stage."""

    def test_chaining_after_mst_beats_the_arbitrary_default(self, arc):
        """Starting from a real tip is the whole point of chaining here."""
        pos, vel, truth = arc(400, scatter=0.03, unit_velocity=True, seed=3)
        walk = pcf.orderers.LocalFlowOrderer(direction="forward")
        mst = pcf.orderers.MSTOrderer(k=10, jump_cap=3.0, on_disconnected="largest")

        alone = _rho(pcf.order(pos, vel, walk), truth)
        chained = _rho(pcf.order(pos, vel, mst | walk), truth)

        assert alone < 0.9, "fixture no longer exercises a bad default start"
        assert chained > 0.99
        assert chained > alone

    def test_start_idx_is_taken_from_the_prior_orderings_first_point(self, arc):
        """``init`` supplies the index; MST orders tip-to-tip so it is an end."""
        pos, vel, _ = arc(400, scatter=0.03, unit_velocity=True, seed=3)
        prior = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=10, jump_cap=3.0, on_disconnected="largest"),
        )
        resolved = _resolve_start_idx(None, prior, None)
        assert resolved == int(np.asarray(prior.ordering)[0])

    @pytest.mark.parametrize(
        ("start_idx", "indices", "expected"),
        [
            (7, [0, 1, 2], 7),
            (7, None, 7),
            (None, None, 0),
            (None, [-1, -1, 7, 3, 5], 7),
            (None, [-1, -1, -1], 0),
        ],
        ids=["explicit-wins", "explicit-unchained", "unchained", "padded", "nothing"],
    )
    def test_resolve_start_idx(self, start_idx, indices, expected):
        """The index is the first *visited* entry, and an explicit one wins.

        ``_resolve_start_idx`` reads only ``init.indices``, so the cases are
        stated as index arrays rather than by running an orderer to make one.
        """
        init = None
        if indices is not None:
            n = len(indices)
            init = pcf.orderers.OrderingResult(
                positions={"x": jnp.zeros(n)},
                velocities={"x": jnp.zeros(n)},
                indices=jnp.asarray(indices, dtype=jnp.int32),
            )
        assert _resolve_start_idx(start_idx, init, None) == expected


def test_order_facade_forwards_prior(arc):
    """``pcf.order`` accepts ``prior`` and passes it to the orderer."""
    pos, vel, _ = arc(n=120, scatter=0.03, unit_velocity=True, seed=3)
    prior = pcf.order(
        pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=3.0, on_disconnected="largest")
    )
    chained = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer(), prior=prior)
    assert int(np.asarray(chained.ordering)[0]) == int(np.asarray(prior.ordering)[0])

    # ... and without it, the walk falls back to its own default.
    plain = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())
    assert int(np.asarray(plain.ordering)[0]) == 0


class TestChainUnderJaxTransforms:
    """A chain must survive `jit`, `grad` and `vmap` over the data.

    `start_idx` resolved from `prior` is the risk: the prior stage's indices are
    traced under a transform, so concretizing the index would make a chain
    unjittable while a single orderer stayed fine. The chain's stages are
    static, so the transforms go over the data, not the hyperparameters.
    """

    @staticmethod
    def _order(scale):
        pos = {"x": scale * jnp.array([0.0, 1.0, 2.0, 3.0]), "y": jnp.zeros(4)}
        vel = {"x": jnp.ones(4), "y": jnp.zeros(4)}
        chain = pcf.orderers.LocalFlowOrderer(
            start_idx=0, metric_scale=1.0
        ) | pcf.orderers.LocalFlowOrderer(metric_scale=1.0)
        return pcf.order(pos, vel, chain)

    @classmethod
    def _loss(cls, scale):
        return jnp.sum(cls._order(scale).indices.astype(jnp.float32))

    def test_jit(self):
        """A chain compiles and agrees with the eager result."""
        assert float(jax.jit(self._loss)(1.0)) == float(self._loss(1.0))

    def test_grad(self):
        """The chord's gradient through a chain is finite and correct."""
        # The ordering is integer-valued, so only the chord carries a gradient.
        # Tracers sit at s * (0, 1, 2, 3) and the chord is the arc length, so
        # the sum of the chords is 6 s and its derivative is 6.
        grad = jax.grad(lambda s: jnp.sum(self._order(s).chord))(1.0)
        assert float(grad) == pytest.approx(6.0)

    def test_vmap(self):
        """A chain maps over batched data."""
        out = jax.vmap(self._loss)(jnp.array([1.0, 2.0]))
        assert out.shape == (2,)


def test_out_of_bounds_start_idx_is_reported_under_jit():
    """The bounds check must still fire when the index is traced."""
    pos = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.zeros(3)}
    vel = {"x": jnp.ones(3), "y": jnp.zeros(3)}

    with pytest.raises(ValueError, match="out of bounds"):
        pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer(start_idx=99))
