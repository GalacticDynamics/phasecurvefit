"""The State API of every orderer: ``init``, ``step``, ``run``, ``project``, ``params``.

For each orderer: ``pcf.order`` equals ``init`` + ``run`` + ``project``, a run
split into chunks ends where one run does, ``project(params(state), ...)``
orders new data, and the methods trace under ``jit`` and ``vmap``.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phasecurvefit as pcf

N = 60


def _arc(n: int = N, *, shift: float = 0.0):
    t = jnp.linspace(0.0, jnp.pi, n)
    pos = {"x": 5.0 * jnp.cos(t) + shift, "y": 5.0 * jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
    return pos, vel


ORDERERS = {
    "mst": pcf.orderers.MSTOrderer(
        k=8, jump_cap=3.0, neighbors=pcf.neighbors.BucketKDTree()
    ),
    "som": pcf.orderers.SOMOrderer(n_prototypes=10, n_epochs=6),
    "ridge": pcf.orderers.RidgeOrderer(bandwidth=0.3),
    "walk": pcf.orderers.LocalFlowOrderer(metric_scale=1.0),
    "walk-both": pcf.orderers.LocalFlowOrderer(
        metric_scale=1.0, direction="both", start_idx=N // 2
    ),
    "mst|som": pcf.orderers.MSTOrderer(
        k=8, jump_cap=3.0, neighbors=pcf.neighbors.BucketKDTree()
    )
    | pcf.orderers.SOMOrderer(n_prototypes=10, n_epochs=6),
}
STATES: dict[str, type] = {
    "mst": pcf.orderers.MSTState,
    "som": pcf.orderers.SOMState,
    "ridge": pcf.orderers.RidgeState,
    "walk": pcf.orderers.LocalFlowState,
    "walk-both": pcf.orderers.LocalFlowState,
    "mst|som": pcf.orderers.ChainState,
}


@pytest.fixture(params=list(ORDERERS), ids=list(ORDERERS))
def name(request):
    return request.param


def _fit(orderer, pos, vel):
    state = orderer.init(None, pos, vel)
    state, _ = orderer.run(state, pos, vel, orderer.num_steps(N))
    return state


def test_order_is_init_run_project(name):
    """``pcf.order`` is ``init``, ``run`` for ``num_steps``, then ``project``."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = _fit(orderer, pos, vel)
    assert isinstance(state, STATES[name])
    stepped = orderer.project(state, pos, vel)
    direct = pcf.order(pos, vel, orderer)
    np.testing.assert_array_equal(stepped.indices, direct.indices)
    assert stepped.chord is not None
    assert direct.chord is not None
    np.testing.assert_allclose(stepped.chord, direct.chord, equal_nan=True)


def test_chunked_run_equals_one_run(name):
    """Two runs of ``k`` and ``n - k`` steps end where one run of ``n`` does."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    n = orderer.num_steps(N)
    k = n // 2
    whole = _fit(orderer, pos, vel)
    state = orderer.init(None, pos, vel)
    state, _ = orderer.run(state, pos, vel, k)
    state, _ = orderer.run(state, pos, vel, n - k)
    for a, b in zip(jax.tree.leaves(whole), jax.tree.leaves(state), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_run_of_zero_steps_changes_nothing(name):
    """``run`` with ``num_steps=0`` returns the State it was given."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.init(None, pos, vel)
    ran, info = orderer.run(state, pos, vel, 0)
    for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(ran), strict=True):
        np.testing.assert_array_equal(a, b)
    assert info.step.shape == (0,)


def test_step_equals_run_of_one(name):
    """``step`` is ``run`` with ``num_steps=1``."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.init(None, pos, vel)
    stepped, info = orderer.step(state, pos, vel)
    ran, infos = orderer.run(state, pos, vel, 1)
    for a, b in zip(jax.tree.leaves(stepped), jax.tree.leaves(ran), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    assert isinstance(info, pcf.orderers.OrderInfo)
    assert isinstance(infos, pcf.orderers.OrderInfo)
    assert infos.step.shape == (1,)


def test_params_orders_new_data(name):
    """``project(params(state), ...)`` orders data the fit never saw."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    params = orderer.params(_fit(orderer, pos, vel))
    new_pos, new_vel = _arc(37, shift=0.01)
    result = orderer.project(params, new_pos, new_vel)
    assert result.indices.shape == (37,)
    assert int(result.n_visited) == 37
    # The new arc runs the same way as the old one, so its order is monotonic.
    order = np.asarray(result.ordering)
    assert abs(np.corrcoef(order, np.arange(37))[0, 1]) > 0.99


def test_state_rejects_other_data(name):
    """A State that remembers its own tracers refuses to project others."""
    if name in ("ridge", "som"):
        pytest.skip("a standalone RidgeState or SOMState holds nothing per tracer")
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = _fit(orderer, pos, vel)
    new_pos, new_vel = _arc(37)
    with pytest.raises(ValueError, match=r"orderer\.params"):
        orderer.project(state, new_pos, new_vel)


def test_jit(name):
    """``init``, ``run`` and ``project`` trace under ``jit`` and match eager."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    n = orderer.num_steps(N)

    @jax.jit
    def fit(pos, vel):
        state = orderer.init(None, pos, vel)
        state, _ = orderer.run(state, pos, vel, n)
        return orderer.project(state, pos, vel)

    traced = fit(pos, vel)
    eager = pcf.order(pos, vel, orderer)
    np.testing.assert_array_equal(traced.indices, eager.indices)
    np.testing.assert_allclose(
        traced.chord, eager.chord, rtol=1e-4, atol=1e-5, equal_nan=True
    )


def test_vmap(name):
    """Vmapping the fit over two arcs equals fitting each."""
    orderer = ORDERERS[name]
    arcs = [_arc(), _arc(shift=1.0)]
    pos = jax.tree.map(lambda *a: jnp.stack(a), *(a[0] for a in arcs))
    vel = jax.tree.map(lambda *a: jnp.stack(a), *(a[1] for a in arcs))
    batched = jax.vmap(lambda q, p: pcf.order(q, p, orderer).indices)(pos, vel)
    for i, (q, p) in enumerate(arcs):
        np.testing.assert_array_equal(batched[i], pcf.order(q, p, orderer).indices)


def test_jit_step(name):
    """``step`` traces under ``jit`` and equals the eager step."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.init(None, pos, vel)
    eager, _ = orderer.step(state, pos, vel)
    traced, _ = jax.jit(orderer.step)(state, pos, vel)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(traced), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


def test_vmap_state_methods(name):
    """``init``, ``run`` and ``project`` each vmap, not only inside ``order``."""
    orderer = ORDERERS[name]
    arcs = [_arc(), _arc(shift=1.0)]
    pos = jax.tree.map(lambda *a: jnp.stack(a), *(a[0] for a in arcs))
    vel = jax.tree.map(lambda *a: jnp.stack(a), *(a[1] for a in arcs))
    n = orderer.num_steps(N)
    states = jax.vmap(lambda q, p: orderer.init(None, q, p))(pos, vel)
    states = jax.vmap(lambda s, q, p: orderer.run(s, q, p, n)[0])(states, pos, vel)
    batched = jax.vmap(lambda s, q, p: orderer.project(s, q, p).indices)(
        states, pos, vel
    )
    for i, (q, p) in enumerate(arcs):
        np.testing.assert_array_equal(batched[i], pcf.order(q, p, orderer).indices)


def test_state_methods_refuse_empty_data(name):
    """Every State method gives ``order``'s message for empty data, not plum's."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.init(None, pos, vel)
    calls = {
        "init": lambda: orderer.init(None, {}, {}),
        "step": lambda: orderer.step(state, {}, {}),
        "run": lambda: orderer.run(state, {}, {}, 1),
        "project": lambda: orderer.project(state, {}, {}),
        "order": lambda: pcf.order({}, {}, orderer),
    }
    for call in calls.values():
        with pytest.raises(ValueError, match="cannot both be empty"):
            call()


def test_chain_holds_an_array_hyperparameter():
    """A stage's array hyperparameter does not end up in a static field."""
    pos, vel = _arc()
    with warnings.catch_warnings():  # equinox warns when the chain is built
        warnings.simplefilter("error")
        chain = ORDERERS["mst"] | pcf.orderers.LocalFlowOrderer(
            metric_scale=jnp.asarray(1.0)  # type: ignore[arg-type]  # users pass arrays
        )
        result = pcf.order(pos, vel, chain)
    assert int(result.n_visited) == N


def test_partial_walk_has_finite_gradients():
    """A walk stopped part way has finite chord gradients (the padding has none)."""
    pos = {"x": jnp.arange(5.0), "y": jnp.zeros(5)}
    vel = {"x": jnp.ones(5), "y": jnp.zeros(5)}
    walk = pcf.orderers.LocalFlowOrderer(metric_scale=1.0, start_idx=0)

    def loss(x):
        q = {"x": x, "y": pos["y"]}
        state = walk.init(None, q, vel)
        state, _ = walk.run(state, q, vel, 2)
        chord = walk.project(state, q, vel).chord
        assert chord is not None
        return jnp.nansum(chord)

    grad = jax.grad(loss)(pos["x"])
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_walk_both_counts_the_start_once():
    """``OrderInfo.step`` for ``direction="both"`` counts the shared start once.

    On a clean arc the halves do not meet, so it equals the tracers visited.
    """
    walk = ORDERERS["walk-both"]
    pos, vel = _arc()
    state = walk.init(None, pos, vel)
    state, info = walk.run(state, pos, vel, walk.num_steps(N))
    result = walk.project(state, pos, vel)
    assert int(info.step[-1]) == int(result.n_visited)


def test_som_state_keeps_the_mixture_and_scale():
    """``SOMState`` holds ``pi``, ``s2`` and the learned ``metric_scale``."""
    pos, vel = _arc()
    mst = pcf.orderers.MSTOrderer(k=8, jump_cap=3.0, velocity_factor=30.0)
    prior = pcf.order(pos, vel, mst)
    som = pcf.orderers.SOMOrderer(n_prototypes=10, outlier_mixture=pcf.som.SOMMixture())
    state = som.init(None, pos, vel, prior=prior)
    state, info = som.run(state, pos, vel, som.num_steps(N))
    assert int(state.epoch) == som.n_epochs
    np.testing.assert_array_equal(info.step, np.arange(1, som.n_epochs + 1))
    assert 0.5 < float(state.pi) <= 1.0
    assert float(state.s2) > 0.0
    # Chained after a velocity-aware MST, the scale is derived from the data.
    assert float(state.metric_scale) > 0.0


def test_mst_state_flipped():
    """``MSTState`` records the orientation decision."""
    pos, vel = _arc()
    rev = jax.tree.map(lambda v: -v, vel)
    mst = pcf.orderers.MSTOrderer(k=8, jump_cap=3.0, orient_by_velocity=True)
    flips = {bool(mst.init(None, pos, v).flipped) for v in (vel, rev)}
    assert flips == {False, True}


def test_mst_project_matches_scipy_path():
    """The host SciPy projection and the JAX one order the same."""
    pos, vel = _arc()
    jax_mst = ORDERERS["mst"]
    scipy_mst = pcf.orderers.MSTOrderer(k=8, jump_cap=3.0)
    np.testing.assert_array_equal(
        pcf.order(pos, vel, jax_mst).indices, pcf.order(pos, vel, scipy_mst).indices
    )


def test_mst_scipy_project_refuses_a_trace():
    """A State fitted eagerly with SciPy still cannot be projected under ``jit``."""
    pos, vel = _arc()
    scipy_mst = pcf.orderers.MSTOrderer(
        k=8, jump_cap=3.0, neighbors=pcf.neighbors.SciPy()
    )
    state = scipy_mst.init(None, pos, vel)
    with pytest.raises(TypeError, match="SciPy"):
        jax.jit(lambda s, q, p: scipy_mst.project(s, q, p).indices)(state, pos, vel)


def test_walk_params_cannot_step():
    """A walk's params hold only its path, so it cannot take more steps."""
    walk = ORDERERS["walk"]
    pos, vel = _arc()
    params = walk.params(walk.init(None, pos, vel))
    with pytest.raises(ValueError, match=r"orderer\.init"):
        walk.step(params, pos, vel)


def test_order_rejects_prior_without_orderer():
    pos, vel = _arc()
    prior = pcf.order(pos, vel, ORDERERS["mst"])
    with pytest.raises(ValueError, match="prior"):
        pcf.order(pos, vel, prior=prior)


def test_ridge_key_changes_nothing_below_the_subsample_size():
    """Below 10 000 samples there is no subsample, so ``key`` changes nothing.

    That ``key`` changes the subsample above it is checked by
    ``test_ridge_orderer.py::TestRidgeOrderer::test_large_image_is_subsampled``.
    """
    pos, vel = _arc()
    ridge = ORDERERS["ridge"]
    a = pcf.order(pos, vel, ridge, key=jax.random.key(0))
    b = pcf.order(pos, vel, ridge, key=jax.random.key(1))
    np.testing.assert_array_equal(a.indices, b.indices)


def test_orderers_with_static_config_hash():
    """Orderers with bare-number configuration hash."""
    for orderer in ORDERERS.values():
        hash(orderer)


def test_ridge_state_keeps_a_given_bandwidth_for_one_sample():
    """With one sample there is no ridge, but the state still reports ``bandwidth``."""
    ridge = pcf.orderers.RidgeOrderer(bandwidth=0.3)
    state = ridge.init(None, {"x": jnp.array([1.0])}, {"x": jnp.array([0.0])})
    assert float(state.bandwidth) == pytest.approx(0.3)
