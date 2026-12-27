"""The State API of every orderer: ``init``, ``step``, ``run``, ``project``, ``params``.

For each orderer: ``pcf.order`` equals ``init`` + ``run`` + ``project``, a run
split into chunks ends where one run does, ``project(params(state), ...)``
orders new data, and the methods trace under ``jit`` and ``vmap``.
"""

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.orderers.base import chord_along_ordering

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
    if n == 0:
        pytest.skip("fits in init: no steps to split")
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
    if name == "ridge":
        pytest.skip("a RidgeState holds a backbone, nothing per tracer")
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = _fit(orderer, pos, vel)
    new_pos, new_vel = _arc(37)
    with pytest.raises(ValueError, match=r"orderer\.params"):
        orderer.project(state, new_pos, new_vel)
    if name != "mst":  # an MST fits in init, so its step ignores the data
        with pytest.raises(ValueError, match=r"orderer\.params"):
            orderer.step(state, new_pos, new_vel)
    # params forgets the tracers, so it takes other data.
    other = orderer.project(orderer.params(state), new_pos, new_vel)
    assert other.indices.shape == (37,)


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
    """``init``, ``run``, ``step`` and ``project`` each vmap, not only in ``order``."""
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
    # step, and projecting params, batch too.
    stepped = jax.vmap(lambda s, q, p: orderer.step(s, q, p)[0])(states, pos, vel)
    chords = jax.vmap(lambda s, q, p: orderer.project(orderer.params(s), q, p).chord)(
        states, pos, vel
    )
    for i, (q, p) in enumerate(arcs):
        state = _fit(orderer, q, p)
        one, _ = orderer.step(state, q, p)
        for a, b in zip(
            jax.tree.leaves(one),
            jax.tree.leaves(jax.tree.map(lambda x, i=i: x[i], stepped)),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
        want = orderer.project(orderer.params(state), q, p).chord
        assert want is not None
        assert chords is not None  # for mypy: the vmapped chord is an array
        np.testing.assert_allclose(
            chords[i],
            want,
            rtol=1e-4,
            atol=1e-5,
            equal_nan=True,
        )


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


@pytest.mark.parametrize("name", ["mst", "ridge"])
def test_run_leaves_an_init_fit_state_unchanged(name):
    """MST and Ridge are fitted in ``init``: ``run`` for any count is a no-op."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    other, other_vel = _arc(shift=2.0)
    state = orderer.init(None, pos, vel)
    for steps, data in ((3, (pos, vel)), (60, (pos, vel)), (3, (other, other_vel))):
        ran, info = orderer.run(state, *data, steps)
        for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(ran), strict=True):
            np.testing.assert_array_equal(a, b)
        assert info.step.shape == (steps,)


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
    assert bool(jnp.any(grad != 0.0))
    # The loss skips the unvisited NaN chords; it must not skip a visited one.
    state = walk.init(None, pos, vel)
    state, _ = walk.run(state, pos, vel, 2)
    chord = walk.project(state, pos, vel).chord
    assert chord is not None  # for mypy
    assert bool(jnp.all(jnp.isfinite(chord[:3])))
    assert bool(jnp.all(jnp.isnan(chord[3:])))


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
    # Chained after a velocity-aware MST, the scale is derived from the data:
    # it converts a velocity into a length, so doubling every velocity halves it.
    fast = {c: 2.0 * v for c, v in vel.items()}
    fast_state = som.init(None, pos, fast, prior=prior)
    assert float(state.metric_scale) > 0.0
    np.testing.assert_allclose(
        float(fast_state.metric_scale), float(state.metric_scale) / 2.0, rtol=1e-3
    )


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
    with pytest.raises(ValueError, match="`prior` is not used by the default orderer"):
        pcf.order(pos, vel, prior=prior)


def test_orderers_with_static_config_hash():
    """Orderers with bare-number configuration hash."""
    for orderer in ORDERERS.values():
        hash(orderer)


def test_ridge_state_keeps_a_given_bandwidth_for_one_sample():
    """With one sample there is no ridge, but the state still reports ``bandwidth``."""
    ridge = pcf.orderers.RidgeOrderer(bandwidth=0.3)
    state = ridge.init(None, {"x": jnp.array([1.0])}, {"x": jnp.array([0.0])})
    assert float(state.bandwidth) == pytest.approx(0.3)


def test_ridge_state_bandwidth_is_nan_when_nothing_was_estimated():
    """One sample and no bandwidth given: the state does not invent a width."""
    state = pcf.orderers.RidgeOrderer().init(
        None, {"x": jnp.array([1.0])}, {"x": jnp.array([0.0])}
    )
    assert bool(jnp.isnan(state.bandwidth))


def test_walk_step_counts_have_one_dtype_under_x64():
    """``run`` with 0 steps, ``run`` with some and ``step`` all return int32."""
    pos, vel = _arc()
    walk = pcf.orderers.LocalFlowOrderer(metric_scale=0.5)
    with jax.enable_x64(new_val=True):
        state = walk.init(None, pos, vel)
        dtypes = {
            walk.run(state, pos, vel, 0)[1].step.dtype,
            walk.run(state, pos, vel, 4)[1].step.dtype,
            walk.step(state, pos, vel)[1].step.dtype,
        }
    assert dtypes == {jnp.dtype("int32")}


def test_som_step_refuses_a_nan_velocity():
    """``step`` checks velocities as ``init`` and ``project`` do."""
    pos, vel = _arc()
    som = pcf.orderers.SOMOrderer(
        n_prototypes=8,
        n_epochs=4,
        metric=pcf.metrics.FullPhaseSpaceDistanceMetric(),
        metric_scale=0.5,
    )
    state = som.init(None, pos, vel)
    bad = {k: v.at[3].set(jnp.nan) for k, v in vel.items()}
    with pytest.raises(ValueError, match="NaN"):
        som.step(state, pos, bad)


def test_run_refuses_a_negative_count(name):
    """A negative ``num_steps`` gives one clear error for every orderer."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.init(None, pos, vel)
    with pytest.raises(ValueError, match="non-negative"):
        orderer.run(state, pos, vel, -1)


def test_run_takes_a_numpy_integer():
    """``num_steps`` may be a numpy integer, as from ``np.arange``."""
    walk = ORDERERS["walk"]
    pos, vel = _arc()
    state = walk.init(None, pos, vel)
    _, info = walk.run(state, pos, vel, np.int64(3))
    assert info.step.shape == (3,)


def test_ridge_project_grad_through_a_coincident_backbone():
    """Gradients through a degenerate (coincident) backbone are finite, not NaN."""
    ridge = pcf.orderers.RidgeOrderer(bandwidth=0.3)
    q = {"x": jnp.zeros(6), "y": jnp.zeros(6)}
    state = ridge.init(None, q, q)
    pos, vel = _arc()

    def total(vertices):
        bb = dataclasses.replace(state.backbone, vertices=vertices)
        new = dataclasses.replace(state, backbone=bb)
        chord = ridge.project(new, pos, vel).chord
        assert chord is not None
        return jnp.sum(chord)

    grads = jax.grad(total)(state.backbone.vertices)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))


def test_walk_run_of_zero_steps_still_validates():
    """``run`` with 0 steps checks the data as any other count does."""
    walk = ORDERERS["walk"]
    pos, vel = _arc()
    state = walk.init(None, pos, vel)
    bad = {**vel, "x": vel["x"].at[3].set(jnp.nan)}
    with pytest.raises(ValueError, match="NaN"):
        walk.run(state, pos, bad, 0)
    new_pos, new_vel = _arc(37)
    with pytest.raises(ValueError, match=r"orderer\.params"):
        walk.run(state, new_pos, new_vel, 0)


def test_a_nan_position_shows_in_the_chord():
    """A visited NaN position gives a NaN chord, not a silent zero-length step."""
    pos = {"x": jnp.array([0.0, 1.0, jnp.nan, 3.0, 4.0]), "y": jnp.zeros(5)}
    chord = chord_along_ordering(pos, jnp.arange(5))
    assert not bool(jnp.isnan(chord[1]))
    assert bool(jnp.all(jnp.isnan(chord[2:])))


@pytest.mark.parametrize("name", ["som", "mst|som"])
def test_zero_steps_validate_the_data_for_a_stepping_orderer(name):
    """``run`` with 0 steps refuses data of another size, as 1 step does."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.init(None, pos, vel)
    new_pos, new_vel = _arc(37)
    for count in (0, 1):
        with pytest.raises(ValueError, match=r"orderer\.params"):
            orderer.run(state, new_pos, new_vel, count)


def test_mst_chord_gradient_in_positions_through_order_and_project():
    """The ``jax.md`` claim: a gradient through ``order``, none through ``project``."""
    pos, vel = _arc()
    mst = ORDERERS["mst"]

    def through_order(x):
        chord = pcf.order({**pos, "x": x}, vel, mst).chord
        assert chord is not None  # for mypy
        return jnp.sum(chord)

    state = mst.init(None, pos, vel)
    # Every tracer is visited, so a plain sum is safe: a NaN chord would give a
    # NaN gradient and fail below, instead of reading as a zero gradient.

    def through_project(x):
        chord = mst.project(state, {**pos, "x": x}, vel).chord
        assert chord is not None  # for mypy
        return jnp.sum(chord)

    assert float(jnp.max(jnp.abs(jax.grad(through_order)(pos["x"])))) > 0
    assert float(jnp.max(jnp.abs(jax.grad(through_project)(pos["x"])))) == 0


def test_som_project_of_a_fitted_state_ignores_a_prior():
    """A state keeps the tracers it was fitted on; only ``params`` applies a prior."""
    pos, vel = _arc()
    som = ORDERERS["som"]
    state, _ = som.run(som.init(None, pos, vel), pos, vel, som.num_steps(60))
    unvisited = jnp.arange(60).at[jnp.array([7, 12, 40])].set(-1)
    prior = pcf.order(pos, vel, ORDERERS["mst"])
    prior = dataclasses.replace(prior, indices=unvisited)
    assert int(jnp.sum(som.project(state, pos, vel, prior=prior).indices >= 0)) == 60
    free = som.params(state)
    assert int(jnp.sum(som.project(free, pos, vel, prior=prior).indices >= 0)) == 57


def test_ridge_quantity_bandwidth_is_checked():
    """A Quantity bandwidth is validated like a bare one, and must be a length."""
    u = pytest.importorskip("unxt")
    UnitConversionError = pytest.importorskip("astropy.units").UnitConversionError
    q = {c: u.Q(jnp.asarray(v), "kpc") for c, v in _arc()[0].items()}
    p = {c: u.Q(jnp.asarray(v), "km/s") for c, v in _arc()[1].items()}
    meta = pcf.StateMetadata(usys=u.unitsystems.galactic)

    def order(bandwidth):
        orderer = pcf.orderers.RidgeOrderer(bandwidth=bandwidth)
        return pcf.order(q, p, orderer, metadata=meta)

    for bad in (u.Q(-1.0, "kpc"), u.Q(0.0, "kpc")):
        with pytest.raises(ValueError, match="bandwidth must be positive and finite"):
            order(bad)
    with pytest.raises(UnitConversionError, match="not convertible"):
        order(u.Q(1.0, "Myr"))
    # A valid length, in any unit, is the same bandwidth as the bare number.
    good = order(u.Q(1000.0, "pc"))
    pos, vel = _arc()
    bare = pcf.order(pos, vel, pcf.orderers.RidgeOrderer(bandwidth=1.0))
    np.testing.assert_allclose(np.asarray(good.indices), np.asarray(bare.indices))


def test_a_single_tracer_projects_to_its_place_on_the_backbone():
    """One tracer gets the chord it would get among others, not 0."""
    pos, vel = _arc()
    mst = ORDERERS["mst"]
    params = mst.params(mst.init(None, pos, vel))
    here = {"x": jnp.array([pos["x"][40]]), "y": jnp.array([pos["y"][40]])}
    there = {
        "x": jnp.array([pos["x"][40], pos["x"][41]]),
        "y": jnp.array([pos["y"][40], pos["y"][41]]),
    }
    v1 = {"x": jnp.array([vel["x"][40]]), "y": jnp.array([vel["y"][40]])}
    v2 = {"x": jnp.array(vel["x"][40:42]), "y": jnp.array(vel["y"][40:42])}
    alone = mst.project(params, here, v1).chord
    pair = mst.project(params, there, v2).chord
    assert alone is not None  # for mypy
    assert pair is not None  # for mypy
    assert float(alone[0]) > 0
    np.testing.assert_allclose(float(alone[0]), float(pair[0]))


def test_vmap_project_of_a_fitted_chain_state():
    """A fitted ``MST | SOM`` state projects batched data: the warning guard skips."""
    pos, vel = _arc()
    chain = ORDERERS["mst|som"]
    state = chain.init(None, pos, vel)
    state, _ = chain.run(state, pos, vel, chain.num_steps(N))
    shifted = {c: jnp.stack([v, v + 0.01]) for c, v in pos.items()}
    stacked_vel = {c: jnp.stack([v, v]) for c, v in vel.items()}
    out = jax.vmap(lambda q, p: chain.project(state, q, p))(shifted, stacked_vel)
    assert out.indices.shape == (2, N)


@pytest.mark.parametrize("name", ["mst", "ridge"])
def test_a_fit_on_one_tracer_projects_every_tracer_to_chord_zero(name):
    """A one-vertex backbone has no length, as the State docstrings say."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    one_q = {c: v[:1] for c, v in pos.items()}
    one_p = {c: v[:1] for c, v in vel.items()}
    state = orderer.params(orderer.init(None, one_q, one_p))
    chord = orderer.project(state, pos, vel).chord
    assert chord is not None  # for mypy
    np.testing.assert_array_equal(np.asarray(chord), 0.0)


@pytest.mark.parametrize("name", ["mst", "ridge"])
def test_run_leaves_a_fit_in_init_unchanged(name):
    """An orderer that fits in ``init`` has no steps: ``run`` returns its state."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.init(None, pos, vel)
    after, info = orderer.run(state, pos, vel, 3)
    for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(after), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert info.step.shape == (3,)


@pytest.mark.parametrize("name", ["mst", "ridge", "walk", "som"])
def test_project_refuses_other_position_keys(name):
    """A state fitted on x, y does not project data keyed a, b by position."""
    orderer = ORDERERS[name]
    pos, vel = _arc()
    state = orderer.params(orderer.init(None, pos, vel))
    renamed = {"a": pos["y"], "b": pos["x"]}
    renamed_vel = {"a": vel["y"], "b": vel["x"]}
    with pytest.raises(ValueError, match="keys"):
        orderer.project(state, renamed, renamed_vel)


@pytest.mark.parametrize(
    "neighbors", [pcf.neighbors.BucketKDTree(), pcf.neighbors.SciPy()]
)
def test_a_single_tracer_breaks_a_tie_like_the_batch_on_a_flipped_backbone(neighbors):
    """On a lattice, a tracer midway between vertices gets the same chord alone."""
    i = np.arange(25)
    pos = {"x": jnp.asarray(i % 5, jnp.float32), "y": jnp.asarray(i // 5, jnp.float32)}
    vel = {
        c: jnp.asarray(np.gradient(np.asarray(v)), jnp.float32) for c, v in pos.items()
    }
    orderer = pcf.orderers.MSTOrderer(
        k=4, orient_by_velocity=True, on_disconnected="largest", neighbors=neighbors
    )
    state = orderer.init(None, pos, vel)
    assert bool(state.flipped)
    params = orderer.params(state)
    grid = np.arange(0.0, 4.01, 0.5)
    gx, gy = np.meshgrid(grid, grid)
    q = {
        "x": jnp.asarray(gx.ravel(), jnp.float32),
        "y": jnp.asarray(gy.ravel(), jnp.float32),
    }
    p = {c: jnp.ones(q["x"].shape[0], jnp.float32) for c in q}
    batch = orderer.project(params, q, p).chord
    assert batch is not None  # for mypy
    for j in range(q["x"].shape[0]):
        one_q = {c: v[j : j + 1] for c, v in q.items()}
        one_p = {c: v[j : j + 1] for c, v in p.items()}
        one = orderer.project(params, one_q, one_p).chord
        assert one is not None  # for mypy
        assert float(one[0]) == float(batch[j])


def test_walk_params_projection_of_integer_tracers_matches_float():
    """Integer tracers do not truncate the walk's float backbone."""
    k = jnp.arange(8.0)
    pos = {"x": 0.5 * k, "y": 0.3 * k}
    vel = {"x": jnp.ones(8), "y": jnp.ones(8)}
    walk = pcf.orderers.LocalFlowOrderer(metric_scale=1.0, start_idx=0)
    state = walk.init(None, pos, vel)
    state, _ = walk.run(state, pos, vel, walk.num_steps(8))
    params = walk.params(state)
    xi = jnp.array([3, 0, 2, 1, 4, 7, 5, 6], jnp.int32)
    yi = jnp.array([1, 0, 1, 0, 2, 2, 2, 3], jnp.int32)
    ints = {"x": xi, "y": yi}
    floats = {"x": xi.astype(jnp.float32), "y": yi.astype(jnp.float32)}
    vint = {"x": jnp.ones(8, jnp.int32), "y": jnp.ones(8, jnp.int32)}
    vfloat = {"x": jnp.ones(8), "y": jnp.ones(8)}
    got = walk.project(params, ints, vint).chord
    want = walk.project(params, floats, vfloat).chord
    assert got is not None  # for mypy
    assert want is not None  # for mypy
    np.testing.assert_allclose(np.asarray(got), np.asarray(want))


def test_a_plain_mapping_works_as_metadata():
    """``metadata`` may be a plain dict, as ``{}`` or ``{"usys": ...}``."""
    u = pytest.importorskip("unxt")
    orderer = pcf.orderers.MSTOrderer()
    pos, vel = _arc(12)
    want = orderer.init(None, pos, vel, metadata=pcf.StateMetadata())
    assert (
        orderer.project(
            orderer.init(None, pos, vel, metadata={}), pos, vel, metadata={}
        ).indices.tolist()
        == orderer.project(want, pos, vel).indices.tolist()
    )
    q = {c: u.Q(v, "kpc") for c, v in pos.items()}
    p = {c: u.Q(v, "km/s") for c, v in vel.items()}
    usys = u.unitsystems.galactic
    as_dict = pcf.order(q, p, orderer, metadata={"usys": usys})
    as_meta = pcf.order(q, p, orderer, metadata=pcf.StateMetadata(usys=usys))
    assert as_dict.indices.tolist() == as_meta.indices.tolist()


def test_equal_orderers_are_equal_and_hash_alike():
    a = pcf.orderers.LocalFlowOrderer(metric_scale=1.0)
    b = pcf.orderers.LocalFlowOrderer(metric_scale=1.0)
    assert a == b
    assert hash(a) == hash(b)
    assert pcf.strats.KDTree(k=5) != pcf.strats.KDTree(k=6)
    assert pcf.strats.KDTree(k=5) != pcf.strats.BruteForce()


def test_ridge_bandwidth_may_be_traced():
    pos, vel = _arc(30)

    def total(bw):
        return jnp.sum(
            pcf.order(pos, vel, pcf.orderers.RidgeOrderer(bandwidth=bw)).chord
        )

    assert jnp.isfinite(jax.jit(total)(0.3))
    assert float(jax.jit(total)(0.3)) == pytest.approx(float(total(0.3)))
    with pytest.raises(ValueError, match="scalar"):
        jax.jit(total)(jnp.ones(2))


@pytest.mark.parametrize("name", ["walk", "mst"])
def test_the_chord_does_not_overflow_at_kpc_in_metres(name):
    """Lengths near 1e20 (kpc in metres) square past float32's maximum."""
    big = 3.086e20
    pos, vel = _arc(40)
    orderer = {
        "walk": pcf.orderers.LocalFlowOrderer(metric_scale=big),
        "mst": pcf.orderers.MSTOrderer(jump_cap=3.0 * big),
    }[name]
    unit = pcf.order(
        pos,
        vel,
        orderer.__class__()
        if name == "mst"
        else pcf.orderers.LocalFlowOrderer(metric_scale=1.0),
    )
    scaled = pcf.order({k: v * big for k, v in pos.items()}, vel, orderer)
    assert bool(jnp.all(jnp.isfinite(scaled.chord)))
    np.testing.assert_allclose(
        np.asarray(scaled.chord), np.asarray(unit.chord) * big, rtol=1e-4
    )


def test_a_strategy_with_an_array_setting_still_hashes_and_compares():
    class Weighted(pcf.strats.BruteForce):
        def __init__(self, w):
            self.w = w

    w = jnp.arange(3.0)
    assert hash(Weighted(w)) == hash(Weighted(w))
    assert Weighted(w) == Weighted(w)
    assert Weighted(w) != Weighted(jnp.arange(3.0))  # no elementwise ``==``: identity
    assert Weighted(w) != pcf.strats.BruteForce()
