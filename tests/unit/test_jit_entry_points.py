"""Public entry points under `jit`: `TrackPipeline.fit`, `bootstrap`, the orderers."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.extend.source_info_util import summarize

import phasecurvefit as pcf

N = 40
# An arc, so no component is constant. A constant velocity component has zero
# spread, and `StandardScalerNormalizer` then divides its last-ulp rounding by
# 1e-8: an O(1) feature that differs between the eager and the compiled fit.
ANG = jnp.linspace(0.0, 2.5, N)
POS = {"x": 5.0 * jnp.cos(ANG), "y": 5.0 * jnp.sin(ANG)}
VEL = {"x": -jnp.sin(ANG), "y": jnp.cos(ANG)}


@pytest.mark.parametrize(
    "orderer",
    [
        pcf.orderers.MSTOrderer(),
        pcf.orderers.SOMOrderer(),
        pcf.orderers.LocalFlowOrderer(),
        pcf.orderers.MSTOrderer() | pcf.orderers.SOMOrderer(),
    ],
    ids=["mst", "som", "localflow", "mst|som"],
)
def test_order_traces_and_matches_eager(orderer):
    eager = pcf.order(POS, VEL, orderer)
    traced = jax.jit(lambda q, p: pcf.order(q, p, orderer))(POS, VEL)
    assert jnp.array_equal(traced.indices, eager.indices)


def test_default_orderer_traces():
    out = jax.jit(pcf.order)(POS, VEL)
    assert out.indices.shape == (N,)


def test_ridge_traces_and_matches_eager():
    orderer = pcf.orderers.RidgeOrderer()
    eager = pcf.order(POS, VEL, orderer)
    traced = jax.jit(lambda q, p: pcf.order(q, p, orderer))(POS, VEL)
    assert jnp.array_equal(traced.indices, eager.indices)
    assert jnp.allclose(traced.chord, eager.chord, atol=1e-5)


TRAINER = pcf.nn.TrackTrainer()
PLAN = pcf.nn.Plan(encoder=20, decoder=20, joint=20)


def _fit_track(q, p, key, /, *, trainer=TRAINER, plan=PLAN, **kw):
    """``(ordering, result, losses)`` of a pipeline fit, as ``fit_track`` returned."""
    pipe = pcf.TrackPipeline(trainer=trainer, plan=plan)
    state, info = pipe.fit(key, q, p, **kw)
    return pipe.project(state, q, p), pipe.result(state, q, p), info.train.loss


def _fit(q, p, key):
    return _fit_track(q, p, key)


def test_pipeline_fit_traces_and_matches_eager():
    key = jax.random.key(0)
    _, eager, _ = _fit(POS, VEL, key)
    _, traced, _ = eqx.filter_jit(_fit)(POS, VEL, key)
    assert jnp.allclose(traced.membership_prob, eager.membership_prob, atol=1e-4)
    # The members are the samples past the 0.5 threshold; rounding may flip one
    # that sits on it, so compare the rest.
    clear = jnp.abs(eager.membership_prob - 0.5) > 1e-3
    for res in (traced, eager):
        picked = (
            jnp.zeros(clear.shape, bool)
            .at[jnp.where(res.indices >= 0, res.indices, 0)]
            .max(res.indices >= 0)
        )
        assert jnp.array_equal(picked[clear], (eager.membership_prob >= 0.5)[clear])
    assert jnp.allclose(traced.gamma, eager.gamma, atol=1e-4)
    for a, b in zip(traced.track_range, eager.track_range, strict=True):
        assert jnp.isfinite(a)
        assert jnp.allclose(a, b, atol=1e-2)
    lo, hi = traced.track_range
    assert traced.gamma_range[0] <= lo < hi <= traced.gamma_range[1]
    track = traced(jnp.linspace(lo, hi, 5))
    assert all(jnp.isfinite(v).all() for v in track.values())


def test_bootstrap_traces():
    key = jax.random.key(1)

    def run(q, p, k):
        pipe = pcf.TrackPipeline(trainer=TRAINER, plan=PLAN)
        return pcf.bootstrap(pipe, k, q, p, n_samples=2)

    eager = run(POS, VEL, key)
    out = eqx.filter_jit(run)(POS, VEL, key)
    floats = jax.tree.leaves(eqx.filter(out, eqx.is_inexact_array))
    assert floats
    assert all(jnp.isfinite(x).all() for x in floats)
    # The same ensemble as the eager call, compared on each fit's track range.
    # Trained weights are left out: float rounding differs between the eager and
    # compiled runs, and training amplifies it.
    assert len(out.members) == len(eager.members)
    for got, want in zip(
        (out.reference, *out.members), (eager.reference, *eager.members), strict=True
    ):
        assert jnp.allclose(
            jnp.stack(got.track_range), jnp.stack(want.track_range), atol=1e-2
        )


def test_pipeline_fit_traces_with_quantities():
    """Quantity tracers go through a traced fit and give the eager track range."""
    u = pytest.importorskip("unxt")
    q = {"x": u.Quantity(POS["x"], "kpc"), "y": u.Quantity(POS["y"], "kpc")}
    p = {"x": u.Quantity(VEL["x"], "km/s"), "y": u.Quantity(VEL["y"], "km/s")}
    meta = pcf.StateMetadata(usys=u.unitsystems.galactic)

    def run(q, p, key):
        return _fit_track(q, p, key, metadata=meta)

    key = jax.random.key(0)
    _, eager, _ = run(q, p, key)
    _, traced, _ = eqx.filter_jit(run)(q, p, key)
    assert jnp.allclose(
        jnp.stack(traced.track_range), jnp.stack(eager.track_range), atol=1e-2
    )


@pytest.mark.parametrize("epochs", [1, 10])
def test_pipeline_fit_traces_with_a_mixture_membership(epochs):
    """The membership option, with its derived background density, traces too.

    One epoch per stage takes the width ceiling's other branch (``start``).
    """
    trainer = pcf.nn.TrackTrainer(membership=pcf.nn.MixtureMembershipConfig())
    plan = pcf.nn.Plan(encoder=epochs, decoder=epochs, joint=epochs)

    def run(q, p, key):
        return _fit_track(q, p, key, trainer=trainer, plan=plan)

    key = jax.random.key(0)
    _, eager, _ = run(POS, VEL, key)
    _, traced, _ = eqx.filter_jit(run)(POS, VEL, key)
    assert jnp.allclose(
        jnp.stack(traced.track_range), jnp.stack(eager.track_range), atol=1e-2
    )
    # The width ceiling the fit ended with is an array leaf, equal in both.
    assert traced.model.width.sigma_max == eager.model.width.sigma_max


# --- no host callbacks on the traced path -----------------------------------


def _subjaxprs(eqn, /):
    """Yield the jaxprs an equation carries (branches, bodies), closed or open."""
    for v in eqn.params.values():
        for x in v if isinstance(v, (list, tuple)) else (v,):
            if hasattr(x, "eqns"):
                yield x
            elif hasattr(getattr(x, "jaxpr", None), "eqns"):
                yield x.jaxpr


def _callbacks(jaxpr, /, *, in_cond=False):
    """List the host callbacks in ``jaxpr`` that run on a successful call.

    ``eqx.error_if`` puts a ``pure_callback`` on the *failing* branch of a
    ``cond``, which a call whose checks pass never takes. Those are not counted:
    a ``pure_callback`` made by ``equinox/_errors.py`` *and* sitting under a
    ``cond``. Any ``debug_callback`` or ``io_callback``, and any other
    ``pure_callback`` (from another file, or from Equinox outside a ``cond``), is
    counted. Under ``vmap`` the branch is still never taken on a passing call:
    Equinox reduces a batched predicate to one scalar (``unvmap_any``) first, so
    the ``cond`` is not turned into a ``select``.
    """
    found = []
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        # ``\`` on Windows, so compare on ``/``.
        where = summarize(eqn.source_info).replace("\\", "/")
        is_error_branch = in_cond and "equinox/_errors.py" in where
        if name in ("debug_callback", "io_callback") or (
            name == "pure_callback" and not is_error_branch
        ):
            found.append(name)
        for sub in _subjaxprs(eqn):
            found += _callbacks(sub, in_cond=in_cond or name == "cond")
    return found


def test_callback_walker_counts_a_pure_callback_under_a_cond():
    """A callback on the normal path counts, even inside a ``cond``."""

    def f(x):
        host = lambda y: y
        return jax.lax.cond(
            x > 0,
            lambda: jax.pure_callback(host, jax.ShapeDtypeStruct((), x.dtype), x),
            lambda: x,
        )

    assert _callbacks(jax.make_jaxpr(f)(1.0).jaxpr) == ["pure_callback"]


def test_callback_walker_exempts_an_equinox_error_check():
    """An ``eqx.error_if`` check is not a callback on a passing call."""

    def f(x):
        return eqx.error_if(x, x < -1, "negative")

    assert _callbacks(jax.make_jaxpr(f)(1.0).jaxpr) == []


def test_order_has_no_host_callbacks():
    jaxpr = jax.make_jaxpr(pcf.order)(POS, VEL)
    assert _callbacks(jaxpr.jaxpr) == []


FIT_PLAN = pcf.nn.Plan(encoder=2, decoder=2, joint=2)


def _fit_options(membership=None, /):
    """Return the ``_fit_track`` options of a two-epoch-per-phase fit."""
    return {"trainer": pcf.nn.TrackTrainer(membership=membership), "plan": FIT_PLAN}


def test_pipeline_fit_has_no_host_callbacks():
    """A traced fit adds no callback (no progress bar, no host check)."""
    opts = _fit_options()
    jaxpr, *_ = eqx.filter_make_jaxpr(lambda q, p, k: _fit_track(q, p, k, **opts))(
        POS, VEL, jax.random.key(0)
    )
    assert _callbacks(jaxpr.jaxpr) == []


def test_pipeline_fit_vmapped_has_no_host_callbacks():
    """A batched fit adds no callback either: its error branches stay a ``cond``."""
    opts = _fit_options()
    keys = jax.random.split(jax.random.key(0), 2)
    jaxpr, *_ = eqx.filter_make_jaxpr(
        eqx.filter_vmap(lambda k: _fit_track(POS, VEL, k, **opts))
    )(keys)
    assert _callbacks(jaxpr.jaxpr) == []


def test_bootstrap_has_no_host_callbacks():
    opts = _fit_options()
    jaxpr, *_ = eqx.filter_make_jaxpr(
        lambda q, p, k: pcf.bootstrap(pcf.TrackPipeline(**opts), k, q, p, n_samples=2)
    )(POS, VEL, jax.random.key(0))
    assert _callbacks(jaxpr.jaxpr) == []


# --- vmap -------------------------------------------------------------------

MEMBERSHIPS = [
    pytest.param(None, id="plain"),
    pytest.param(pcf.nn.MixtureMembershipConfig(), id="membership"),
]


def _check_batch(out, n, /):
    """Check a batch of ``n`` fits: finite throughout, each with its own track."""
    _, res, _ = out
    assert res.gamma.shape == (n, N)
    floats = jax.tree.leaves(eqx.filter(out, eqx.is_inexact_array))
    assert all(jnp.isfinite(x).all() for x in floats)
    lo, hi = res.track_range
    assert lo.shape == (n,)
    assert hi.shape == (n,)
    assert jnp.all(res.gamma_range[0] <= lo)
    assert jnp.all(lo < hi)


@pytest.mark.heavy
@pytest.mark.parametrize("membership", MEMBERSHIPS)
def test_pipeline_fit_vmaps_over_keys(membership):
    opts = _fit_options(membership)
    keys = jax.random.split(jax.random.key(0), 2)

    def run(k):
        return _fit_track(POS, VEL, k, **opts)

    out = eqx.filter_vmap(run)(keys)
    _check_batch(out, 2)
    # Each lane is the fit its key gives on its own.
    _, one, _ = run(keys[1])
    assert jnp.allclose(out[1].gamma[1], one.gamma, atol=1e-3)


@pytest.mark.heavy
@pytest.mark.parametrize("membership", MEMBERSHIPS)
def test_pipeline_fit_vmaps_over_bootstrap_resamples(membership):
    """Resamples of the data, stacked on a leading axis, fit in one program."""
    opts = _fit_options(membership)
    key = jax.random.key(0)
    draws = jax.random.randint(jax.random.key(5), (2, N), 0, N)

    def run(rows):
        q = {k: v[rows] for k, v in POS.items()}
        p = {k: v[rows] for k, v in VEL.items()}
        return _fit_track(q, p, key, **opts)

    _check_batch(eqx.filter_vmap(run)(draws), 2)


@pytest.mark.heavy
def test_bootstrap_vmaps_over_keys():
    opts = _fit_options()
    keys = jax.random.split(jax.random.key(1), 2)

    def run(k):
        return pcf.bootstrap(pcf.TrackPipeline(**opts), k, POS, VEL, n_samples=2)

    out = eqx.filter_vmap(run)(keys)
    floats = jax.tree.leaves(eqx.filter(out, eqx.is_inexact_array))
    assert all(jnp.isfinite(x).all() for x in floats)
    assert out.reference.gamma.shape == (2, N)
