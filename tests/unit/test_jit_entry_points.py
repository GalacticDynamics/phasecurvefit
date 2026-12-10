"""Public entry points under `jit`: `fit_track`, `bootstrap_track`, the orderers."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.extend.source_info_util import summarize

import phasecurvefit as pcf

N = 40
T = jnp.linspace(0.0, 6.0, N)
POS = {"x": T, "y": jnp.sin(T)}
VEL = {"x": jnp.ones(N), "y": jnp.cos(T)}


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


def test_default_pipeline_traces():
    out = jax.jit(pcf.order)(POS, VEL)
    assert out.indices.shape == (N,)


def test_ridge_traces_and_matches_eager():
    orderer = pcf.orderers.RidgeOrderer()
    eager = pcf.order(POS, VEL, orderer)
    traced = jax.jit(lambda q, p: pcf.order(q, p, orderer))(POS, VEL)
    assert jnp.array_equal(traced.indices, eager.indices)
    assert jnp.allclose(traced.chord, eager.chord, atol=1e-5)


CFG = pcf.nn.TrainingConfig(
    n_epochs_encoder=20, n_epochs_decoder=20, n_epochs_both=20, show_pbar=False
)


def _fit(q, p, key):
    return pcf.fit_track(q, p, key=key, training_config=CFG)


def test_fit_track_traces_and_matches_eager():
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


def test_bootstrap_track_traces():
    key = jax.random.key(1)

    def run(q, p, k):
        return pcf.bootstrap_track(q, p, key=k, n_samples=2, training_config=CFG)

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


def test_fit_track_traces_with_quantities():
    """Quantity tracers go through a traced fit and give the eager track range."""
    u = pytest.importorskip("unxt")
    q = {"x": u.Quantity(POS["x"], "kpc"), "y": u.Quantity(POS["y"], "kpc")}
    p = {"x": u.Quantity(VEL["x"], "km/s"), "y": u.Quantity(VEL["y"], "km/s")}
    meta = pcf.StateMetadata(usys=u.unitsystems.galactic)

    def run(q, p, key):
        return pcf.fit_track(q, p, key=key, metadata=meta, training_config=CFG)

    key = jax.random.key(0)
    _, eager, _ = run(q, p, key)
    _, traced, _ = eqx.filter_jit(run)(q, p, key)
    assert jnp.allclose(
        jnp.stack(traced.track_range), jnp.stack(eager.track_range), atol=1e-2
    )


@pytest.mark.parametrize("epochs", [1, 10])
def test_fit_track_traces_with_a_mixture_membership(epochs):
    """The membership option, with its derived background density, traces too.

    One epoch per stage takes the width ceiling's other branch (``start``).
    """
    cfg = pcf.nn.TrainingConfig(
        n_epochs_encoder=epochs,
        n_epochs_decoder=epochs,
        n_epochs_both=epochs,
        membership=pcf.nn.MixtureMembershipConfig(),
        show_pbar=False,
    )

    def run(q, p, key):
        return pcf.fit_track(q, p, key=key, training_config=cfg)

    key = jax.random.key(0)
    _, eager, _ = run(POS, VEL, key)
    _, traced, _ = eqx.filter_jit(run)(POS, VEL, key)
    assert jnp.allclose(
        jnp.stack(traced.track_range), jnp.stack(eager.track_range), atol=1e-2
    )
    # The width ceiling the fit ended with is a static float, equal in both.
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


def _fit_cfg(**kw):
    return pcf.nn.TrainingConfig(
        n_epochs_encoder=2, n_epochs_decoder=2, n_epochs_both=2, **kw
    )


@pytest.mark.parametrize("show_pbar", [None, False])
def test_fit_track_has_no_host_callbacks(show_pbar):
    """The default (``show_pbar=None``) adds no progress-bar callback when traced."""
    cfg = _fit_cfg(show_pbar=show_pbar)
    jaxpr, *_ = eqx.filter_make_jaxpr(
        lambda q, p, k: pcf.fit_track(q, p, key=k, training_config=cfg)
    )(POS, VEL, jax.random.key(0))
    assert _callbacks(jaxpr.jaxpr) == []


def test_fit_track_vmapped_has_no_host_callbacks():
    """A batched fit adds no callback either: its error branches stay a ``cond``."""
    cfg = _fit_cfg()
    keys = jax.random.split(jax.random.key(0), 2)
    jaxpr, *_ = eqx.filter_make_jaxpr(
        eqx.filter_vmap(lambda k: pcf.fit_track(POS, VEL, key=k, training_config=cfg))
    )(keys)
    assert _callbacks(jaxpr.jaxpr) == []


def test_bootstrap_track_has_no_host_callbacks():
    cfg = _fit_cfg()
    jaxpr, *_ = eqx.filter_make_jaxpr(
        lambda q, p, k: pcf.bootstrap_track(
            q, p, key=k, n_samples=2, training_config=cfg
        )
    )(POS, VEL, jax.random.key(0))
    assert _callbacks(jaxpr.jaxpr) == []


def test_show_pbar_true_still_adds_its_callback_when_traced():
    """The bar is on request only; this keeps the walker above honest."""
    cfg = _fit_cfg(show_pbar=True)
    jaxpr, *_ = eqx.filter_make_jaxpr(
        lambda q, p, k: pcf.fit_track(q, p, key=k, training_config=cfg)
    )(POS, VEL, jax.random.key(0))
    assert "debug_callback" in _callbacks(jaxpr.jaxpr)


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
def test_fit_track_vmaps_over_keys(membership):
    cfg = _fit_cfg(show_pbar=False, membership=membership)
    keys = jax.random.split(jax.random.key(0), 2)

    def run(k):
        return pcf.fit_track(POS, VEL, key=k, training_config=cfg)

    out = eqx.filter_vmap(run)(keys)
    _check_batch(out, 2)
    # Each lane is the fit its key gives on its own.
    _, one, _ = run(keys[1])
    assert jnp.allclose(out[1].gamma[1], one.gamma, atol=1e-3)


@pytest.mark.heavy
@pytest.mark.parametrize("membership", MEMBERSHIPS)
def test_fit_track_vmaps_over_bootstrap_resamples(membership):
    """Resamples of the data, stacked on a leading axis, fit in one program."""
    cfg = _fit_cfg(show_pbar=False, membership=membership)
    key = jax.random.key(0)
    draws = jax.random.randint(jax.random.key(5), (2, N), 0, N)

    def run(rows):
        q = {k: v[rows] for k, v in POS.items()}
        p = {k: v[rows] for k, v in VEL.items()}
        return pcf.fit_track(q, p, key=key, training_config=cfg)

    _check_batch(eqx.filter_vmap(run)(draws), 2)


@pytest.mark.heavy
def test_bootstrap_track_vmaps_over_keys():
    cfg = _fit_cfg(show_pbar=False)
    keys = jax.random.split(jax.random.key(1), 2)

    def run(k):
        return pcf.bootstrap_track(POS, VEL, key=k, n_samples=2, training_config=cfg)

    out = eqx.filter_vmap(run)(keys)
    floats = jax.tree.leaves(eqx.filter(out, eqx.is_inexact_array))
    assert all(jnp.isfinite(x).all() for x in floats)
    assert out.reference.gamma.shape == (2, N)
