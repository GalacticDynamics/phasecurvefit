"""Public entry points under `jit`: `fit_track`, `bootstrap_track`, the orderers."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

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


def test_ridge_raises_a_clear_error_under_jit():
    with pytest.raises(TypeError, match="cannot be traced"):
        jax.jit(lambda q, p: pcf.order(q, p, pcf.orderers.RidgeOrderer()))(POS, VEL)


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
