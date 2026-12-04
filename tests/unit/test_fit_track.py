"""Tests for ``pcf.fit_track``, the one-call order+refine+train convenience path."""

import jax
import jax.numpy as jnp
import pytest

import phasecurvefit as pcf


def _arc_with_far_pair():
    """Build a half-circle arc of 80 tracers plus two interlopers past its tip.

    The interlopers (indices 80 and 81) sit beyond the tip at (-5, 0).
    """
    ang = jnp.linspace(0.0, jnp.pi, 80)
    far = jnp.asarray([[-9.0, 4.0], [-8.5, 6.0]])  # beyond the tip at (-5, 0)
    pos = {
        "x": jnp.concatenate([5 * jnp.cos(ang), far[:, 0]]),
        "y": jnp.concatenate([5 * jnp.sin(ang), far[:, 1]]),
    }
    vel = {
        "x": jnp.concatenate([-jnp.sin(ang), jnp.zeros(2)]),
        "y": jnp.concatenate([jnp.cos(ang), jnp.ones(2)]),
    }
    return pos, vel


def test_fit_track_exists():
    assert callable(pcf.fit_track)


def test_runs_all_three_steps(fast_config, arc):
    """Ordering, model build, and training all actually ran."""
    pos, vel, _ = arc(n=30)
    cfg = fast_config()
    ordering, fitted, losses = pcf.fit_track(
        pos, vel, key=jax.random.key(0), n_prototypes=8, training_config=cfg
    )
    assert isinstance(ordering, pcf.orderers.OrderingResult)
    assert isinstance(fitted, pcf.nn.AutoencoderResult)
    assert losses.shape == (cfg.n_epochs,)
    assert jnp.all(jnp.isfinite(losses))


def test_ordering_result_matches_default_pipeline_alone(fast_config, arc):
    """The ordering step is not silently different from calling it directly."""
    pos, vel, _ = arc(n=30)
    direct = pcf.orderers.default_pipeline(
        pos, vel, n_prototypes=8, outlier_mixture=pcf.som.SOMMixture()
    )
    ordering, _fitted, _losses = pcf.fit_track(
        pos, vel, key=jax.random.key(0), n_prototypes=8, training_config=fast_config()
    )
    assert jnp.array_equal(ordering.indices, direct.indices)
    assert ordering.gamma_range == direct.gamma_range


@pytest.mark.parametrize("mix", [None, pcf.som.SOMMixture(background_inflate=2.0)])
def test_outlier_mixture_is_passed_to_the_pipeline(fast_config, arc, mix):
    """``outlier_mixture`` orders as the default pipeline given it."""
    pos, vel, _ = arc(n=30)
    direct = pcf.orderers.default_pipeline(
        pos, vel, n_prototypes=8, outlier_mixture=mix
    )
    ordering, _fitted, _losses = pcf.fit_track(
        pos,
        vel,
        key=jax.random.key(0),
        n_prototypes=8,
        outlier_mixture=mix,
        training_config=fast_config(),
    )
    assert jnp.array_equal(ordering.indices, direct.indices)


def test_interlopers_past_a_tip_are_left_out_of_the_ordering(fast_config):
    """Tracers far off the stream past its tip are not ordered.

    The outlier mixture is on by default. Without it, the ordering puts them at
    the end of the stream, which teaches the encoder to map them to the tip and
    bends the track out to them.
    """
    pos, vel = _arc_with_far_pair()
    plain = pcf.orderers.default_pipeline(pos, vel, n_prototypes=10)
    assert plain.indices[-2:].tolist() == [80, 81]

    ordering, _fitted, _losses = pcf.fit_track(
        pos,
        vel,
        key=jax.random.key(0),
        n_prototypes=10,
        training_config=fast_config(),
    )
    ordered = set(ordering.indices[ordering.indices >= 0].tolist())
    assert ordered.isdisjoint({80, 81})
    assert len(ordered) == 80


def test_falls_back_below_n_prototypes_and_still_trains(fast_config, arc):
    """Too few tracers for the SOM stage must not stop the pipeline overall.

    The MST-only fallback still hands train_autoencoder a valid result -- one
    with no SOM backbone of its own -- and training must adapt rather than
    assume the SOM ran.
    """
    pos, vel, _ = arc(n=10)
    ordering, fitted, losses = pcf.fit_track(
        pos,
        vel,
        key=jax.random.key(0),
        n_prototypes=15,
        training_config=fast_config(batch_size=5),
    )
    assert isinstance(ordering, pcf.orderers.OrderingResult)
    assert ordering.backbone_size is not None  # the MST stage alone ran
    assert jnp.all(jnp.isfinite(losses))
    assert fitted.model.normalizer.n_spatial_dims == len(pos)


def test_model_is_queryable(fast_config, arc):
    """The returned result's whole point: interpolate along the fitted track."""
    pos, vel, _ = arc(n=30)
    _ordering, fitted, _losses = pcf.fit_track(
        pos, vel, key=jax.random.key(0), n_prototypes=8, training_config=fast_config()
    )
    out = fitted(jnp.array(0.0))
    assert set(out) == set(pos)


def test_same_key_reproduces_the_fit(fast_config, arc):
    """The one top-level ``key`` argument must fully determine the result."""
    pos, vel, _ = arc(n=30)
    cfg = fast_config()
    key = jax.random.key(0)
    _o1, fitted1, _l1 = pcf.fit_track(
        pos, vel, key=key, n_prototypes=8, training_config=cfg
    )
    _o2, fitted2, _l2 = pcf.fit_track(
        pos, vel, key=key, n_prototypes=8, training_config=cfg
    )
    out1 = fitted1(jnp.array(0.0))["x"]
    out2 = fitted2(jnp.array(0.0))["x"]
    assert jnp.array_equal(out1, out2)


def test_interlopers_are_left_out_with_weights(fast_config):
    """The rejection works with weights, which clipping could not."""
    pos, vel = _arc_with_far_pair()
    ordering, _fitted, _losses = pcf.fit_track(
        pos,
        vel,
        key=jax.random.key(0),
        weights=jnp.ones(82).at[:40].set(2.0),
        n_prototypes=10,
        outlier_mixture=pcf.som.SOMMixture(),
        training_config=fast_config(),
    )
    ordered = set(ordering.indices[ordering.indices >= 0].tolist())
    assert ordered.isdisjoint({80, 81})
    assert len(ordered) == 80
