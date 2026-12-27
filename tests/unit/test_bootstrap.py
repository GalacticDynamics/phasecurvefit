"""Tests for ``pcf.bootstrap`` and ``pcf.TrackEnsemble``."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phasecurvefit as pcf


def _arc40():
    rng = np.random.default_rng(0)
    ang = jnp.linspace(0.0, jnp.pi, 40)
    pos = {
        "x": 5.0 * jnp.cos(ang) + rng.normal(0, 0.1, 40),
        "y": 5.0 * jnp.sin(ang) + rng.normal(0, 0.1, 40),
    }
    vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    return pos, vel


@pytest.fixture(scope="module")
def ensemble(fast_pipeline):
    pos, vel = _arc40()
    return pcf.bootstrap(fast_pipeline(), jax.random.key(0), pos, vel, n_samples=3)


def _gamma(ens, n=7):
    lo, hi = ens.reference.track_range
    return jnp.linspace(lo, hi, n)


def test_makes_reference_and_members(ensemble):
    assert isinstance(ensemble, pcf.TrackEnsemble)
    assert isinstance(ensemble.reference, pcf.nn.TrackResult)
    assert len(ensemble.members) == 3


def test_members_differ(ensemble):
    """Each member is fitted to its own resample, so the tracks differ."""
    g = jnp.array([0.0])
    a = ensemble.members[0].model.decode(g)["x"]
    b = ensemble.members[1].model.decode(g)["x"]
    assert not jnp.allclose(a, b)


def test_offsets_shape(ensemble):
    assert ensemble.offsets(_gamma(ensemble)).shape == (3, 7, 2)


def test_offsets_are_perpendicular_to_the_reference(ensemble):
    g = _gamma(ensemble)
    d = ensemble.offsets(g)

    def stack(q):
        return jnp.stack([q["x"], q["y"]], -1)

    ref = ensemble.reference.model.decode
    t = jax.vmap(jax.jacfwd(lambda x: stack(ref(x))))(g)
    t = t / jnp.linalg.norm(t, axis=-1, keepdims=True)
    along = jnp.sum(d * t[None], axis=-1)
    assert jnp.allclose(jnp.nan_to_num(along), 0.0, atol=1e-5)


def test_reference_as_its_own_member_has_zero_offset(ensemble):
    """Up to the spacing of the dense evaluation, a track is 0 from itself."""
    ens = pcf.TrackEnsemble(ensemble.reference, (ensemble.reference,))
    g = _gamma(ens)[1:-1]  # inside the ends, so the nearest point isn't an end
    assert jnp.nanmax(jnp.abs(ens.offsets(g))) < 1e-3
    assert jnp.all(ens.radius(g) < 1e-3)


def test_member_that_stops_short_gives_nan(ensemble):
    ref = ensemble.reference
    lo, hi = ref.track_range
    short = eqx.tree_at(lambda r: r.track_range, ref, (lo, lo + 0.5 * (hi - lo)))
    ens = pcf.TrackEnsemble(ref, (short,))
    d = ens.offsets(jnp.array([lo + 0.25 * (hi - lo), hi]))
    assert jnp.all(jnp.isfinite(d[0, 0]))
    assert jnp.all(jnp.isnan(d[0, 1]))


def test_radius_is_quantile_of_distance(ensemble):
    g = _gamma(ensemble)[1:-1]
    dist = jnp.linalg.norm(ensemble.offsets(g), axis=-1)
    r68 = ensemble.radius(g, 0.68)
    r95 = ensemble.radius(g, 0.95)
    assert r68.shape == (5,)
    full = jnp.all(jnp.isfinite(dist), axis=0)  # every member reaches
    assert jnp.allclose(r68[full], jnp.quantile(dist, 0.68, axis=0)[full])
    assert jnp.all(jnp.nan_to_num(r95 - r68) >= 0)


def test_radius_counts_members_that_stop_short_as_outside(ensemble):
    """With 2 of 3 members reaching a point, no 68% tube holds there."""
    ref = ensemble.reference
    lo, hi = ref.track_range
    short = eqx.tree_at(lambda r: r.track_range, ref, (lo, lo + 0.5 * (hi - lo)))
    ens = pcf.TrackEnsemble(ref, (ref, ref, short))
    g = jnp.array([lo + 0.25 * (hi - lo), lo + 0.9 * (hi - lo)])
    r = ens.radius(g, 0.68)
    assert jnp.isfinite(r[0])
    assert jnp.isnan(r[1])
    assert jnp.isfinite(ens.radius(g, 0.3)[1])


def test_from_params_applies_each_member_to_the_data(fast_pipeline):
    """``from_params`` gives one result per stacked member, on all the data."""
    pos, vel = _arc40()
    pipe = fast_pipeline(encoder=1, decoder=1, joint=1)
    ref, _ = pipe.fit(jax.random.key(0), pos, vel)
    members = eqx.filter_vmap(lambda k: pipe.params(pipe.fit(k, pos, vel)[0]))(
        jax.random.split(jax.random.key(1), 2)
    )
    ens = pcf.TrackEnsemble.from_params(pipe, members, pos, vel, reference=ref)
    assert len(ens.members) == 2
    assert ens.members[0].gamma.shape == (40,)
    one = pipe.params(pipe.fit(jax.random.split(jax.random.key(1), 2)[0], pos, vel)[0])
    np.testing.assert_allclose(
        ens.members[0].gamma, pipe.result(one, pos, vel).gamma, atol=1e-4
    )


def test_takes_position_errors_and_refuses_wrong_lengths(fast_pipeline):
    """Bootstrap runs with position errors and refuses errors of the wrong length."""
    pos, vel = _arc40()
    pipe = fast_pipeline(encoder=1, decoder=1, joint=1)
    err = {k: jnp.linspace(0.05, 0.2, 40) for k in pos}
    ens = pcf.bootstrap(
        pipe, jax.random.key(0), pos, vel, n_samples=2, position_errors=err
    )
    assert len(ens.members) == 2
    with pytest.raises(ValueError, match="one error per"):
        pcf.bootstrap(
            pipe,
            jax.random.key(0),
            pos,
            vel,
            n_samples=2,
            position_errors={k: jnp.full(39, 0.1) for k in pos},
        )


def test_n_samples_must_be_positive():
    pos = {"x": jnp.arange(10.0), "y": jnp.zeros(10)}
    vel = {"x": jnp.ones(10), "y": jnp.zeros(10)}
    with pytest.raises(ValueError, match="n_samples"):
        pcf.bootstrap(pcf.TrackPipeline(), jax.random.key(0), pos, vel, n_samples=0)


def test_quantity_inputs_give_quantity_offsets_and_radius(fast_pipeline):
    """Quantity tracers fit the same tracks as bare ones, with kpc offsets."""
    u = pytest.importorskip("unxt")
    rng = np.random.default_rng(0)
    ang = jnp.linspace(0.0, jnp.pi, 40)
    pos = {
        "x": 5.0 * jnp.cos(ang) + rng.normal(0, 0.1, 40),
        "y": 5.0 * jnp.sin(ang) + rng.normal(0, 0.1, 40),
    }
    vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}  # km/s
    pipe = fast_pipeline()
    key = jax.random.key(0)
    q_ens = pcf.bootstrap(
        pipe,
        key,
        {k: u.Q(v, "kpc") for k, v in pos.items()},
        {k: u.Q(v, "km/s") for k, v in vel.items()},
        n_samples=3,
        metadata=pcf.StateMetadata(usys=u.unitsystems.galactic),
    )
    # The bare run is in the galactic unit system: kpc and kpc/Myr.
    kpc_myr = u.Q(1.0, "km/s").ustrip("kpc/Myr")
    vel_bare = {k: v * kpc_myr for k, v in vel.items()}
    ens = pcf.bootstrap(pipe, key, pos, vel_bare, n_samples=3)

    g = _gamma(ens)[1:-1]
    d_q = q_ens.offsets(g)
    r_q = q_ens.radius(g, 0.3)  # low enough that one member stopping short is ok
    assert isinstance(d_q, u.Q)
    assert isinstance(r_q, u.Q)
    assert d_q.unit == u.unit("kpc")
    assert r_q.unit == u.unit("kpc")
    assert jnp.any(jnp.isfinite(r_q.ustrip("kpc")))
    # Equal up to float32 roundoff from the unit conversion, which can move a
    # member's nearest point on the 1000-point dense grid by one point.
    assert jnp.allclose(
        d_q.ustrip("kpc"), ens.offsets(g), rtol=1e-3, atol=5e-3, equal_nan=True
    )
    assert jnp.allclose(
        r_q.ustrip("kpc"), ens.radius(g, 0.3), rtol=1e-3, atol=5e-3, equal_nan=True
    )
