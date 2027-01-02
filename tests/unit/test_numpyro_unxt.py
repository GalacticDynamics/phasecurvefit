"""Tests for units in tracks and in NumPyro models under `unitful`."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

pytest.importorskip("numpyro")
pytest.importorskip("unxts.interop.numpyro")

import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, Predictive, init_to_median
from unxts.interop.numpyro import attach_units, unitful

import unxt as u

import phasecurvefit as pcf
import phasecurvefit.numpyro as pnp
from phasecurvefit.tracks import Frame, FunctionTrack, NNTrack, VelocityTie

GALACTIC = u.unitsystems.galactic  # kpc, Myr
G = jnp.linspace(-1.0, 1.0, 40)
V0 = 0.2  # kpc / Myr


def _circle(g):
    """Return a circle of 8 kpc at 0.2 kpc/Myr, in other units than the frame's."""
    x, y = 8 * jnp.cos(g), 8 * jnp.sin(g)
    vx, vy = -V0 * jnp.sin(g), V0 * jnp.cos(g)
    return (
        {"x": u.Q(1000 * x, "pc"), "y": u.Q(1000 * y, "pc")},
        {"x": u.Q(vx, "kpc/Myr"), "y": u.Q(vy, "kpc/Myr")},
    )


FRAME = Frame.from_data(*_circle(G), usys=GALACTIC)
TRACK = FunctionTrack(_circle, FRAME).with_width(u.Q(300.0, "pc"))
CIRCLE = TRACK.with_velocity_width(u.Q(10.0, "km/s"))


def _bare(x, unit):
    return u.ustrip(unit, x)


def test_frame_strips_and_attaches():
    """Quantities go in, in any unit, and come out in the unit system's."""
    q, p = _circle(G)
    w = FRAME.stack(q, p)
    assert type(w) is type(jnp.zeros(1))
    q2, p2 = FRAME.unstack(w)
    assert q2["x"].unit == u.unit("kpc")
    np.testing.assert_allclose(_bare(q2["x"], "pc"), _bare(q["x"], "pc"), atol=2e-2)
    np.testing.assert_allclose(_bare(p2["y"], "kpc/Myr"), V0 * jnp.cos(G), rtol=1e-4)


def test_frame_of_a_quantity_fit():
    """`pipe.track` of a Quantity fit has the fit's unit system and gives Quantities."""
    q, p = _circle(G)
    pipe = pcf.TrackPipeline(orderer=pcf.orderers.MSTOrderer())
    state = pipe.init(jr.key(0), q, p, metadata=pcf.StateMetadata(usys=GALACTIC))
    track = pipe.track(state)
    assert track.frame.usys == GALACTIC
    model = state.train.model
    np.testing.assert_allclose(
        track.frame.stack(q, p),
        jnp.concat(model.normalizer.transform(q, p), axis=1),
        atol=2e-5,
    )
    got, expected = track(G)["x"], pipe.result(state, q, p)(G)["x"]
    np.testing.assert_allclose(_bare(got, "kpc"), _bare(expected, "kpc"), rtol=1e-3)
    params = pipe.params(state).nn
    assert NNTrack.from_params(params, usys=GALACTIC).frame.usys == GALACTIC
    with pytest.raises(TypeError, match="no unit system"):
        NNTrack.from_params(params)


def test_widths_take_quantities():
    """Widths and errors convert, and one of the wrong dimension raises."""
    sigma = jnp.exp(CIRCLE.log_sigma(jnp.array(0.0)))
    np.testing.assert_allclose(sigma[:2], 0.3 / FRAME.q_scale, rtol=1e-5)
    kms = _bare(u.Q(10.0, "km/s"), "kpc/Myr")
    np.testing.assert_allclose(sigma[2:], kms / FRAME.p_scale, rtol=1e-5)
    np.testing.assert_allclose(
        TRACK.with_width(0.3).sigma, 0.3 / FRAME.q_scale, rtol=1e-5
    )
    with pytest.raises(Exception, match=r"convertible|dimension|unit"):
        TRACK.with_width(u.Q(1.0, "km/s"))


def test_quantity_needs_a_unit_system():
    """Quantities without a unit system raise."""
    with pytest.raises(TypeError, match="no unit system"):
        Frame.from_data(*_circle(G))
    with pytest.raises(ValueError, match="positions need one dimension"):
        Frame.from_data({"x": u.Q(G, "kpc"), "y": G}, usys=GALACTIC)
    bare = Frame.from_data({"x": G, "y": G})
    with pytest.raises(TypeError, match="no unit system"):
        bare.sigma_to_model(u.Q(1.0, "kpc"))


def test_velocity_tie_with_quantities():
    """The tie takes Quantities for the speed, the width and the offset."""
    flat = FunctionTrack(lambda g: _circle(g)[0], FRAME)
    tie = VelocityTie(
        speed=u.Q(V0, "kpc/Myr"),
        sigma=u.Q(10.0, "km/s"),
        offset=lambda _: u.Q(jnp.zeros(2), "km/s"),
    )
    v, sigma = tie.mean_and_sigma(flat, jnp.array(0.4))
    np.testing.assert_allclose(v, CIRCLE.velocity(jnp.array(0.4)), atol=1e-4)
    np.testing.assert_allclose(sigma, CIRCLE.sigma_v, rtol=1e-5)


W = pnp.StreamDist(
    CIRCLE, f=0.9, bg=dist.Uniform(-3 * jnp.ones(4), 3.0).to_event(1)
).sample(jr.key(0), (60,))


def _model(w):
    sigma = numpyro.sample("sigma", dist.HalfNormal(u.Q(500.0, "pc")))
    speed = numpyro.sample("v0", dist.Normal(u.Q(200.0, "km/s"), u.Q(20.0, "km/s")))

    def curve(g):
        q, p = _circle(g)
        return q, {c: x * (speed / u.Q(V0, "kpc/Myr")) for c, x in p.items()}

    track = FunctionTrack(curve, FRAME).with_width(sigma)
    track = track.with_velocity_width(u.Q(10.0, "km/s"))
    err = {"x": u.Q(jnp.full(60, 10.0), "pc"), "y": u.Q(jnp.full(60, 10.0), "pc")}
    bg = pnp.uniform_background(w)
    pnp.stream("s", track, w, f=0.9, bg=bg, err=err, n_grid=32)


def test_stream_under_unitful():
    """Physical priors reach the track, and the density matches a bare model's."""
    model = unitful(_model, GALACTIC)
    values = {"sigma": jnp.array(0.3), "v0": jnp.array(V0)}
    tr = handlers.trace(
        handlers.substitute(handlers.seed(model, 0), data=values)
    ).get_trace(W)
    assert not isinstance(tr["s/w"]["value"], u.AbstractQuantity)
    d = pnp.StreamDist(
        TRACK.with_width(0.3).with_velocity_width(u.Q(10.0, "km/s")),
        f=0.9,
        bg=pnp.uniform_background(W),
        n_grid=32,
        err=jnp.broadcast_to(0.01 / FRAME.q_scale, (60, 2)),
    )
    np.testing.assert_allclose(
        tr["s/w"]["fn"].log_prob(W), d.log_prob(W), rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize("tied", [False, True])
def test_the_density_is_the_same_in_any_unit_system(tied):
    """Priors, errors and the tie convert, whatever system `unitful` runs in."""
    err = {c: u.Q(jnp.linspace(10.0, 200.0, 60), "pc") for c in "xy"}
    verr = {c: u.Q(jnp.linspace(1.0, 20.0, 60), "km/s") for c in "xy"}

    def model():
        sigma = numpyro.sample("sigma", dist.HalfNormal(u.Q(500.0, "pc")))
        speed = numpyro.sample("v0", dist.Normal(u.Q(200.0, "km/s"), u.Q(20.0, "km/s")))
        kw = {}
        if tied:
            track = FunctionTrack(lambda g: _circle(g)[0], FRAME).with_width(sigma)
            kw["tie"] = VelocityTie(
                speed=lambda g: speed * (1 + 0.1 * g),
                sigma=u.Q(10.0, "km/s"),
                offset=lambda _: 0.01 * speed * jnp.ones(2),
            )
        else:
            track = CIRCLE.with_width(sigma)
        bg = pnp.uniform_background(W)
        pnp.stream("s", track, W, f=0.9, bg=bg, err=err, verr=verr, **kw)

    def log_prob(usys):
        values = {
            "sigma": _bare(u.Q(0.3, "kpc"), usys["length"]),
            "v0": _bare(u.Q(V0, "kpc/Myr"), usys["speed"]),
        }
        seeded = handlers.seed(unitful(model, usys), 0)
        tr = handlers.trace(handlers.substitute(seeded, data=values)).get_trace()
        return tr["s/w"]["fn"].log_prob(W)

    np.testing.assert_allclose(
        log_prob(u.unitsystems.si), log_prob(GALACTIC), rtol=1e-4, atol=1e-4
    )


def test_draws_from_another_unit_system():
    """`attach_units` makes SI draws give the track that galactic draws give."""

    def model():
        numpyro.sample("sigma", dist.HalfNormal(u.Q(500.0, "pc")))

    def width(usys):
        run = unitful(model, usys)
        draws = attach_units(Predictive(run, num_samples=3)(jr.key(0)), run)
        return jax.vmap(lambda s: TRACK.with_width(s).sigma)(draws["sigma"])

    np.testing.assert_allclose(width(u.unitsystems.si), width(GALACTIC), rtol=1e-4)


@pytest.mark.heavy
def test_nuts_under_unitful():
    """NUTS recovers a physical width, and `attach_units` gives it its unit."""
    model = unitful(_model, GALACTIC)
    kernel = NUTS(model, init_strategy=init_to_median)
    mcmc = MCMC(kernel, num_warmup=150, num_samples=150, progress_bar=False)
    mcmc.run(jr.key(1), W)
    draws = attach_units(mcmc.get_samples(), model)
    assert draws["sigma"].unit == u.unit("kpc")
    assert draws["v0"].unit == u.unit("kpc/Myr")
    np.testing.assert_allclose(_bare(draws["sigma"], "pc").mean(), 300.0, atol=100.0)
    v0 = _bare(draws["v0"], "kpc/Myr").mean()
    np.testing.assert_allclose(v0, V0, atol=0.02)
    assert jax.tree.all(jax.tree.map(lambda x: bool(jnp.all(jnp.isfinite(x))), draws))
