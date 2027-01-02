"""Tests for ``pcf.bootstrap`` and ``pcf.TrackEnsemble``."""

import dataclasses
import functools as ft

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit.tracks import Frame, FunctionTrack, HSGPTrack, hsgp_start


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
    return pcf.bootstrap(fast_pipeline(), jr.key(0), pos, vel, n_samples=3)


def _of(*results):
    """Return an ensemble of these results about the first."""
    draws = jax.tree.map(
        lambda *v: jnp.stack(v) if eqx.is_array(v[0]) else v[0], *results
    )
    return pcf.TrackEnsemble.from_draws(lambda r: r, draws, reference=results[0])


def _gamma(ens, n=7):
    lo, hi = ens.reference.track_range
    return jnp.linspace(lo, hi, n)


def test_makes_reference_and_members(ensemble):
    assert isinstance(ensemble, pcf.TrackEnsemble)
    assert isinstance(ensemble.reference, pcf.nn.TrackResult)
    assert len(ensemble) == 3


def test_members_differ(ensemble):
    """Each member is fitted to its own resample, so the tracks differ."""
    g = jnp.array([0.0])
    a = ensemble[0].model.decode(g)["x"]
    b = ensemble[1].model.decode(g)["x"]
    assert not jnp.allclose(a, b)


def test_a_decoder_callable_gives_each_member_its_own_start(fast_pipeline):
    """The plan never trains the decoder, so each member keeps its first weights."""
    pos, vel = _arc40()
    pipe = fast_pipeline(encoder=1, decoder=0, joint=0)
    make = ft.partial(pcf.nn.FourierTrackNet, out_size=2, width_size=8, depth=1)
    g = jnp.array(0.5)

    def members(decoder):
        ens = pcf.bootstrap(pipe, jr.key(0), pos, vel, n_samples=2, decoder=decoder)
        return [ens[i].model.decoder(g) for i in range(2)]

    a, b = members(make)
    assert not jnp.allclose(a, b)
    a, b = members(make(key=jr.key(1)))
    np.testing.assert_array_equal(a, b)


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
    ens = _of(ensemble.reference)
    g = _gamma(ens)[1:-1]  # inside the ends, so the nearest point isn't an end
    assert jnp.nanmax(jnp.abs(ens.offsets(g))) < 1e-3
    assert jnp.all(ens.band_radius(g) < 1e-3)


def test_member_that_stops_short_gives_nan(ensemble):
    ref = ensemble.reference
    lo, hi = ref.track_range
    short = eqx.tree_at(lambda r: r.track_range, ref, (lo, lo + 0.5 * (hi - lo)))
    ens = _of(ref, short)
    d = ens.offsets(jnp.array([lo + 0.25 * (hi - lo), hi]))
    assert jnp.all(jnp.isfinite(d[1, 0]))
    assert jnp.all(jnp.isnan(d[1, 1]))


def test_a_result_without_a_track_range_raises(ensemble):
    ref = eqx.tree_at(lambda r: r.track_range, ensemble.reference, None)
    with pytest.raises(ValueError, match="need a track_range"):
        _of(ref, ref).offsets(jnp.zeros(1))


def test_band_radius_is_quantile_of_distance(ensemble):
    g = _gamma(ensemble)[1:-1]
    dist = jnp.linalg.norm(ensemble.offsets(g), axis=-1)
    r68 = ensemble.band_radius(g, 0.68)
    r95 = ensemble.band_radius(g, 0.95)
    assert r68.shape == (5,)
    full = jnp.all(jnp.isfinite(dist), axis=0)  # every member reaches
    assert jnp.allclose(r68[full], jnp.quantile(dist, 0.68, axis=0)[full])
    assert jnp.all(jnp.nan_to_num(r95 - r68) >= 0)


def test_band_radius_counts_members_that_stop_short_as_outside(ensemble):
    """With 2 of 3 members reaching a point, no 68% tube holds there."""
    ref = ensemble.reference
    lo, hi = ref.track_range
    short = eqx.tree_at(lambda r: r.track_range, ref, (lo, lo + 0.5 * (hi - lo)))
    ens = _of(ref, ref, short)
    g = jnp.array([lo + 0.25 * (hi - lo), lo + 0.9 * (hi - lo)])
    r = ens.band_radius(g, 0.68)
    assert jnp.isfinite(r[0])
    assert jnp.isnan(r[1])
    assert jnp.isfinite(ens.band_radius(g, 0.3)[1])


def test_from_params_applies_each_member_to_the_data(fast_pipeline):
    """``from_params`` gives one result per stacked member, on all the data."""
    pos, vel = _arc40()
    pipe = fast_pipeline(encoder=1, decoder=1, joint=1)
    ref, _ = pipe.fit(jr.key(0), pos, vel)
    members = eqx.filter_vmap(lambda k: pipe.params(pipe.fit(k, pos, vel)[0]))(
        jr.split(jr.key(1), 2)
    )
    ens = pcf.TrackEnsemble.from_params(pipe, members, pos, vel, reference=ref)
    assert len(ens) == 2
    assert ens[0].gamma.shape == (40,)
    one = pipe.params(pipe.fit(jr.split(jr.key(1), 2)[0], pos, vel)[0])
    np.testing.assert_allclose(
        ens[0].gamma, pipe.result(one, pos, vel).gamma, atol=1e-4
    )


def _circle(radius, *, unit=None):
    """Return an arc of a circle, as a function that closes over its radius."""

    def fn(g):
        q = {"x": radius * jnp.cos(g), "y": radius * jnp.sin(g)}
        return q if unit is None else {k: unit(v, "pc") for k, v in q.items()}

    ang = jnp.linspace(-1.0, 1.0, 50)
    q = {"x": 5 * jnp.cos(ang), "y": 5 * jnp.sin(ang)}
    if unit is None:
        frame = Frame.from_data(q)
    else:
        usys = pytest.importorskip("unxt").unitsystems.galactic
        frame = Frame.from_data({k: unit(v, "kpc") for k, v in q.items()}, usys=usys)
    return FunctionTrack(fn, frame)


def _crossing(curve):
    """Return a curve that crosses itself shifted across by ``s``, and its normal."""

    def base(g):
        if curve == "limacon":
            r, a = 1 + 2 * jnp.cos(2.8 * g), 2.8 * g
            return r * jnp.cos(a), r * jnp.sin(a)
        a = 3 * g
        return (
            6 * jnp.cos(a) - 3 * jnp.cos(6 * a),
            6 * jnp.sin(a) - 3 * jnp.sin(6 * a),
        )

    def normal(g):
        dx, dy = jax.jvp(base, (g,), (jnp.ones_like(g),))[1]
        return jnp.stack([-dy, dx], -1) / jnp.hypot(dx, dy)[..., None]

    x, y = base(jnp.linspace(-1.0, 1.0, 200))
    frame = Frame.from_data({"x": x, "y": y})

    def track(s):
        def fn(g):
            (x, y), n = base(g), normal(g)
            return {"x": x + s * n[..., 0], "y": y + s * n[..., 1]}

        return FunctionTrack(fn, frame)

    return track, normal, {"limacon": 0.05, "epitrochoid": 0.15}[curve]


RADII = 5 + jnp.linspace(-0.2, 0.2, 21)


class TestFromDraws:
    """`TrackEnsemble.from_draws`, for tracks that are not fits."""

    def test_circles(self):
        """The offsets of circles are their differences in radius."""
        ens = pcf.TrackEnsemble.from_draws(_circle, RADII, reference=_circle(5.0))
        g = jnp.linspace(-0.8, 0.8, 4)
        radial = jnp.stack([jnp.cos(g), jnp.sin(g)], -1)
        expected = (RADII - 5)[:, None, None] * radial
        np.testing.assert_allclose(ens.offsets(g), expected, atol=1e-3)
        r = jnp.quantile(jnp.abs(RADII - 5), 0.68)
        np.testing.assert_allclose(ens.band_radius(g), r, atol=1e-3)

    def test_does_not_compare_at_equal_gamma(self):
        """A draw that slides along the reference is at no distance from it."""

        def slid(shift):
            fn = lambda g: {"x": 5 * jnp.cos(g + shift), "y": 5 * jnp.sin(g + shift)}
            return FunctionTrack(fn, _circle(5.0).frame)

        ens = pcf.TrackEnsemble.from_draws(
            slid, jnp.linspace(-0.2, 0.2, 5), reference=slid(0.0)
        )
        np.testing.assert_allclose(ens.band_radius(jnp.zeros(1)), 0.0, atol=1e-3)

    def test_hsgp(self):
        """Dicts of draws, as NumPyro gives them, with one track per draw."""
        g = jnp.linspace(-1.0, 1.0, 100)
        q = {"x": g, "y": g**2}
        frame = Frame.from_data(q)
        beta = hsgp_start(frame.stack(q), g, jnp.ones(100), 12)

        def make(d):
            return HSGPTrack(d["beta"], d["alpha"], jnp.full(2, 0.3), frame)

        noise = 0.05 * jr.normal(jr.key(0), (30, 2, 12))
        # NumPyro's draws hold the other sites of the model as well, here `f`.
        draws = {"beta": beta + noise, "alpha": jnp.ones((30, 2)), "f": jnp.ones(30)}
        ref = make({"beta": beta, "alpha": jnp.ones(2)})
        ens = pcf.TrackEnsemble.from_draws(make, draws, reference=ref)
        inner = g[20:-20:10]
        got = ens.offsets(inner)
        # One draw at a time, against a dense search written out in NumPy.
        for i in (0, 29):
            line = ens[i](jnp.linspace(-1.0, 1.0, 1000))
            line = np.stack([line["x"], line["y"]], -1)
            c = np.stack([ref(inner)["x"], ref(inner)["y"]], -1)
            d2 = ((line[None] - c[:, None]) ** 2).sum(-1)
            np.testing.assert_allclose(
                np.linalg.norm(got[i], axis=-1), np.sqrt(d2.min(-1)), atol=1e-3
            )

    def test_a_draw_that_stops_short_gives_nan(self):
        """Where a draw's nearest point is its end, it does not reach."""
        fn = lambda end: FunctionTrack(
            lambda g: {
                "x": 5 * jnp.cos((g + 1) * end - 1),
                "y": 5 * jnp.sin((g + 1) * end - 1),
            },
            _circle(5.0).frame,
        )
        ens = pcf.TrackEnsemble.from_draws(
            fn, jnp.array([0.5, 1.0]), reference=_circle(5.0)
        )
        nan = jnp.isnan(ens.offsets(jnp.array([-0.5, 0.5]))).any(-1)
        np.testing.assert_array_equal(nan, [[False, True], [False, False]])

    @pytest.mark.parametrize("curve", ["limacon", "epitrochoid"])
    def test_a_track_that_crosses_itself(self, curve):
        """A member keeps to its branch at a crossing, whichever way it runs."""
        track, normal, shift = _crossing(curve)
        shifts = jnp.array([-shift, shift / 2, shift])
        g = jnp.linspace(-0.9, 0.9, 361)
        c, n = track(0.0)(g), normal(g)

        def across(ens):
            return jnp.sum(ens.offsets(g) * n, axis=-1)

        ens = pcf.TrackEnsemble.from_draws(track, shifts, reference=track(0.0))
        got = across(ens)
        np.testing.assert_allclose(
            got, jnp.broadcast_to(shifts[:, None], got.shape), atol=0.02 * shift
        )

        # The nearest point of the whole member is sometimes on the other branch.
        line = ens[2](jnp.linspace(-1.0, 1.0, 1000))
        dist = jnp.hypot(line["x"] - c["x"][:, None], line["y"] - c["y"][:, None])
        assert jnp.min(dist) < 0.5 * shift

        def back(s):
            return dataclasses.replace(track(s), fn=lambda x: track(s).fn(-x))

        ens = pcf.TrackEnsemble.from_draws(back, shifts, reference=track(0.0))
        np.testing.assert_allclose(across(ens), got, atol=1e-3 * shift)

    @pytest.mark.parametrize("ends", [(-1.0, 0.2), (-0.5, 0.5), (0.2, 1.0)])
    def test_part_of_a_track_that_crosses_itself(self, ends):
        """A member that covers part of it is right there and NaN elsewhere."""
        track, normal, shift = _crossing("epitrochoid")
        lo, hi = ends
        ens = pcf.TrackEnsemble.from_draws(
            lambda s: dataclasses.replace(track(s), gamma_range=ends),
            jnp.array([-shift, shift]),
            reference=track(0.0),
        )
        g = jnp.linspace(-0.95, 0.95, 77)
        across = jnp.sum(ens.offsets(g) * normal(g), axis=-1)
        inside, outside = (g > lo + 0.02) & (g < hi - 0.02), (g < lo) | (g > hi)
        assert bool(jnp.isnan(across[:, outside]).all())
        np.testing.assert_allclose(across[0, inside], -shift, atol=0.02 * shift)
        np.testing.assert_allclose(across[1, inside], shift, atol=0.02 * shift)

    @pytest.mark.parametrize("ends", [(-1.0, 0.747), (-0.747, 1.0)])
    def test_an_end_on_another_branch(self, ends):
        """Close to an end that lies on another branch, a member keeps to its own."""
        track, normal, shift = _crossing("limacon")
        cut = lambda s: dataclasses.replace(track(s), gamma_range=ends)
        shifts = jnp.array([-shift, shift])
        ens = pcf.TrackEnsemble.from_draws(cut, shifts, reference=cut(0.0))
        inner = 0.747 if ends[1] < 1 else -0.747
        g = inner * jnp.linspace(0.95, 0.995, 20)
        across = jnp.sum(ens.offsets(g) * normal(g), axis=-1)
        np.testing.assert_allclose(
            across, jnp.broadcast_to(shifts[:, None], across.shape), atol=0.02 * shift
        )

    @pytest.mark.parametrize("turns", [1.0, 1.01, 1.1])
    @pytest.mark.parametrize("way", [1, -1])
    def test_rings_that_start_elsewhere(self, way, turns):
        """A ring is compared all the way round, wherever it starts.

        One that starts where the ends of the reference overlap can be NaN there.
        """

        def ring(d):
            phase, r = d

            def fn(g):
                a = phase + way * jnp.pi * g
                return {"x": r * jnp.cos(a), "y": r * jnp.sin(a)}

            return FunctionTrack(fn, _circle(5.0).frame)

        phase, r = (
            jnp.array([0.0, 0.5, 2.0, -2.0, 3.0, jnp.pi]),
            5 + jnp.linspace(-0.2, 0.2, 6),
        )
        ref = dataclasses.replace(
            _circle(5.0), fn=lambda g: _circle(5.0).fn(turns * jnp.pi * g)
        )
        ens = pcf.TrackEnsemble.from_draws(ring, (phase, r), reference=ref)
        g = jnp.linspace(-0.99, 0.99, 100)
        a = turns * jnp.pi * g
        radial = jnp.stack([jnp.cos(a), jnp.sin(a)], -1)
        got = jnp.sum(ens.offsets(g) * radial, axis=-1)
        # Only where a ring starts and ends is the nearest point one of its ends.
        ends = jnp.cos(a - phase[:, None]) < jnp.cos(jnp.pi - 0.01)
        expected = jnp.broadcast_to((r - 5)[:, None], got.shape)
        nan = jnp.isnan(got)
        np.testing.assert_allclose(got[~nan], expected[~nan], atol=1e-3)
        # The first ring starts in the overlap, and is NaN at one end of it at most.
        overlap = jnp.abs(a) > (2 - turns) * jnp.pi
        assert not jnp.any(nan[1:] & ~ends[1:])
        assert not jnp.any(nan[0] & ~ends[0] & ~overlap)
        one_end = nan[0] & ~ends[0]
        assert not (jnp.any(one_end & (a < 0)) and jnp.any(one_end & (a > 0)))

    def test_a_ring_whose_ends_do_not_meet(self):
        """A ring of a little over one turn may miss its own start by a little."""

        def ring(d):
            phase, dr = d

            def fn(g):
                a = phase + 1.05 * jnp.pi * g
                r = 5 * (1 + 0.018 * a) + dr
                return {"x": r * jnp.cos(a), "y": r * jnp.sin(a)}

            return FunctionTrack(fn, _circle(5.0).frame)

        draws = (jnp.array([0.5, 2.0, -2.0]), jnp.array([-0.05, 0.0, 0.05]))
        ens = pcf.TrackEnsemble.from_draws(ring, draws, reference=ring((0.0, 0.0)))
        off = ens.offsets(jnp.linspace(-0.99, 0.99, 100))
        # Only where the member starts and ends is the nearest point one of its ends.
        assert jnp.max(jnp.sum(jnp.isnan(off[..., 0]), axis=1)) <= 2
        # Past the end of the reference the next lap lies 0.57 further out.
        assert jnp.nanmax(jnp.linalg.norm(off, axis=-1)) < 0.65

    @pytest.mark.parametrize("start", [0.5, 1.5, 3.0, -2.5])
    def test_a_closed_track_that_starts_at_its_crossing(self, start):
        """A figure of eight is compared all the way round from its crossing."""
        frame = _circle(1.0).frame

        def eight(d):
            t0, r = d

            def fn(g):
                t = t0 + jnp.pi * g
                return {"x": r * jnp.sin(t), "y": r * jnp.sin(t) * jnp.cos(t)}

            return FunctionTrack(fn, frame)

        draws = (jnp.array([start, start]), jnp.array([0.98, 1.02]))
        ens = pcf.TrackEnsemble.from_draws(eight, draws, reference=eight((0.0, 1.0)))
        off = ens.offsets(jnp.linspace(-0.99, 0.99, 100))
        # Only where the member starts and ends is the nearest point one of its ends.
        assert jnp.max(jnp.sum(jnp.isnan(off[..., 0]), axis=1)) <= 2
        assert jnp.nanmax(jnp.linalg.norm(off, axis=-1)) < 0.03

    def test_part_of_a_spiral(self):
        """A tight spiral of two turns is not taken for a ring."""
        frame = _circle(1.0).frame

        def spiral(d):
            lo, hi = d

            def fn(g):
                t = lo + (hi - lo) * (g + 1) / 2
                r = 1 + 0.02 * t
                return {"x": r * jnp.cos(t), "y": r * jnp.sin(t)}

            return FunctionTrack(fn, frame)

        lo, hi = jnp.array([0.0, 3.0]), jnp.array([10.0, 9.0])
        ens = pcf.TrackEnsemble.from_draws(spiral, (lo, hi), reference=spiral((0, 12)))
        g = jnp.linspace(-0.99, 0.99, 100)
        t = 6 * (g + 1)
        got = jnp.isfinite(ens.offsets(g)[..., 0])
        inside = (t > lo[:, None] + 0.2) & (t < hi[:, None] - 0.2)
        outside = (t < lo[:, None] - 0.2) | (t > hi[:, None] + 0.2)
        assert jnp.all(got[inside])
        assert not jnp.any(got[outside])

    def test_each_gamma_by_itself(self):
        """An offset does not depend on the other gamma, or on their order."""
        track, _, shift = _crossing("limacon")
        ens = pcf.TrackEnsemble.from_draws(
            track, jnp.array([-shift, shift]), reference=track(0.0)
        )
        g = jnp.linspace(-1.0, 1.0, 41)
        full = ens.offsets(g)
        np.testing.assert_allclose(ens.offsets(g[::-1])[:, ::-1], full, atol=1e-6)
        np.testing.assert_allclose(ens.offsets(g[7:8]), full[:, 7:8], atol=1e-6)

    def test_quantities(self):
        """Draws in pc about a reference in kpc give offsets in the first's unit."""
        u = pytest.importorskip("unxt")
        make = lambda r: _circle(1e3 * r, unit=u.Q)
        ens = pcf.TrackEnsemble.from_draws(make, RADII, reference=make(5.0))
        bare = pcf.TrackEnsemble.from_draws(_circle, RADII, reference=_circle(5.0))
        g = jnp.linspace(-0.8, 0.8, 4)
        got = ens.band_radius(g)
        assert isinstance(got, u.Q)
        np.testing.assert_allclose(got.ustrip("kpc"), bare.band_radius(g), atol=1e-3)

    def test_jit(self):
        """It is built and read inside `jit`, and passes through it."""
        g = jnp.linspace(-0.8, 0.8, 4)

        @eqx.filter_jit
        def run(radii):
            ens = pcf.TrackEnsemble.from_draws(_circle, radii, reference=_circle(5.0))
            return ens, ens.band_radius(g)

        ens, r = run(RADII)
        assert len(ens) == 21
        np.testing.assert_allclose(ens.band_radius(g), r, atol=1e-5)
        np.testing.assert_allclose(eqx.filter_jit(ens.band_radius)(g), r, atol=1e-5)

    def test_len_and_indexing(self):
        """An ensemble is a sequence of the tracks of its draws."""
        ens = pcf.TrackEnsemble.from_draws(_circle, RADII, reference=_circle(5.0))
        assert len(ens) == 21
        x = [float(t(jnp.zeros(()))["x"]) for t in ens]
        np.testing.assert_allclose(x, RADII, rtol=1e-6)
        np.testing.assert_allclose(ens[-1](jnp.zeros(()))["x"], 5.2, rtol=1e-6)
        with pytest.raises(IndexError):
            ens[21]

    @pytest.mark.parametrize(
        "draws",
        [{}, jnp.ones(()), jnp.ones((0, 2)), {"a": jnp.ones(3), "b": jnp.ones(2)}],
    )
    def test_draws_need_one_leading_axis(self, draws):
        """Draws with no axis, no entries, or two lengths raise."""
        with pytest.raises(ValueError, match="one leading axis"):
            pcf.TrackEnsemble.from_draws(_circle, draws, reference=_circle(5.0))


def test_takes_position_errors_and_refuses_wrong_lengths(fast_pipeline):
    """Bootstrap runs with position errors and refuses errors of the wrong length."""
    pos, vel = _arc40()
    pipe = fast_pipeline(encoder=1, decoder=1, joint=1)
    err = {k: jnp.linspace(0.05, 0.2, 40) for k in pos}
    ens = pcf.bootstrap(pipe, jr.key(0), pos, vel, n_samples=2, position_errors=err)
    assert len(ens) == 2
    with pytest.raises(ValueError, match="one error per"):
        pcf.bootstrap(
            pipe,
            jr.key(0),
            pos,
            vel,
            n_samples=2,
            position_errors={k: jnp.full(39, 0.1) for k in pos},
        )


def test_n_samples_must_be_positive():
    pos = {"x": jnp.arange(10.0), "y": jnp.zeros(10)}
    vel = {"x": jnp.ones(10), "y": jnp.zeros(10)}
    with pytest.raises(ValueError, match="n_samples"):
        pcf.bootstrap(pcf.TrackPipeline(), jr.key(0), pos, vel, n_samples=0)


def test_quantity_inputs_give_quantity_offsets_and_band_radius(fast_pipeline):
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
    key = jr.key(0)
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
    r_q = q_ens.band_radius(g, 0.3)  # low enough that one member stopping short is ok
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
        r_q.ustrip("kpc"), ens.band_radius(g, 0.3), rtol=1e-3, atol=5e-3, equal_nan=True
    )
