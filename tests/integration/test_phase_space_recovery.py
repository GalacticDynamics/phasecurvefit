"""End-to-end recovery of a known velocity field by a phase-space decoder.

Every test trains `PathAutoencoder` with a phase-space decoder on a
noiseless synthetic stream whose misalignment angle ``theta_true`` and velocity
profile are known, then compares the fitted track with the truth at each star's
encoder ``gamma``.

The stream drifts: ``q(t) = (cos t + C t, sin t + C t)``, so the velocities share
a large bulk component ``(C, C)`` and the standardized velocities point in very
different directions from the physical ones. A misalignment computed in
standardized coordinates would fail these tests.

Thresholds were set from measured values with a margin of at least 2x; the
measurements are in the comments next to each threshold.
"""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf

N = 150
C = 2.0  # bulk drift of the stream
ALPHA = 0.5  # tilt (radians) of the velocity over the middle third
# Equal weights on the position and velocity data terms. With the default
# weights (1) the coupling's negative log prior dominates the squared-error data
# terms, so any coupling bends the q net to hide the tilt and the learned kappa
# rises everywhere. Weights of 100 correspond to a Gaussian width of about 0.07
# in standardized units, which is what a noiseless stream supports.
TRAINER = pcf.nn.TrackTrainer(batch_size=32, lambda_q=100.0, lambda_v=100.0)
PLAN = pcf.nn.Plan(encoder=100, decoder=100, joint=1000)


def _drifting_arc(alpha):
    """Stream with a smooth tilt of ``alpha`` radians over ``t`` in [2/3, 4/3]."""
    t = np.linspace(0.0, 2.0, N)
    q = np.stack([np.cos(t) + C * t, np.sin(t) + C * t], axis=1)
    tangent = np.stack([-np.sin(t) + C, np.cos(t) + C], axis=1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    tilt = alpha * 0.5 * (np.tanh((t - 2 / 3) / 0.05) - np.tanh((t - 4 / 3) / 0.05))
    cos, sin = np.cos(tilt), np.sin(tilt)
    direction = np.stack(
        [
            cos * tangent[:, 0] - sin * tangent[:, 1],
            sin * tangent[:, 0] + cos * tangent[:, 1],
        ],
        axis=1,
    )
    speed = 1.5 + 0.5 * np.cos(1.5 * t)
    return q, speed[:, None] * direction, tilt


def _dicts(q, v):
    pos = {"x": jnp.asarray(q[:, 0]), "y": jnp.asarray(q[:, 1])}
    vel = {"x": jnp.asarray(v[:, 0]), "y": jnp.asarray(v[:, 1])}
    return pos, vel


def _train(pos, vel, decoder, key, /, *, velocity_errors=None):
    """Train ``decoder`` on the stream in input order; return the result."""
    n = pos["x"].shape[0]
    ordering = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(n), gamma_range=(0.0, 1.0)
    )
    state = TRAINER.init(key, pos, vel, ordering, plan=PLAN, decoder=decoder)
    data = TRAINER.prepare(pos, vel, ordering, velocity_errors=velocity_errors)
    state, _ = TRAINER.run(state, data)
    return TRAINER.result(state, pos, vel, ordering)


def _fit(q, v, decoder_kind, coupling=None, *, seed=0):
    """Train on an ordered stream; ``decoder_kind`` is "phase_space" or "q_only"."""
    pos, vel = _dicts(q, v)
    kq, kv, ktrain = jr.split(jr.key(seed), 3)
    decoder = pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kq)
    if decoder_kind == "phase_space":
        decoder = pcf.nn.PhaseSpaceTrackNet(
            q=decoder,
            v=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kv),
            coupling=coupling,
        )
    return _train(pos, vel, decoder, ktrain)


def _star_gamma(result):
    """Each star's encoder gamma, inside the result's valid range."""
    lo, hi = result.gamma_range
    return jnp.clip(result.gamma, lo, hi)


def _theta(result):
    return np.asarray(result.misalignment(_star_gamma(result)))


def _kappa(result):
    return np.asarray(result.coupling_kappa(_star_gamma(result)))


def _segments(tilt):
    """Masks of the stars well inside and well outside the tilted segment."""
    inside = np.abs(tilt) > 0.9 * ALPHA
    outside = np.abs(tilt) < 0.01 * ALPHA
    return inside, outside


def _learned():
    return pcf.nn.LearnedTangentCoupling(key=jr.key(3))


@pytest.fixture(scope="module")
def aligned_stream():
    return _drifting_arc(0.0)


@pytest.fixture(scope="module")
def tilted_stream():
    return _drifting_arc(ALPHA)


@pytest.fixture(scope="module")
def aligned_fits(aligned_stream):
    q, v, _ = aligned_stream
    return {
        "none": _fit(q, v, "phase_space", None),
        "soft50": _fit(q, v, "phase_space", pcf.nn.SoftTangentCoupling(50.0)),
        "learned": _fit(q, v, "phase_space", _learned()),
    }


@pytest.fixture(scope="module")
def tilted_fits(tilted_stream):
    q, v, _ = tilted_stream
    return {
        "none": _fit(q, v, "phase_space", None),
        "soft500": _fit(q, v, "phase_space", pcf.nn.SoftTangentCoupling(500.0)),
        "learned": _fit(q, v, "phase_space", _learned()),
    }


@pytest.mark.parametrize("coupling", ["none", "soft50", "learned"])
def test_aligned_stream_has_small_misalignment(aligned_fits, coupling):
    """With velocities along the orbit, every option decodes theta near 0.

    The decoded position error here is 0.01-0.03 in standardized units; over
    the track's standardized length (about 2.5) that tilts the tangent by a few
    hundredths of a radian, so the tolerance is 0.05 rad (about 3 degrees).
    Measured medians (seeds 0, 1): none 0.0040, 0.0094; soft50 0.0025, 0.0036;
    learned 0.0003, 0.0008.
    """
    theta = _theta(aligned_fits[coupling])
    assert np.median(theta) < 0.05


def test_tilted_segment_is_recovered_without_coupling(tilted_fits, tilted_stream):
    """With no coupling, the decoded theta follows the known tilt.

    Measured median |theta - truth| on the segment (seeds 0, 1): 0.013, 0.010.
    """
    _, _, tilt = tilted_stream
    inside, _ = _segments(tilt)
    theta = _theta(tilted_fits["none"])
    assert np.median(np.abs(theta[inside] - np.abs(tilt[inside]))) < 0.05


def test_strong_soft_coupling_shrinks_the_tilt(tilted_fits, tilted_stream):
    """A large constant kappa pulls the decoded velocity onto the tangent.

    Measured median theta on the segment (seeds 0, 1): none 0.486, 0.494;
    soft500 0.105, 0.105 (a ratio of 0.22).
    """
    _, _, tilt = tilted_stream
    inside, _ = _segments(tilt)
    free = np.median(_theta(tilted_fits["none"])[inside])
    coupled = np.median(_theta(tilted_fits["soft500"])[inside])
    assert coupled < 0.5 * free


def test_learned_coupling_is_looser_on_the_tilted_segment(tilted_fits, tilted_stream):
    """The fitted kappa rises where the stream is aligned, not on the tilt.

    The coupling starts at ``kappa_init`` (default 10) everywhere. After
    training, kappa on the tilted segment stays near that value: the fit does
    not tighten the prior where the data want misalignment. It does not lower
    kappa there either. Where the stream is aligned, kappa rises far above its
    initial value. This is the partial pooling the spec describes: tight where
    the data are aligned, unchanged where they are not.

    The tilted segment is a third of the stream, several times the resolution
    of the width-8 kappa network. Measured mean kappa (seeds 0, 1): inside
    11.3, 11.1; outside 955, 910; ratios 84 and 82. The contrast needs the full
    Phase-3 budget: 300 epochs at batch size 100 give a ratio of about 1.07,
    1000 epochs at batch size 100 about 15, 1000 epochs at batch size 32 about 84.
    """
    _, _, tilt = tilted_stream
    inside, outside = _segments(tilt)
    result = tilted_fits["learned"]
    kappa = _kappa(result)

    # The untrained coupling has one constant kappa (kappa_init). The inside
    # assertion below already holds before training; the outside and ratio
    # assertions do not, so they are what training has to achieve.
    untrained = _learned()
    kappa0 = np.asarray(jnp.vectorize(untrained.kappa)(_star_gamma(result)))
    assert np.ptp(kappa0) == 0.0
    kappa_init = np.mean(kappa0)

    # Measured 11.3, 11.1 against a threshold of 30 (2.7x margin).
    assert np.mean(kappa[inside]) < 3.0 * kappa_init
    # Measured 955, 910 against a threshold of 100 (9x margin).
    assert np.mean(kappa[outside]) > 10.0 * kappa_init
    # Measured ratios 84, 82 against a threshold of 10 (8x margin).
    assert np.mean(kappa[outside]) > 10.0 * np.mean(kappa[inside])


def test_decoded_velocity_profile_matches_truth(aligned_fits, aligned_stream):
    """The decoded velocity track matches the true speed profile.

    Errors are RMS distances in standardized units. Measured (seeds 0, 1):
    position 0.009, 0.028; velocity 0.012, 0.021. The velocity tolerance (0.05)
    is about twice the larger position error.
    """
    q, v, _ = aligned_stream
    result = aligned_fits["none"]
    norm = result.model.normalizer
    q_fit, v_fit = result.phase_space(_star_gamma(result))
    qn_fit, vn_fit = norm.transform(q_fit, v_fit)
    qn_true, vn_true = norm.transform(*_dicts(q, v))
    q_err = jnp.sqrt(jnp.mean(jnp.sum((qn_fit - qn_true) ** 2, axis=1)))
    v_err = jnp.sqrt(jnp.mean(jnp.sum((vn_fit - vn_true) ** 2, axis=1)))
    assert q_err < 0.1
    assert v_err < 0.05


def _alpha_loop():
    """Return an alpha-shaped loop that crosses itself at t = -1 and t = +1."""
    t = np.linspace(-1.5, 1.5, N)
    q = np.stack([t**2 - 1, t**3 - t], axis=1)
    v = np.stack([2 * t, 3 * t**2 - 1], axis=1)
    return t, q, v


def test_crossing_arms_report():
    """Report, not a gate: gamma error at a crossing, q-only vs phase space.

    The two arms meet at the same position with different velocities. Whether
    the velocity residual improves the encoder's gamma there is measured and
    printed (run with ``-s``); only finiteness is asserted. Measured median
    errors (seeds 0, 1): q-only 0.134, 0.221; phase space 0.025, 0.094.
    """
    t, q, v = _alpha_loop()
    gamma_true = (t - t[0]) / (t[-1] - t[0])
    overlap = (np.abs(t - 1) < 0.15) | (np.abs(t + 1) < 0.15)
    errors = {}
    for kind in ("q_only", "phase_space"):
        result = _fit(q, v, kind)
        errors[kind] = float(
            np.median(np.abs(np.asarray(result.gamma)[overlap] - gamma_true[overlap]))
        )
    print(f"crossing arms, median |gamma - truth| of overlapping stars: {errors}")  # noqa: T201
    assert np.isfinite(errors["q_only"])
    assert np.isfinite(errors["phase_space"])


def test_shared_trunk_recovers_the_track_and_its_velocity():
    """A shared-trunk decoder fits the position and the velocity of a smooth stream."""
    q, v, _ = _drifting_arc(0.0)
    pos, vel = _dicts(q, v)
    kd, kt = jr.split(jr.key(0))
    decoder = pcf.nn.SharedPhaseSpaceTrackNet(2, width_size=48, depth=2, key=kd)
    result = _train(pos, vel, decoder, kt)
    gamma = _star_gamma(result)
    q_fit, v_fit = result.model.decode_phase_space(gamma)
    q_err = np.stack([np.asarray(q_fit[k]) for k in ("x", "y")], axis=1) - q
    v_err = np.stack([np.asarray(v_fit[k]) for k in ("x", "y")], axis=1) - v
    # Measured over keys 0, 1: position 0.004, velocity 0.001. A straight line in
    # time gives 0.10 and 0.06.
    assert np.sqrt(np.mean(q_err**2)) < 0.03
    assert np.sqrt(np.mean(v_err**2)) < 0.01


def test_velocity_errors_downweight_corrupted_velocities():
    """Large errors on corrupted velocities keep them from bending the fit.

    A fifth of the stars get a velocity offset of 3 (the speed is about 1.5)
    and a large error. Fitted blind, the decoded velocity of the other stars is
    pulled off the truth; given the errors it is not. The errors are 0.05 on the
    clean stars and 5 on the others.

    The statistic is the mean absolute error of the clean stars' decoded
    velocity, in standardized units, averaged over training keys 0-2. One key
    is too noisy to judge: a blind fit is sometimes barely pulled off. With
    the current dependencies (macOS, Python 3.12, keys 0-15) one key gives
    0.060-0.140 blind and 0.003-0.023 with the errors. With the oldest
    dependencies (keys 0-9) it gives 0.022-0.103 blind, 0.004-0.023 with the
    errors, and ratios up to 0.58; CI's oldest run gave 0.40 for key 0. The
    mean over three consecutive keys has a ratio of at most 0.23 in both, and
    an informed error of at most 0.016. The limits are about twice those.
    """
    q, v, _ = _drifting_arc(0.0)
    bad = np.arange(N) % 5 == 0
    v_bad = v.copy()
    v_bad[bad, 0] += 3.0
    pos, vel = _dicts(q, v_bad)
    norm = pcf.nn.StandardScalerNormalizer(pos, vel)
    _, truth = norm.transform(*_dicts(q, v))
    sigma = jnp.where(jnp.asarray(bad), 5.0, 0.05)
    errors = {"x": sigma, "y": sigma}  # data units; `prepare` rescales them

    def clean_error(velocity_errors, seed):
        kq, kv, ktrain = jr.split(jr.key(seed), 3)
        decoder = pcf.nn.PhaseSpaceTrackNet(
            q=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kq),
            v=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kv),
            coupling=None,
        )
        result = _train(pos, vel, decoder, ktrain, velocity_errors=velocity_errors)
        gamma = _star_gamma(result)
        _, v_pred = result.phase_space(gamma)
        v_pred = jnp.stack([v_pred["x"], v_pred["y"]], axis=1)
        v_norm = (v_pred - norm.p_mean) / norm.p_std
        return float(np.abs(np.asarray(v_norm - truth))[~bad].mean())

    seeds = range(3)
    blind = np.mean([clean_error(None, seed) for seed in seeds])
    informed = np.mean([clean_error(errors, seed) for seed in seeds])
    assert informed < 0.5 * blind  # measured at most 0.23
    assert informed < 0.035  # measured at most 0.016


def test_velocity_width_tracks_the_velocity_dispersion():
    """A fitted sigma_v(gamma) separates a quiet half of the track from a noisy one."""
    q, v, _ = _drifting_arc(0.0)
    t = np.linspace(0.0, 2.0, N)
    sigma = np.where(t < 1.0, 0.05, 0.30)
    noise = np.random.default_rng(0).normal(size=v.shape) * sigma[:, None]
    pos, vel = _dicts(q, v + noise)
    kq, kv, kw, kt = jr.split(jr.key(0), 4)
    decoder = pcf.nn.PhaseSpaceTrackNet(
        q=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kq),
        v=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kv),
        v_width=pcf.nn.VelocityWidthNet(2, key=kw),
    )
    result = _train(pos, vel, decoder, kt)
    fitted = result.velocity_width(_star_gamma(result))
    quiet = t < 1.0
    for axis in ("x", "y"):
        width = np.asarray(fitted[axis])
        assert width[quiet].mean() < 0.15
        assert 0.2 < width[~quiet].mean() < 0.45


def test_velocity_membership_rejects_stars_moving_against_the_track():
    """Stars on the track with reversed velocities become background."""
    q, v, _ = _drifting_arc(0.0)
    reversed_ = np.zeros(N, dtype=bool)
    reversed_[::5] = True
    pos, vel = _dicts(q, np.where(reversed_[:, None], -v, v))
    membership = pcf.nn.MixtureMembershipConfig(velocity_membership=True)
    trainer = pcf.nn.TrackTrainer(
        batch_size=32, lambda_q=100.0, lambda_v=100.0, membership=membership
    )
    kq, kv, kw, kt = jr.split(jr.key(0), 4)
    decoder = pcf.nn.PhaseSpaceTrackNet(
        q=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kq),
        v=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kv),
        v_width=pcf.nn.VelocityWidthNet(2, key=kw),
    )
    ordering = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(N), gamma_range=(0.0, 1.0)
    )
    state = trainer.init(kt, pos, vel, ordering, plan=PLAN, decoder=decoder)
    state, _ = trainer.run(state, trainer.prepare(pos, vel, ordering))
    model = trainer.result(state, pos, vel, ordering).model
    qs, ps = model.normalizer.transform(pos, vel)
    ws = jnp.concat([qs, ps], axis=1)
    resp = np.asarray(pcf.nn.posterior_membership(model, ws, velocity=True))
    assert resp[reversed_].max() < 0.1
    assert resp[~reversed_].min() > 0.5
