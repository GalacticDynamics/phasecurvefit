"""Autoencoder result types with interpolation capability."""

__all__: tuple[str, ...] = ("TrackResult", "fill_ordering_gaps")

from dataclasses import KW_ONLY
from typing import Final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from .abstractautoencoder import AbstractAutoencoder
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.checks import fill_absent, fill_rows
from phasecurvefit._src.custom_types import (
    ArrayComponents,
    BSzN,
    FSzN,
    ISzN,
    VectorComponents,
)


class TrackResult(AbstractResult):
    r"""Result of autoencoder training and prediction with interpolation.

    Extends AbstractResult with training outputs (gamma, membership_prob) and
    provides spatial interpolation via the trained decoder network.

    Attributes
    ----------
    positions : VectorComponents
        Original position data (dict with 1D arrays).
    velocities : VectorComponents
        Original velocity data (dict with 1D arrays).
    indices : ISzN
        Indices of the members (membership probability at or above the
        threshold, and not of weight 0), sorted by gamma value, padded with
        ``-1`` to one entry per tracer so the shape does not depend on the data.
    gamma_range : tuple[float, float]
        Valid range for the ordering parameter: calling the result accepts any
        $\gamma$ in it, including every tracer's own.
    track_range : tuple[float | Array, float | Array] | None
        The range of $\gamma$ the track covers, for drawing it:
        ``result(jnp.linspace(*result.track_range, n))``. Each end is where
        the weighted number of member tracers per unit length along the track
        falls below half its value just inside, so faint tracers past the end
        of a track -- the blurred tail of a density field -- don't carry the
        track past the end, while a track that narrows or fades keeps its
        ends. Within ``gamma_range``. Scalars of the same dtype as gamma, so
        they trace under ``jit``. ``None`` for a result built by hand; training
        sets it.
    gamma : FSzN
        Ordering parameters for all tracers. NaN for a tracer of weight 0 whose
        position or velocity is not finite.
    membership_prob : Array
        Membership probabilities for all tracers. NaN for a tracer of weight 0
        whose position or velocity is not finite.
    model : AbstractAutoencoder
        Trained autoencoder model with decoder for spatial interpolation.

    """

    positions: VectorComponents
    velocities: VectorComponents
    indices: ISzN
    gamma: FSzN
    membership_prob: FSzN
    model: AbstractAutoencoder
    _: KW_ONLY
    gamma_range: tuple[float, float]
    track_range: tuple[float | Array, float | Array] | None = None

    def __call__(
        self, gamma: Array, /, *, key: PRNGKeyArray | None = None
    ) -> ArrayComponents:
        r"""Interpolate spatial positions using the decoder network.

        Parameters
        ----------
        gamma : Array
            Ordering parameter in [min_gamma, max_gamma], shape (...).
            Will be clipped to valid range and normalized for interpolation.
        key : PRNGKeyArray, optional
            JAX random key passed to the decoder for stochastic evaluation.
            If None, uses deterministic evaluation with a zero key. Default is None.

        Returns
        -------
        positions : VectorComponents
            Interpolated spatial positions from the decoder with same shape
            (...) as gamma.

        """
        return self.model.decode(self._in_range(gamma), key=key)

    def _in_range(self, gamma: Array, /) -> Array:
        """Return ``gamma``, erroring if any of it is outside ``gamma_range``."""
        min_gamma, max_gamma = self.gamma_range
        return eqx.error_if(
            gamma,
            (gamma < min_gamma) | (gamma > max_gamma),
            "gamma must be within the valid gamma_range",
        )

    def phase_space(
        self, gamma: Array, /, *, key: PRNGKeyArray | None = None
    ) -> tuple[ArrayComponents, ArrayComponents]:
        r"""Interpolate positions *and* velocities using a phase-space decoder.

        Parameters
        ----------
        gamma : Array
            Ordering parameter within `gamma_range`, shape (N,) or a scalar.
        key : PRNGKeyArray, optional
            JAX random key passed to the decoder. Default is None.

        Returns
        -------
        positions, velocities : VectorComponents
            The decoded track and the velocity along it, in physical units.
            The positions equal ``self(gamma)``.

        Raises
        ------
        TypeError
            If the decoder is position-only.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import phasecurvefit as pcf

        >>> t = jnp.linspace(0.0, 1.0, 20)
        >>> qs, ps = {"x": t, "y": t**2}, {"vx": 1 + t, "vy": 2 * t}
        >>> norm = pcf.nn.StandardScalerNormalizer(qs, ps)
        >>> kq, kv, ka = jr.split(jr.key(0), 3)
        >>> decoder = pcf.nn.PhaseSpaceTrackNet(
        ...     pcf.nn.TrackNet(out_size=2, key=kq), pcf.nn.TrackNet(out_size=2, key=kv)
        ... )
        >>> model = pcf.nn.PathAutoencoder.make(
        ...     norm, gamma_range=(0.0, 1.0), decoder=decoder, key=ka
        ... )
        >>> result = pcf.nn.TrackResult(
        ...     positions=qs,
        ...     velocities=ps,
        ...     indices=jnp.arange(20),
        ...     gamma=t,
        ...     membership_prob=jnp.ones(20),
        ...     model=model,
        ...     gamma_range=(0.0, 1.0),
        ... )
        >>> q, p = result.phase_space(jnp.linspace(0.0, 1.0, 5))
        >>> q["x"].shape, p["vx"].shape
        ((5,), (5,))

        """
        return self.model.decode_phase_space(self._in_range(gamma), key=key)

    def misalignment(self, gamma: Array, /) -> Array:
        r"""Angle in radians between the decoded velocity and the track tangent.

        See `AbstractAutoencoder.misalignment`. ``gamma`` must lie within
        `gamma_range`.
        """
        return self.model.misalignment(self._in_range(gamma))

    def velocity_width(self, gamma: Array, /) -> ArrayComponents:
        r"""Fitted velocity dispersion $\sigma_v(\gamma)$, in physical units.

        See `AbstractAutoencoder.velocity_width`. ``gamma`` must lie within
        `gamma_range`.
        """
        return self.model.velocity_width(self._in_range(gamma))

    def coupling_kappa(self, gamma: Array, /) -> Array:
        r"""Return the decoder's coupling concentration $\kappa(\gamma)$.

        For a `SoftTangentCoupling` this is its constant at every $\gamma$; for a
        `LearnedTangentCoupling`, the fitted curve.

        Parameters
        ----------
        gamma : Array
            Ordering parameter within `gamma_range`, shape (N,) or a scalar.

        Returns
        -------
        kappa : Array
            Same shape as ``gamma``.

        Raises
        ------
        ValueError
            If the decoder has no coupling (position-only, or ``coupling=None``).

        """
        coupling = getattr(self.model.decoder, "coupling", None)
        if coupling is None:
            msg = (
                "coupling_kappa needs a decoder with a coupling (e.g. a "
                "PhaseSpaceTrackNet built with a SoftTangentCoupling or "
                f"LearnedTangentCoupling); got {type(self.model.decoder).__name__} "
                "without one."
            )
            raise ValueError(msg)
        gamma = self._in_range(gamma)
        return jax.vmap(coupling.kappa)(jnp.atleast_1d(gamma)).reshape(gamma.shape)


def fill_ordering_gaps(
    model: AbstractAutoencoder,
    result: AbstractResult,
    /,
    prob_threshold: float = 0.5,
) -> TrackResult:
    r"""Use trained autoencoder to fill gaps in phase-flow walk ordering.

    This function predicts $\gamma$ values for all tracers (including those
    skipped by phase-flow walk) and returns a complete ordering.

    Parameters
    ----------
    model : PathAutoencoder
        Trained autoencoder model.
    result : AbstractResult
        Result from an orderer.
    prob_threshold : float, optional
        Minimum membership probability to include. Default: 0.5.

    Returns
    -------
    result : TrackResult
        Complete ordering including previously skipped tracers, except those
        of weight 0. Its ``indices`` hold the members by increasing gamma,
        padded with ``-1`` to one entry per tracer.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf

    >>> pos = {"x": jnp.linspace(0, 5, 20), "y": jnp.zeros(20)}
    >>> vel = {"x": jnp.ones(20), "y": jnp.zeros(20)}
    >>> result = pcf.order(pos, vel)
    >>> trainer = pcf.nn.TrackTrainer()
    >>> plan = pcf.nn.Plan(encoder=10, decoder=10, joint=10)
    >>> state = trainer.init(jr.key(0), pos, vel, result, plan=plan)
    >>> state, _ = trainer.run(state, trainer.prepare(pos, vel, result))
    >>> filled = pcf.nn.fill_ordering_gaps(state.model, result)

    """
    return _encode_to_result(
        model,
        result.positions,
        result.velocities,
        prob_threshold=prob_threshold,
        gamma_range=result.gamma_range,
        weights=getattr(result, "weights", None),
    )


def _encode_to_result(
    model: AbstractAutoencoder,
    q: VectorComponents,
    p: VectorComponents,
    /,
    *,
    prob_threshold: float,
    gamma_range: tuple[float, float],
    weights: FSzN | None = None,
    track_ends: Literal["half_max", "mask"] = "half_max",
) -> TrackResult:
    """Encode every tracer; order by gamma, keeping those with p >= threshold.

    Shapes are static, so this traces under ``jit``: ``indices`` has one entry
    per tracer, the members by increasing gamma first and ``-1`` after them,
    as for an orderer's result.
    """
    if weights is None:
        gamma, prob = model.encode(q, p)
        member = prob >= prob_threshold
        q_ends, gamma_ends = q, gamma
    else:
        # A tracer of weight 0 is absent, whatever the encoder says. One that is
        # not finite is encoded as another row and set to NaN after, so that
        # NaN reaches neither the ends of the track nor a gradient.
        weights = jnp.asarray(weights)
        present = weights > 0
        finite = [jnp.isfinite(v) for v in jax.tree.leaves((q, p))]
        known = present | jnp.all(jnp.stack(finite), axis=0)
        gamma, prob = model.encode(*fill_rows((q, p), known))
        member = (prob >= prob_threshold) & present
        q_ends, gamma_ends = fill_absent((q, gamma), weights)
        gamma, prob = (jnp.where(known, v, jnp.nan) for v in (gamma, prob))
    n_obs = gamma.shape[0]
    # All tracers by increasing gamma, then the members moved to the front
    # (the sort is stable, so they stay in gamma order). Which tracers are
    # members is data, so instead of dropping the others the tail is filled
    # with -1: the length stays ``n_obs``, as in an orderer's result.
    order = jnp.argsort(gamma)
    front = jnp.argsort(~member[order], stable=True)
    n_member = jnp.sum(member)
    indices = jnp.where(jnp.arange(n_obs) < n_member, order[front], -1)
    return TrackResult(
        positions=q,
        velocities=p,
        indices=indices,
        gamma_range=gamma_range,
        track_range=_track_range(
            model, q_ends, gamma_ends, member, weights, ends=track_ends
        ),
        gamma=gamma,
        membership_prob=prob,
        model=model,
    )


# Everything below works on arrays whose shape does not depend on the data, so
# it traces under ``jit``. The recurring device: where a NumPy version would
# select (``x[mask]``) or loop a data-dependent number of times, this one keeps
# every element and carries a mask, or moves the wanted ones to the front
# (`_compact`) and pads the rest with something that changes nothing.
_GRID: Final = 400  # points the track is decoded at
_MAX_BINS: Final = 40  # most bins `_trim_ends` counts in
_BATCH: Final = 1024  # tracers whose distances to the track are computed at once


@eqx.filter_jit
def _track_range(
    model: AbstractAutoencoder,
    q: VectorComponents,
    gamma: FSzN,
    member: BSzN,
    weights: FSzN | None,
    /,
    *,
    ends: Literal["half_max", "mask"] = "half_max",
) -> tuple[Array, Array]:
    """Find the span of gamma between the ends of the curve the samples trace.

    ``ends="half_max"`` (default) cuts where the line density falls to half,
    as below. ``ends="mask"`` instead reads the ends from the shape of a mask's
    caps (`_mask_ends`), for images made by thickening a curve.

    Works in length along the track: decode the track over the members' span of
    gamma, project every member onto it
    (extending past each end along the tangent there), and cut each end where
    the weighted number of members per unit length falls below half its local
    value (`_trim_ends`). Length along the track, because near an end the encoder
    squeezes many samples into little gamma, so counting per unit gamma makes a
    faint tail look dense. Local, because a non-uniform track's line density
    varies along it: a narrow or faint stretch near an end is not an end.

    For a curve blurred by any symmetric kernel the line density at the true end
    is half its value just inside, so this is the half-maximum end. A mask
    built by thickening a curve has a cap past each end that holds more weight,
    so the cut falls partway into the cap.

    Every array has a static shape, with masks standing in for the data-dependent
    selections, so eager and traced calls run the same code. With no members it
    falls back to the span of all the gamma; with members of total weight 0, or a
    track that can't be decoded, to the members' span.
    """
    if ends not in ("half_max", "mask"):
        msg = f"track_ends must be 'half_max' or 'mask', got {ends!r}."
        raise ValueError(msg)
    g = jnp.asarray(gamma)
    keep = jnp.asarray(member, dtype=bool)
    w = jnp.ones_like(g) if weights is None else jnp.asarray(weights, dtype=g.dtype)

    # The members' span of gamma, which is the answer wherever trimming cannot
    # work, and the span of every tracer if there are no members at all.
    all_span = jnp.stack(_masked_span(g, jnp.ones_like(keep)))
    span = jnp.where(jnp.any(keep), jnp.stack(_masked_span(g, keep)), all_span)
    lo, hi = span
    cannot_trim = ~jnp.any(keep & (w > 0)) | (hi <= lo)  # nothing to trim by

    # Decode the track over that span and measure each tracer along it.
    keys = list(q)
    track = _decode_track(model, keys, lo, hi)
    pts = (_magnitudes(q, keys) - track.center) / track.scale
    along, across = _project(pts, track)
    s, n_fin = track.s, track.n_fin
    # The ends, as lengths along the track (clipped to it below). With no
    # members the result is discarded, but it is still computed: use every
    # tracer then, so that nothing in it is NaN or inf, which would make the
    # gradient NaN even though the value is not used.
    use = jnp.where(jnp.any(keep), keep, jnp.ones_like(keep))
    if ends == "mask":
        s_ends = _mask_ends(along, across, s[-1], use)
    else:
        s_ends = _trim_ends(along, w, use)

    # Interpolate gamma at these lengths. Repeated vertices (a running mean's
    # plateaus) give equal lengths, and all their gamma decode to one point, so
    # interpolate between the first vertex of each distinct length.
    first = jnp.concat([jnp.ones(1, bool), jnp.diff(s) != 0])
    at, _ = _compact(first & (jnp.arange(_GRID) < n_fin))
    trimmed = jnp.interp(jnp.clip(jnp.stack(s_ends), 0.0, s[-1]), s[at], track.grid[at])

    # Every branch above ran, on garbage if need be (an empty selection gives
    # ``inf``): choose here, from the most specific fallback to the least.
    out = jnp.where(cannot_trim | (n_fin < 2), span, trimmed)
    out = jnp.where(jnp.any(keep), out, all_span)
    return out[0], out[1]


def _masked_span(x: Array, keep: Array, /) -> tuple[Array, Array]:
    """Smallest and largest of ``x`` where ``keep``; ``(inf, -inf)`` where none."""
    return jnp.min(jnp.where(keep, x, jnp.inf)), jnp.max(jnp.where(keep, x, -jnp.inf))


def _compact(mask: Array, /) -> tuple[Array, Array]:
    """Find the indices that bring the ``True`` entries of ``mask`` to the front.

    Returns the indices, with the last of the ``True`` ones repeated to fill the
    rest (so a quantity gathered with them stays put there and adds no length),
    and the number of ``True`` entries.
    """
    n = jnp.sum(mask)
    order = jnp.argsort(~mask, stable=True)
    return order[jnp.minimum(jnp.arange(mask.shape[0]), jnp.maximum(n - 1, 0))], n


def _add_step(total: Array, value: Array, /) -> tuple[Array, Array]:
    total = total + value
    return total, total


def _running_sum(x: Array, /) -> Array:
    """Add up ``x`` from the left, one at a time.

    Unlike ``jnp.cumsum``, which XLA may evaluate as a parallel scan that
    regroups the additions, a zero entry adds exactly 0 here, so the sum is
    constant across a run of zeros and never decreases.
    """
    return jax.lax.scan(_add_step, jnp.zeros((), x.dtype), x)[1]


class _Track(NamedTuple):
    """A decoded track, in units of its own extent.

    ``points`` are the decoded points with ``center`` subtracted and divided by
    ``scale``, so that every length, square and norm after this is of order one
    whatever units the tracers are in; a float32 norm of values near 1e21 or
    1e-25 overflows or underflows. Only ratios of lengths are used afterwards,
    so nothing depends on the choice. ``grid`` is the gamma each point was
    decoded at, ``s`` the length along the track in those units, and ``tangent``
    its unit tangent (dimensionless). ``n_fin`` counts the points to use: the
    finite ones, or none if the track is too long to measure. The rest are
    padding. ``center`` and ``scale`` are the frame, for bringing tracers into it.
    """

    grid: Array
    points: Array
    s: Array
    tangent: Array
    n_fin: Array
    center: Array
    scale: Array


def _norm(x: Array, /, *, axis: int, keepdims: bool = False) -> Array:
    """Euclidean norm, with gradient 0 rather than NaN where it is 0.

    ``jnp.linalg.norm`` differentiates to NaN at the zero vector, and the zero
    vector is ordinary here: repeated points of a track, and its padding.
    """
    sq = jnp.sum(x * x, axis=axis, keepdims=keepdims)
    pos = sq > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


def _fill_zero_rows(v: Array, /) -> Array:
    """Replace each all-zero row of ``v`` by the nearest nonzero row before it.

    A row is left zero if there is none before it and none after. Rows after it
    are used only at the start: a run of repeated points at the start of the
    track gets the direction in which the track leaves it.
    """
    n = v.shape[0]
    idx = jnp.arange(n)
    nonzero = jnp.any(v != 0, axis=1)
    before = jax.lax.cummax(jnp.where(nonzero, idx, -1))
    after = jax.lax.cummin(jnp.where(nonzero, idx, n), reverse=True)
    pick = jnp.where(before >= 0, before, after)
    return jnp.where((pick < n)[:, None], v[jnp.minimum(pick, n - 1)], 0.0)


def _decode_track(
    model: AbstractAutoencoder, keys: list[str], lo: Array, hi: Array, /
) -> _Track:
    """Decode the track over ``[lo, hi]`` of gamma.

    A running mean can leave gaps, so the finite points come first and the last
    of them is repeated after: padding that adds no length.

    Gradients: the points the decoder cannot decode are dropped, but the
    backward pass still reaches the decoder at them with a zero cotangent. That
    is harmless if the decoder's slope there is 0 (the running mean returns a
    constant NaN), but a decoder that is NaN because of an operation such as a
    ``sqrt`` of a negative number has a NaN slope, and 0 * NaN is NaN. A decoder
    that is to be differentiated through must keep its slope finite where it
    returns NaN, for example with a double ``jnp.where`` inside the decoder.
    """
    grid = jnp.linspace(lo, hi, _GRID)
    raw = _magnitudes(model.decode(grid), keys)
    keep, n_fin = _compact(jnp.isfinite(raw).all(axis=1))
    grid, raw = grid[keep], raw[keep]
    # With no finite point `raw` is all NaN: zero it so no NaN reaches the
    # gradient through the branch that is not selected.
    raw = jnp.where(n_fin > 0, raw, 0.0)
    # The frame: the corner of the track's bounding box, and its longest side
    # (1 for a track that is a single point).
    center = jnp.min(raw, axis=0)
    extent = jnp.max(jnp.max(raw, axis=0) - center)
    scale = jnp.where(jnp.isfinite(extent) & (extent > 0), extent, 1.0)
    # A track too long for the dtype (its extent overflows) cannot be measured:
    # count it as undecodable, which falls back to the members' span.
    n_fin = jnp.where(jnp.isfinite(extent), n_fin, 0)
    points = (raw - center) / scale
    # Length along the track: the running sum of the steps between points. The
    # padding repeats the last point, and a plateau repeats its point, so those
    # steps are exactly 0 and ``s`` stays exactly constant across them (which
    # `_running_sum` is for: ``jnp.cumsum`` can regroup the additions).
    steps = _norm(jnp.diff(points, axis=0), axis=1)
    s = jnp.concat([jnp.zeros(1, points.dtype), _running_sum(steps)])
    # Unit tangent by finite differences. It is 0 across repeated points (a
    # running mean's plateaus, or a decoder that clips gamma), which would
    # leave a tracer projected onto one with no direction to extend along; give
    # those the tangent of the nearest point that has one.
    tangent = jnp.asarray(jnp.gradient(points, axis=0))
    norm = _norm(tangent, axis=1, keepdims=True)
    tangent = _fill_zero_rows(
        jnp.where(norm > 0, tangent / jnp.where(norm > 0, norm, 1.0), 0.0)
    )
    return _Track(grid, points, s, tangent, n_fin, center, scale)


def _project(pts: Array, track: _Track, /) -> tuple[Array, Array]:
    """Project ``pts`` (in the track's frame) onto it, extending past its ends.

    Returns each point's distance ``along`` the track and ``across`` it. The
    nearest of the first ``n_fin`` track points is found in batches, so memory
    does not grow with the number of points.
    """
    valid = jnp.arange(_GRID) < track.n_fin  # the padding is not part of the track

    def nearest(pt: Array, /) -> Array:
        d2 = jnp.sum((track.points - pt) ** 2, axis=1)
        return jnp.argmin(jnp.where(valid, d2, jnp.inf))

    near = jax.lax.map(nearest, pts, batch_size=_BATCH)
    offset = pts - track.points[near]
    # Split the offset from the nearest point into a part along the tangent
    # there, which also extends the track past its ends, and the part across.
    step = jnp.sum(offset * track.tangent[near], axis=1)
    across = _norm(offset - step[:, None] * track.tangent[near], axis=1)
    return track.s[near] + step, across


def _magnitudes(comps: VectorComponents, keys: list[str], /) -> Array:
    """Stack position components as magnitudes, shape ``(N, D)``.

    Quantities are taken in the first component's unit, so lengths along the
    track are physical whatever units the components carry.
    """
    unit = getattr(comps[keys[0]], "unit", None)
    return jnp.stack(
        [
            jnp.asarray(
                comps[k] if unit is None else comps[k].ustrip(unit)  # type: ignore[union-attr]  # Quantity iff unit
            )
            for k in keys
        ],
        axis=1,
    )


def _mask_ends(
    along: FSzN, across: FSzN, length: float | Array, /, keep: BSzN | None = None
) -> tuple[Array, Array]:
    """Read each end of a thickened curve from the shape of its cap.

    A mask made by thickening a curve by a half-width ``w`` has a cap past each
    end that reaches exactly ``w`` beyond it. So the end is the tip, the
    farthest any sample reaches along the track, minus the half-width just
    inside it: the widest any sample reaches across the track within two
    widths of that end (first guessed from the outer 15% of the track). This
    uses where samples are, not their weights, so the end shifts linearly with
    the cap rather than through a slow fall in density.

    ``keep`` masks out the samples to ignore; all are used by default.
    """
    a = jnp.asarray(along)
    r = jnp.asarray(across)
    k = jnp.ones(a.shape, bool) if keep is None else jnp.asarray(keep, dtype=bool)
    a_min, a_max = _masked_span(a, k)

    def half_width(inner: Array, /) -> Array:
        # Widest reach across the track among samples that project onto the
        # stretch `inner` of the track measured from this end.
        def widest(d: float | Array, /) -> Array:
            return jnp.max(jnp.where(k & (inner >= 0) & (inner <= d), r, 0.0))

        first = widest(0.15 * length)
        return jnp.where(first > 0, widest(2 * first), first)

    s_lo = a_min + half_width(a)
    s_hi = a_max - half_width(length - a)
    short = s_hi <= s_lo  # too short to have caps: keep everything
    return jnp.where(short, a_min, s_lo), jnp.where(short, a_max, s_hi)


def _trim_ends(
    along: FSzN,
    weights: FSzN,
    keep: BSzN | None = None,
    /,
    *,
    frac: float = 0.5,
    window: int = 3,
) -> tuple[Array, Array]:
    """Cut each end where the line density falls below ``frac`` of its local value.

    Bins ``along`` (distance along the track), one bin per 10 samples up to 40.
    From each end, the end is the first bin holding at least ``frac`` times the
    median weight of the next ``window`` bins inward. A cap falls off within a
    bin or two, while widening, brightening and fading vary over many bins, so
    only the cap is cut. A faint stretch longer than ``window`` bins counts as
    part of the track: it is too long to be a cap.

    An end bin also needs the ``window`` bins inward of it to be non-empty. A few
    interlopers that the track bends out to reach fill scattered bins with empty
    ones between them, and would otherwise pass as a faint tail. If no bin
    passes that test on both sides, as for sparse samples, the test is dropped.

    ``keep`` masks out the samples to ignore; all are used by default. The number
    of bins depends on how many remain, so the bins are held in an array of the
    most there can be, with the unused ones empty and skipped.
    """
    a = jnp.asarray(along)
    k = jnp.ones(a.shape, bool) if keep is None else jnp.asarray(keep, dtype=bool)
    w = jnp.where(k, jnp.asarray(weights, dtype=a.dtype), 0.0)
    # The number of bins, ``nb``, is data. Arrays have ``_MAX_BINS`` slots, of
    # which the first ``nb`` are bins and the rest stay empty and are ignored.
    nb = jnp.clip(jnp.sum(k) // 10, 1, _MAX_BINS)
    a_min, a_max = _masked_span(a, k)
    width = a_max - a_min
    # Bin of each sample: its fraction of the way along, times ``nb``, rounded
    # down. The sample at the far edge belongs to the last bin, as in
    # ``np.histogram``. Unselected samples land somewhere but add weight 0.
    pos = jnp.where(width > 0, (a - a_min) / jnp.where(width > 0, width, 1.0), 1.0)
    bin_ = jnp.clip(jnp.floor(pos * nb).astype(int), 0, nb - 1)
    count = jnp.zeros(_MAX_BINS, a.dtype).at[bin_].add(w)
    j = jnp.arange(_MAX_BINS)
    je = jnp.arange(_MAX_BINS + 1)
    edges = jnp.where(je == nb, a_max, a_min + width * je / nb)

    def first(c: Array, /, *, contiguous: bool) -> Array:
        # First bin of `c` (``nb`` bins then padding) that passes, scanning
        # inward from index 0. For each bin ``j``, gather the ``window`` bins
        # after it into a row of `inward`; those past the last bin do not exist
        # and are set to ``inf`` so that they sort to the end of the row.
        idx = j[:, None] + 1 + jnp.arange(window)[None, :]
        inward_ok = idx < nb  # only the bins that exist
        inward = jnp.where(inward_ok, c[jnp.minimum(idx, _MAX_BINS - 1)], jnp.inf)
        # Median of the ``n_in`` real values in each row, which sort first. For
        # odd ``n_in`` the two middle indices below coincide; for even they
        # are the two middle values, whose mean is the median.
        srt = jnp.sort(inward, axis=1)
        n_in = jnp.sum(inward_ok, axis=1)  # 1..window while j <= nb - 2
        lo_mid = jnp.take_along_axis(
            srt, (jnp.maximum(n_in - 1, 0) // 2)[:, None], axis=1
        )[:, 0]
        hi_mid = jnp.take_along_axis(srt, (n_in // 2)[:, None], axis=1)[:, 0]
        med = jnp.where(n_in > 0, (lo_mid + hi_mid) / 2, 0.0)
        ok = (j <= nb - 2) & (c > 0) & (c >= frac * med)
        if contiguous:
            ok &= jnp.all(~inward_ok | (inward > 0), axis=1)
        # No bin passed: with the contiguity test, past the far end, so that
        # lo > hi below and the scan reruns without it.
        none = nb if contiguous else nb - 1
        return jnp.min(jnp.where(ok, j, none))

    # The bins in reverse order, so that the same scan finds the far end. This
    # reverses only the first ``nb``, not the padding, hence the index.
    reverse = jnp.where(j < nb, count[jnp.clip(nb - 1 - j, 0, _MAX_BINS - 1)], 0.0)

    def scan(*, contiguous: bool) -> tuple[Array, Array]:
        lo = first(count, contiguous=contiguous)
        return lo, nb - 1 - first(reverse, contiguous=contiguous)

    # Without the contiguity test the fullest bin passes from both sides (its
    # inward median is at most itself), so the scan from the left stops at or
    # before it, the scan from the right at or after it, and lo <= hi.
    # Both scans are run, since which is needed is only known from the first;
    # ``redo`` picks the second when the contiguity test left nothing.
    lo_c, hi_c = scan(contiguous=True)
    lo_f, hi_f = scan(contiguous=False)
    redo = lo_c > hi_c
    lo, hi = jnp.where(redo, lo_f, lo_c), jnp.where(redo, hi_f, hi_c)
    # The cut is the lower edge of the first bin and the upper edge of the last.
    return edges[jnp.clip(lo, 0, _MAX_BINS)], edges[jnp.clip(hi + 1, 0, _MAX_BINS)]
