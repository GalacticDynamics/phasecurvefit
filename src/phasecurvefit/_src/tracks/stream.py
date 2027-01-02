r"""Streams as NumPyro distributions. Needs the ``numpyro`` extra."""

__all__: tuple[str, ...] = (
    "StreamDist",
    "stream",
    "uniform_background",
)

import itertools
from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jaxtyping import Array, Bool, Float, PRNGKeyArray
from numpyro import handlers
from numpyro.distributions import constraints
from numpyro.primitives import _PYRO_STACK

from .frame import _join
from .track import AbstractTrack, VelocityTie
from phasecurvefit._src.checks import check_weights


def _log(x: Array, /) -> Array:
    """``log(x)``, with a zero gradient where it is ``-inf``."""
    positive = x > 0
    return jnp.where(positive, jnp.log(jnp.where(positive, x, 1.0)), -jnp.inf)


def _errors(err: Any, frame_err: Callable[[Any], Array], n: int, what: str, /) -> Array:
    """Per-star errors ``(..., n)`` in the model frame; 0 for ``None``."""
    if err is None:
        return jnp.zeros(n)
    out = frame_err(err) if isinstance(err, Mapping) else jnp.asarray(err)
    if out.ndim == 0 or out.shape[-1] != n:
        msg = f"{what} needs {n} columns, one per component; got shape {out.shape}."
        raise ValueError(msg)
    return out


class StreamDist(dist.Distribution):  # type: ignore[misc]  # NumPyro is untyped
    r"""The distribution of a star's model-frame coordinates around a track.

    A star belongs to the stream with probability ``f``. Then it has a $\gamma$
    drawn from the track's line density, on a grid, and scatters about the track
    there with the track's width. Otherwise it comes from ``bg``. Both choices are
    summed out in `log_prob` (Hogg, Bovy & Lang 2010, sec. 3, for the background).

    It is generative: `sample` draws synthetic stars, so ``Predictive`` works, and
    `log_prob` is their exact density.

    Parameters
    ----------
    track
        An `~phasecurvefit.tracks.AbstractTrack`. Its curve, widths and line density
        are evaluated on the grid when the distribution is made.
    f
        Prior membership, a scalar or one per star: 1 for a known member and 0 for a
        known interloper. Keep an ``f`` you optimise inside (0, 1): its gradient at
        the end points leaves out the component that is absent there.
    bg
        The background, a NumPyro distribution with the same event shape, such as
        ``dist.Uniform(lo, hi).to_event(1)``. It has no density outside its support.
    n_grid
        Points of $\gamma$, evenly spaced over ``track.gamma_range``. Neighbouring
        points should be no further apart than about twice the track's width, or the
        stream becomes a row of beads.
    err, verr
        Per-star 1-sigma errors of the positions and velocities, added in quadrature
        to the widths: arrays ``(N, Dq)`` and ``(N, Dp)`` in the model frame, or
        dicts of physical components. They are part of the distribution, so samples
        carry them too.
    tie
        A `~phasecurvefit.tracks.VelocityTie`, which adds velocities to a track that
        has none. Refused for a track with its own velocity curve; use
        `~phasecurvefit.tracks.NNTrack.coupling_log_prior` for that.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import numpyro.distributions as dist
    >>> import phasecurvefit.numpyro as pnp
    >>> from phasecurvefit.tracks import Frame, FunctionTrack

    >>> arc = lambda g: {"x": jnp.cos(g), "y": jnp.sin(g)}
    >>> frame = Frame.from_data(arc(jnp.linspace(-1.0, 1.0, 50)))
    >>> track = FunctionTrack(arc, frame).with_width(0.05)
    >>> bg = dist.Uniform(-4 * jnp.ones(2), 4.0).to_event(1)
    >>> d = pnp.StreamDist(track, f=0.9, bg=bg)
    >>> w = d.sample(jr.key(0), (100,))
    >>> w.shape, d.log_prob(w).shape, d.membership(w).shape
    ((100, 2), (100,), (100,))

    """

    arg_constraints = {"f": constraints.unit_interval}  # noqa: RUF012  # NumPyro's convention
    support = constraints.real_vector
    pytree_data_fields = ("f", "bg", "grid", "log_pi", "loc", "scale", "err")
    has_rsample = False

    def __init__(
        self,
        track: AbstractTrack,
        /,
        *,
        f: Any,
        bg: dist.Distribution,
        n_grid: int = 64,
        err: Any = None,
        verr: Any = None,
        tie: VelocityTie | None = None,
        validate_args: bool | None = None,
    ) -> None:
        frame = track.frame
        n_q = frame.n_q
        if n_grid < 2:
            msg = f"n_grid needs at least 2 points, got {n_grid}."
            raise ValueError(msg)
        grid = jnp.linspace(*track.gamma_range, n_grid)
        self.f = jnp.asarray(f)
        self.bg = bg
        self.grid = grid
        self.loc = jax.vmap(track.mean)(grid)
        self.scale = jnp.exp(jax.vmap(track.log_sigma)(grid))
        self.log_pi = jax.nn.log_softmax(jax.vmap(track.log_density)(grid))
        if tie is not None:
            if track.has_velocity:
                msg = (
                    "tie= gives velocities to a track that has none; this track has "
                    "a velocity curve. For the prior on its direction use "
                    "track.coupling_log_prior."
                )
                raise ValueError(msg)
            if not frame.p_keys:
                msg = "tie= needs a frame with velocities."
                raise ValueError(msg)
            v, sigma_v = jax.vmap(lambda g: tie.mean_and_sigma(track, g))(grid)
            self.loc = jnp.concat([self.loc, v], axis=-1)
            self.scale = jnp.concat([self.scale, sigma_v], axis=-1)

        n = self.loc.shape[-1]
        if bg.event_shape != (n,):
            hint = (
                " The track has no velocity curve, so its stars are positions alone: "
                "frame.stack(q)."
                if n == n_q and frame.p_keys
                else ""
            )
            msg = f"bg has event shape {bg.event_shape}; the track needs ({n},).{hint}"
            raise ValueError(msg)
        if verr is not None and n == n_q:
            msg = "verr= needs velocities: a velocity curve, or tie=."
            raise ValueError(msg)
        self.err = _join(
            _errors(err, frame.sigma_to_model, n_q, "err"),
            _errors(verr, frame._velocity_sigma, n - n_q, "verr"),  # noqa: SLF001
        )
        super().__init__(
            batch_shape=jnp.broadcast_shapes(
                self.f.shape, bg.batch_shape, self.err.shape[:-1]
            ),
            event_shape=(n,),
            validate_args=validate_args,
        )

    # --- density -----------------------------------------------------------------

    def _member(self, err: Array, /) -> dist.Distribution:
        """Return a member's distribution: a mixture over the grid of gamma."""
        scale = jnp.sqrt(jnp.square(self.scale) + jnp.square(err)[..., None, :])
        # One NaN error would fail the check, and no star could be drawn.
        points = dist.Normal(self.loc, scale, validate_args=False).to_event(1)
        log_pi = jnp.broadcast_to(self.log_pi, points.batch_shape)
        return dist.MixtureSameFamily(dist.Categorical(logits=log_pi), points)

    def _terms(self, w: Array, /) -> tuple[Array, Array, Array, Array]:
        """Return each star's log densities, and whether its row is valid.

        They are the member's at each grid point, without the prior ``f``; the
        member's in all, with it; and the star's. A row that is not finite, or whose
        variance overflows, is evaluated at 0 and flagged, so it cannot put NaN in the
        gradient of the others.
        """
        # A fill value such as 1e20 is finite, and this term of the density is not.
        fits = jnp.isfinite(2 * jnp.pi * jnp.square(self.err))
        ok = jnp.all(jnp.isfinite(w), axis=-1) & jnp.all(fits, axis=-1)
        w = jnp.where(ok[..., None], w, 0.0)
        member = self._member(jnp.where(fits, self.err, 0.0)).component_log_probs(w)
        support = self.bg.support
        if support is None:
            log_bg = self.bg.log_prob(w)
        else:
            # NumPyro's Uniform returns its density outside its bounds as well.
            inside = support(w)
            safe = jnp.where(inside[..., None], w, support.feasible_like(w))
            log_bg = jnp.where(inside, self.bg.log_prob(safe), -jnp.inf)
        total = _log(self.f) + jax.nn.logsumexp(member, axis=-1)
        background = _log(1 - self.f) + log_bg
        # A star that neither can make has -inf, and logaddexp(-inf, -inf) a NaN
        # gradient, which an absent star would pass on through its weight of 0.
        possible = jnp.isfinite(total) | jnp.isfinite(background)
        lp = jnp.logaddexp(jnp.where(possible, total, 0.0), background)
        return member, total, jnp.where(possible, lp, -jnp.inf), ok

    def log_prob(
        self,
        value: Float[Array, "*B D"],
        intermediates: Any = None,  # noqa: ARG002  # NumPyro's signature
    ) -> Float[Array, "*B"]:
        r"""Return each star's log density, summed over $\gamma$ and membership.

        It is per unit volume of the model frame. A row that is not finite, or whose
        error is too large to square, gives NaN and has a zero gradient, so masking
        it is enough to pad an array.
        """
        _, _, lp, ok = self._terms(value)
        return jnp.where(ok, lp, jnp.nan)

    def posterior(self, w: Float[Array, "*B D"], /) -> dict[str, Float[Array, "*B"]]:
        r"""Return each star's membership probability and its $\gamma$.

        The dict has one array per key, with one entry per star:

        - ``p_member``: probability of belonging to the stream and not the background;
        - ``gamma_mean``: posterior mean of $\gamma$, given that the star is a member;
        - ``gamma_std``: posterior standard deviation of $\gamma$, given that it is a
          member.
        """
        member, total, lp, ok = self._terms(w)
        resp = jax.nn.softmax(member, axis=-1)
        mean = resp @ self.grid
        var = jnp.sum(resp * jnp.square(self.grid - mean[..., None]), axis=-1)
        # A star that neither can make has p = 0, not 0 / 0.
        possible = jnp.isfinite(total)
        p = jnp.where(possible, jnp.exp(total - jnp.where(possible, lp, 0.0)), 0.0)
        out = {"p_member": p, "gamma_mean": mean, "gamma_std": jnp.sqrt(var)}
        return {name: jnp.where(ok, x, jnp.nan) for name, x in out.items()}

    def membership(self, w: Float[Array, "*B D"], /) -> Float[Array, "*B"]:
        """Return each star's probability of belonging to the stream."""
        return self.posterior(w)["p_member"]

    # --- sampling ------------------------------------------------------------------

    def sample(
        self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()
    ) -> Float[Array, "*B D"]:
        """Draw stars, ``sample_shape + batch_shape + event_shape``."""
        which = dist.Categorical(probs=jnp.stack([self.f, 1 - self.f], axis=-1))
        mix = dist.MixtureGeneral(
            which, [self._member(self.err), self.bg], support=constraints.real_vector
        )
        return mix.sample(key, sample_shape)


# --- backgrounds -------------------------------------------------------------


def uniform_background(
    w: Float[Array, "*B D"],
    mask: Bool[Array, "*B"] | None = None,
    inflate: float = 1.0,
) -> dist.Distribution:
    """Return a uniform background over the box that holds the stars.

    Parameters
    ----------
    w
        Stars in the model frame. Rows that are not finite are left out. The box holds
        the stars of every leading axis, such as several streams.
    mask
        Which stars count. Leave out padding and stars of weight 0.
    inflate
        Factor on the extent of each axis, as in
        `~phasecurvefit.nn.uniform_background_density`. Use more than 1 if the
        survey reaches past the stars. An axis with no extent is given 1.

    """
    if inflate <= 0:
        msg = f"inflate must be positive, got {inflate}."
        raise ValueError(msg)
    keep = jnp.all(jnp.isfinite(w), axis=-1)
    keep = (keep if mask is None else keep & mask).reshape(-1, 1)
    w = w.reshape(-1, w.shape[-1])
    lo = jnp.min(jnp.where(keep, w, jnp.inf), axis=0)
    hi = jnp.max(jnp.where(keep, w, -jnp.inf), axis=0)
    flat = hi <= lo
    pad = jnp.where(flat, 0.5, 0.5 * (inflate - 1) * (hi - lo))
    return dist.Uniform(lo - pad, hi + pad).to_event(1)


# --- the sub-model -----------------------------------------------------------


def _check_stars(
    w: Array, d: StreamDist, track: AbstractTrack, dim: int, n: int | None, /
) -> int:
    """Check the shape of the stars and return how many there are."""
    if w.ndim < 2 or w.shape[-1:] != d.event_shape:
        hint = ""
        if w.ndim < 2:
            hint = " It has one row per star, even for one star."
        elif d.event_shape == (track.frame.n_q,):
            hint = " The track has no velocity curve: pass frame.stack(q)"
            hint += ", or tie=." if track.frame.p_keys else "."
        msg = f"w needs shape (N, {d.event_shape[0]}), got {w.shape}.{hint}"
        raise ValueError(msg)
    if w.ndim < 1 - dim:
        msg = f"w has batch shape {w.shape[:-1]}; the stars are in a plate at {dim}."
        raise ValueError(msg)
    size = w.shape[dim - 1]
    if n is not None and n != size:
        msg = f"n={n}, but w has {size} stars."
        raise ValueError(msg)
    return size


def _plate_shape(d: StreamDist, per_star: Mapping[str, Any], /) -> tuple[int, ...]:
    """Return the shape of the active plates, which everything per star must have."""
    plates = [h for h in _PYRO_STACK if isinstance(h, numpyro.plate)]
    batch = [1] * max(-h.dim for h in plates)
    for h in plates:
        batch[h.dim] = h.subsample_size
    shape = tuple(batch)
    for what, x in per_star.items():
        if x is not None and jnp.shape(x) != shape:
            msg = f"{what} has batch shape {jnp.shape(x)}; the plates give {shape}."
            raise ValueError(msg)
    # NumPyro would broadcast a stray axis into a sum over pairs of stars.
    if jnp.broadcast_shapes(d.batch_shape, shape) != shape:
        msg = (
            f"f, bg, err and verr have batch shape {d.batch_shape}; the plates give "
            f"{shape}."
        )
        raise ValueError(msg)
    return shape


def stream(
    name: str,
    track: AbstractTrack,
    w: Float[Array, "N D"] | None,
    /,
    *,
    f: Any,
    bg: dist.Distribution,
    n: int | None = None,
    mask: Bool[Array, " N"] | None = None,
    weights: Float[Array, " N"] | None = None,
    err: Any = None,
    verr: Any = None,
    tie: VelocityTie | None = None,
    n_grid: int = 64,
    plate_dim: int | None = None,
) -> StreamDist:
    r"""Add a stream to a NumPyro model: one sample site for all its stars.

    It is ``numpyro.sample`` of a `StreamDist` in a plate over the stars, with every
    name under ``name``:

    - ``{name}/w``: the stars, observed unless ``w`` is ``None``;
    - ``{name}/p_member`` and ``{name}/gamma_mean``: deterministic sites, each
      star's membership probability and mean $\gamma$;
    - ``{name}/stars``: the plate.

    Terms about the track and not the stars, such as a coupling, do not go in here:
    add them to your model once, with ``numpyro.factor`` or an observed site.

    Parameters
    ----------
    name
        Prefix of the sites. Give each stream its own.
    track, f, bg, err, verr, tie, n_grid
        See `StreamDist`.
    w
        The stars in the model frame, from ``track.frame.stack``. ``None`` samples
        ``n`` stars instead. Inside plates of your own it has their axes too, in
        NumPyro's layout.
    n
        Number of stars to sample when ``w`` is ``None``.
    mask
        Which stars count. A star left out adds nothing to the density, and its row
        may be NaN.
    weights
        Weight of each star, finite and not negative, and at least one of them
        positive. They act as counts: a star of weight 2 is two stars, and one of
        weight 0 is absent, as if masked. Pass ``mask=weights > 0`` to
        `uniform_background`. ``p_member`` still has a value for an absent star, NaN
        if its row is not finite.
    plate_dim
        Dimension of the plate. ``None`` lets NumPyro choose the next free one.

    Returns
    -------
    StreamDist
        The distribution of one star.

    Raises
    ------
    ValueError
        If shapes do not match, or if ``weights`` are negative, not finite or all zero.

    """
    if plate_dim is None:  # the one NumPyro would pick
        taken = {h.dim for h in _PYRO_STACK if isinstance(h, numpyro.plate)}
        plate_dim = next(i for i in itertools.count(-1, -1) if i not in taken)
    d = StreamDist(track, f=f, bg=bg, n_grid=n_grid, err=err, verr=verr, tie=tie)
    if w is not None:
        n = _check_stars(w, d, track, plate_dim, n)
    elif n is None:
        msg = "stream needs stars: pass w, or n to sample some."
        raise ValueError(msg)

    with handlers.scope(prefix=name), numpyro.plate("stars", n, dim=plate_dim):
        per_star = {"mask": mask, "weights": weights}
        if w is not None:
            per_star["w"] = w[..., 0]
        shape = _plate_shape(d, per_star)
        on: Any = True if mask is None else jnp.asarray(mask, dtype=bool)
        scale: Any = 1.0
        if weights is not None:
            checked = check_weights(jnp.ravel(weights), int(jnp.size(weights)))
            scale = checked.reshape(shape)
            on = on & (scale > 0)
            scale = jnp.where(scale > 0, scale, 1.0)  # handlers.scale refuses 0
        with handlers.mask(mask=on), handlers.scale(scale=scale):
            stars = numpyro.sample("w", d, obs=w)
        post = d.posterior(stars)
        numpyro.deterministic("p_member", post["p_member"])
        numpyro.deterministic("gamma_mean", post["gamma_mean"])
    return d
