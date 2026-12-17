"""One-call, end-to-end path fitting: order, refine, and train.

Collapses the multi-step recipe in the quickstart and autoencoder guides
(:func:`~phasecurvefit.orderers.default_pipeline` feeding a
:class:`~phasecurvefit.nn.TrackTrainer`) into a single function, for
callers who want a fitted track without assembling the steps themselves.
"""

__all__: tuple[str, ...] = ("TrackEnsemble", "bootstrap_track", "fit_track")

from collections.abc import Callable, Mapping
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import StateMetadata
from phasecurvefit._src.custom_types import VectorComponents
from phasecurvefit._src.nn.plan import Plan
from phasecurvefit._src.nn.result import AutoencoderResult
from phasecurvefit._src.nn.track_net import AbstractTrackNet
from phasecurvefit._src.nn.track_trainer import TrackTrainer
from phasecurvefit._src.orderers.default_pipeline import default_pipeline
from phasecurvefit._src.som import SOMMixture

_DEFAULT_MIXTURE = SOMMixture()


def fit_track(
    positions: VectorComponents,
    velocities: VectorComponents,
    *,
    key: PRNGKeyArray,
    metadata: StateMetadata | None = None,
    weights: Float[Array, " N"] | None = None,
    position_errors: VectorComponents | None = None,
    n_prototypes: int = 15,
    outlier_mixture: SOMMixture | None = _DEFAULT_MIXTURE,
    trainer: TrackTrainer | None = None,
    plan: Plan | None = None,
    decoder: AbstractTrackNet
    | Callable[[PRNGKeyArray], AbstractTrackNet]
    | None = None,
    track_ends: Literal["half_max", "mask"] = "half_max",
) -> tuple[AbstractResult, AutoencoderResult, Float[Array, " n_epochs"]]:
    """Order, refine, and fit a smooth track through phase-space tracers.

    Runs :func:`~phasecurvefit.orderers.default_pipeline` (the MST backbone
    refined by a SOM stage), then trains a
    :class:`~phasecurvefit.nn.PathAutoencoder` on its ordering with a
    :class:`~phasecurvefit.nn.TrackTrainer` -- the same steps as the
    quickstart and autoencoder guides, in one call.

    For control over any individual step (a different orderer, a
    pre-built model, a decoder swap, ...), call the pieces directly instead;
    this is the convenience path, not a replacement for them.

    Parameters
    ----------
    positions, velocities
        Phase-space tracers.
    key
        The training key: the networks' initial weights and every epoch's
        key come from it.
    metadata
        Passed through to :func:`~phasecurvefit.orderers.default_pipeline`.
    weights
        Per-tracer weights, e.g. the density at each pixel of a density field.
        Passed to :func:`~phasecurvefit.orderers.default_pipeline`, whose result
        carries them on to the training.
    position_errors
        1-sigma measurement error of each tracer's position, as a dict with the
        same keys as ``positions`` and in their units (a Quantity if they are).
        Only the final fit uses them: the MST and SOM ordering ignore them. With
        ``trainer=TrackTrainer(membership=MixtureMembershipConfig())``
        they join the foreground width in the mixture likelihood, so the fitted
        width is the intrinsic width of the track and a poorly measured tracer
        neither pulls hard on the track nor counts as background for sitting
        off it. Without ``membership`` they weight each position residual by its
        inverse variance, a relative weighting and not a likelihood. ``None``
        (default) means no measurement error. Velocity errors are not used.
    n_prototypes
        Passed to :func:`~phasecurvefit.orderers.default_pipeline`.
    outlier_mixture
        A :class:`~phasecurvefit.som.SOMMixture` for the SOM stage of
        :func:`~phasecurvefit.orderers.default_pipeline`, which then leaves out
        of the ordering any tracer the curve-or-background mixture calls
        background. The encoder learns those tracers as non-members, so the
        track does not bend out to reach interlopers at the track's tips.
        Defaults to ``SOMMixture()``. A fit that calls most tracers background,
        as it does when they fill their own bounding box like a mask's pixels,
        keeps them all. ``None`` keeps every tracer in the ordering. With fewer
        than ``n_prototypes`` tracers the SOM stage, and so the rejection, is
        skipped. It works with ``weights``.
    trainer
        The :class:`~phasecurvefit.nn.TrackTrainer`. ``None`` uses its
        defaults.
    plan
        Epochs per training phase, a :class:`~phasecurvefit.nn.Plan`. ``None``
        is ``Plan()``: 800 encoder, 100 decoder and 200 joint epochs.
    decoder
        The track net, passed to :meth:`~phasecurvefit.nn.TrackTrainer.init`:
        ``None`` (a q-only ``TrackNet``), a module such as a
        ``PhaseSpaceTrackNet``, or a callable from a key to one.
    track_ends
        How the result's ``track_range`` finds the ends of the curve; see
        :meth:`~phasecurvefit.nn.TrackTrainer.result`.

    Returns
    -------
    ordering_result : AbstractResult
        What :func:`~phasecurvefit.orderers.default_pipeline` produced --
        useful on its own for diagnosing the ordering stage independently of
        the fit.
    autoencoder_result : AutoencoderResult
        The trained result: call it with a ``gamma`` value to interpolate
        along the fitted track, or read ``.model`` for the network itself.
    losses : Array
        Training losses, for diagnosing convergence.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf
    >>> ang = jnp.linspace(0.0, jnp.pi, 60)
    >>> pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    >>> vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    >>> plan = pcf.nn.Plan(encoder=5, decoder=5, joint=5)
    >>> ordering, fitted, losses = pcf.fit_track(
    ...     pos, vel, key=jax.random.key(0), n_prototypes=12, plan=plan
    ... )
    >>> int(ordering.n_visited)
    60
    >>> fitted.model.normalizer.n_spatial_dims
    2

    """
    ordering_result = default_pipeline(
        positions,
        velocities,
        metadata=metadata,
        weights=weights,
        position_errors=position_errors,
        n_prototypes=n_prototypes,
        outlier_mixture=outlier_mixture,
    )
    trainer = TrackTrainer() if trainer is None else trainer
    plan = Plan() if plan is None else plan
    state = trainer.init(
        key, positions, velocities, ordering_result, plan=plan, decoder=decoder
    )
    data = trainer.prepare(positions, velocities, ordering_result)
    # Explicit counts, not the eager-only `num_epochs=None`, so this traces.
    counts = dict(zip(("encoder", "decoder", "joint"), plan.counts, strict=True))
    state, info = trainer.run(state, data, num_epochs=counts)
    autoencoder_result = trainer.result(
        state, positions, velocities, ordering_result, track_ends=track_ends
    )
    return ordering_result, autoencoder_result, info.loss


class TrackEnsemble(ReprMixin, eqx.Module):
    r"""A fit to the data and fits to bootstrap resamples of it.

    Made by :func:`bootstrap_track`. ``reference`` is the track fitted to all
    the data, and ``members`` are the tracks fitted to resamples. The spread of
    the members about the reference is the track's uncertainty.

    Each fit has its own $\gamma$, so members are compared with the reference
    in space: at a point on the reference, a member's offset is the vector
    from that point to the member's nearest point, minus its component along
    the reference's tangent.

    Attributes
    ----------
    reference : AutoencoderResult
        The track fitted to all the data.
    members : tuple[AutoencoderResult, ...]
        The tracks fitted to the resamples.

    :meth:`offsets` and :meth:`radius` only call each track on $\gamma$ and
    read its ``track_range``, so code that uses the band should not depend on
    the members being :class:`~phasecurvefit.nn.AutoencoderResult`.

    """

    reference: AutoencoderResult
    members: tuple[AutoencoderResult, ...]

    def offsets(
        self, gamma: Float[Array, " G"], /, *, n_dense: int = 1000
    ) -> Float[Array, "M G D"] | Any:
        r"""Offset of each member from the reference, across the reference.

        Parameters
        ----------
        gamma
            Points on the reference, as its own $\gamma$ (within
            ``reference.track_range``).
        n_dense
            Points at which each member's track is evaluated, over its
            ``track_range``, to find the one nearest each reference point.

        Returns
        -------
        Array
            The perpendicular offsets, with shape ``(n_members, len(gamma),
            n_spatial_dims)`` and the last axis in the order of the position
            components. With Quantity tracks they are a Quantity in the unit
            of the first position component. NaN where a member's nearest
            point is one of its ends, which means its track stops short of
            that reference point.

        """
        values, wrap = self._offsets(gamma, n_dense)
        return wrap(values)

    def _offsets(
        self, gamma: Float[Array, " G"], n_dense: int, /
    ) -> tuple[Float[Array, "M G D"], Any]:
        """Offsets as bare values, and a function that puts their unit back."""
        ref = self.reference
        gamma = jnp.atleast_1d(jnp.asarray(gamma))
        q = ref(gamma)
        keys = list(q)

        # Quantities are read in the first component's unit, as offsets are.
        unit = getattr(q[keys[0]], "unit", None)
        qtype = type(q[keys[0]])

        def wrap(a: Array, /) -> Any:
            return a if unit is None else qtype(a, unit)

        def stack(q: Mapping[str, Array], /) -> Float[Array, "N D"]:
            return jnp.stack(
                [q[k] if unit is None else q[k].ustrip(unit) for k in keys],  # type: ignore[attr-defined]  # Quantity iff unit
                axis=-1,
            )

        c = stack(q)
        dc = jax.vmap(jax.jacfwd(lambda g: stack(ref(g))))(gamma)
        t = dc / jnp.linalg.norm(dc, axis=-1, keepdims=True)

        def one(member: AutoencoderResult, /) -> Float[Array, "G D"]:
            if member.track_range is None:  # pragma: no cover - training sets it
                msg = "every member needs a track_range."
                raise ValueError(msg)
            lo, hi = member.track_range
            v = stack(member(jnp.linspace(lo, hi, n_dense)))
            i = jnp.argmin(jnp.sum((v[None] - c[:, None]) ** 2, axis=-1), axis=1)
            d = v[i] - c
            d = d - jnp.sum(d * t, axis=-1, keepdims=True) * t
            stops_short = (i == 0) | (i == n_dense - 1)
            return jnp.where(stops_short[:, None], jnp.nan, d)

        return jnp.stack([one(m) for m in self.members]), wrap

    def radius(
        self, gamma: Float[Array, " G"], /, level: float = 0.68, *, n_dense: int = 1000
    ) -> Float[Array, " G"] | Any:
        r"""Radius of the tube about the reference that holds ``level`` of the members.

        At each point it is the ``level`` quantile of the members' distances
        from the reference (the norms of :meth:`offsets`). A member whose
        track stops short of that point counts as outside the tube, so the
        radius is NaN where fewer than ``level`` of the members reach. Plot
        the reference with this radius on either side of it.

        It measures the variance of the fit and not its bias, so where the
        track bends the true curve can lie outside it more often than
        ``level`` implies; see the explanation page on track uncertainty.

        With Quantity tracks it is a Quantity, in the unit of the first
        position component, as :meth:`offsets` is.

        """
        values, wrap = self._offsets(gamma, n_dense)
        dist = jnp.linalg.norm(values, axis=-1)
        r = jnp.quantile(jnp.where(jnp.isnan(dist), jnp.inf, dist), level, axis=0)
        return wrap(jnp.where(jnp.isinf(r), jnp.nan, r))


def _take(tree: Any, idx: Array, /) -> Any:
    """``tree[idx]`` leafwise; a Quantity is a pytree with its value as one leaf."""
    return jax.tree.map(lambda v: jnp.asarray(v)[idx], tree)


def bootstrap_track(
    positions: VectorComponents,
    velocities: VectorComponents,
    *,
    key: PRNGKeyArray,
    n_samples: int = 20,
    weights: Float[Array, " N"] | None = None,
    position_errors: VectorComponents | None = None,
    **fit_options: Any,
) -> TrackEnsemble:
    """Fit a track and its uncertainty, by refitting bootstrap resamples.

    Runs :func:`fit_track` once on all the data, then ``n_samples`` more times,
    each on ``N`` tracers drawn from the ``N`` with replacement and with its own
    training key. Every stage is refitted, so the spread of the members covers
    the ordering, the outlier clipping, the membership, the training and the
    noise in the data.

    A resample repeats some tracers and leaves out others. Repeats are passed as
    repeated rows, so ``weights`` stay free for their own meaning.

    Parameters
    ----------
    positions, velocities
        Phase-space tracers.
    key
        Split once for the reference fit and once for each member.
    n_samples
        Number of resamples. Each costs one :func:`fit_track`.
    weights
        Per-tracer weights, as in :func:`fit_track`. A resampled tracer keeps
        its weight. A bootstrap treats each tracer as one independent draw, so
        it gives an honest uncertainty only when the tracers are independent,
        for example stars, and not the pixels of an image.
    position_errors
        Per-tracer position errors, as in :func:`fit_track`. A resampled tracer
        keeps its errors, and the positions are not perturbed, since the
        resample already carries their noise. The band is still the spread from
        resampling: it narrows where the tracers are precise, and does not add
        the measurement error on top.
    **fit_options
        Any other option of :func:`fit_track`, such as ``trainer``, ``plan`` or
        ``outlier_mixture``, passed to every call.

    Returns
    -------
    TrackEnsemble
        The full-data fit and the fits to the resamples.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf
    >>> ang = jnp.linspace(0.0, jnp.pi, 60)
    >>> pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    >>> vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    >>> plan = pcf.nn.Plan(encoder=5, decoder=5, joint=5)
    >>> ens = pcf.bootstrap_track(
    ...     pos, vel, key=jax.random.key(0), n_samples=2, n_prototypes=12, plan=plan
    ... )
    >>> len(ens.members)
    2
    >>> gamma = jnp.linspace(*ens.reference.track_range, 5)
    >>> ens.offsets(gamma).shape
    (2, 5, 2)

    """
    if n_samples < 1:
        msg = f"n_samples must be >= 1, got {n_samples}."
        raise ValueError(msg)

    def fit(
        pos: VectorComponents,
        vel: VectorComponents,
        w: Float[Array, " N"] | None,
        err: VectorComponents | None,
        k: PRNGKeyArray,
        /,
    ) -> AutoencoderResult:
        return fit_track(
            pos, vel, key=k, weights=w, position_errors=err, **fit_options
        )[1]

    n = jnp.shape(next(iter(positions.values())))[0]
    key_ref, *keys = jr.split(key, n_samples + 1)
    reference = fit(positions, velocities, weights, position_errors, key_ref)
    members = []
    # ponytail: a Python loop; each iteration is a whole fit_track.
    for k in keys:
        key_draw, key_fit = jr.split(k)
        idx = jr.randint(key_draw, (n,), 0, n)
        pos, vel = _take((positions, velocities), idx)
        w = None if weights is None else jnp.asarray(weights)[idx]
        err = None if position_errors is None else _take(position_errors, idx)
        members.append(fit(pos, vel, w, err, key_fit))
    return TrackEnsemble(reference=reference, members=tuple(members))
