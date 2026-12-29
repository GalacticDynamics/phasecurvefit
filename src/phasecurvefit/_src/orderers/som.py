"""The Self-Organizing Map orderer.

Trains a 1-D SOM on the tracers and orders them by their arc-length projection
onto the trained backbone. Most useful as a *refinement* stage after another
orderer -- the prototypes average over local noise, so the ordering is robust
to the small mistakes a greedy walk or an MST backbone makes in dense or
self-overlapping regions -- but it runs standalone too.

References
----------
Starkman, N., Bovy, J., Webb, J. J., Calvetti, D., & Somersalo, E. (2023).
*On the Fast Track: Rapid construction of stellar stream paths.*
MNRAS 522(4), 5022-5036. https://arxiv.org/abs/2212.00949

If you use this orderer in published work, please cite that paper. It
deviates from the paper's method in nine places, listed in full in
:doc:`/explanation/som` -- they matter to anyone citing it for results
produced here.

"""

__all__: tuple[str, ...] = ("SOMOrderer", "SOMState")

import copy
import dataclasses
import warnings
from typing import ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from .base import (
    _NOT_CALLER,
    AbstractOrderer,
    OrderInfo,
    check_fitted_size,
    static_scalar,
    ustrip_scalar,
)
from .result import OrderingResult
from phasecurvefit._src import som as _som
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.checks import (
    check_metric_scale,
    check_nan_policy,
    check_velocities,
    value_error_if,
)
from phasecurvefit._src.custom_types import (
    ArrayComponents,
    BSzN,
    FSz0,
    ISzN,
    VectorComponents,
)
from phasecurvefit._src.metrics import (
    AbstractDistanceMetric,
    FullPhaseSpaceDistanceMetric,
    SpatialDistanceMetric,
)
from phasecurvefit._src.phasespace import safe_norm

# Rank correlation between the prior ordering and the refined one, below which
# the disagreement is worth a warning. Empirical; see ``_warn_if_disagrees``.
_DISAGREE_WARN = 0.5


def _unit_mixture(
    mixture: "_som.SOMMixture | None", unit: FSz0, n_dims: int, /
) -> "_som.SOMMixture | None":
    """Put an explicit ``background_density`` in the unit frame of ``unit``.

    The density is per length**D in the caller's units, so in the frame where
    lengths are divided by ``unit`` it is multiplied by ``unit`` D times. ``unit``
    may be a tracer, which the frozen dataclass's validation cannot take, so it is
    set on a copy. One factor at a time: ``unit ** D`` can overflow where the
    product, with a density that small, does not.
    """
    if mixture is None or mixture.background_density is None:
        return mixture
    rho = jnp.asarray(mixture.background_density)
    for _ in range(n_dims):
        rho = rho * unit
    mixture = copy.copy(mixture)
    object.__setattr__(mixture, "background_density", rho)
    return mixture


_is_concrete = _som._is_concrete  # noqa: SLF001


def _scale_is_nonzero(scale: float | FSz0, /, *, remedy: str) -> bool:
    """Whether ``scale`` asks for velocity to participate.

    Both callers use this to choose a *metric object*, which is a static
    decision: it selects which Python class runs, not a number, so it cannot
    be deferred to ``lax.cond`` the way an arithmetic branch could. A traced
    scale therefore cannot answer it at all, and JAX's own message --
    "Attempted boolean conversion of traced array with shape bool[]" --
    names neither the field nor the way out. Raise one that does.

    The rule is "the value has to be knowable here", not "we are inside a
    transform": ``_is_concrete`` is false only when there is genuinely
    no value yet. A ``grad`` trace carries a concrete primal and passes; an
    abstract ``jit`` trace does not. A Python ``float`` handed to
    ``filter_jit`` stays static, so the ordinary path never reaches this.
    """
    if not _is_concrete(scale):
        msg = (
            "metric_scale has no value while tracing, so whether it is zero "
            "cannot be answered here. That choice is static -- it selects a "
            f"distance metric, not a number. {remedy}"
        )
        raise TypeError(msg)
    return bool(scale != 0.0)


def _polyline_length(comps_q: VectorComponents, /) -> FSz0:
    """Total arc length of the polyline through ``comps_q``, in its given order.

    Uses ``safe_norm`` rather than ``jnp.linalg.norm``: a coincident pair of
    consecutive points is not exotic here -- the working set is a caller-
    supplied subset and can legitimately contain duplicated observations --
    and a bare norm's 0/0 gradient at a zero-length step would NaN every
    gradient flowing through the derived scale that uses this.
    """
    comps = sorted(comps_q)
    q = jnp.stack([comps_q[k] for k in comps], axis=-1)
    return jnp.sum(safe_norm(jnp.diff(q, axis=0)))


class SOMOrderer(AbstractOrderer):
    """Order tracers by projection onto a trained 1-D Self-Organizing Map.

    Parameters
    ----------
    n_prototypes
        Number of SOM prototypes, ``K``. More prototypes track finer structure
        at the cost of following noise; the paper finds results insensitive to
        the exact value above roughly 10 per distinct segment of the curve.
    metric
        Phase-space distance metric for the best-matching-unit search and the
        backbone assignment. ``None`` (the default) follows ``prior``: after a
        stage that used velocity it is
        :class:`~phasecurvefit.metrics.FullPhaseSpaceDistanceMetric`, and
        otherwise :class:`~phasecurvefit.metrics.SpatialDistanceMetric`.

        Ordering on position alone after a stage that used velocity undoes that
        stage's work: at a self-crossing the two branches are spatially
        coincident and only their velocities differ, so a position-only SOM
        re-conflates exactly what the earlier stage separated.

        ``metric`` must be symmetric in the two points it compares.
        :class:`~phasecurvefit.metrics.AlignedMomentumDistanceMetric` is not:
        it scores "forward along the direction of travel", which is what a
        greedy walk step needs and not what nearest-prototype means. Passing it
        collapses the lattice toward the curve's head.
    metric_scale
        Scale handed to ``metric``. ``None`` (the default) derives it as
        ``sigma_phys / (2 |v|)`` when following a velocity-aware ``prior``, and
        is ``0.0`` otherwise. The derived value makes the velocity term
        separate anti-parallel branches by about the distance the lattice can
        already resolve.

        Set it explicitly to override. It is a *time*, converting velocity
        differences into position units, so its right value depends on your
        unit system. Too large and "nearest prototype" becomes "nearest in
        velocity", which on a winding curve conflates points a whole turn
        apart. A non-zero value with
        :class:`~phasecurvefit.metrics.SpatialDistanceMetric`, which ignores
        it, is rejected at construction.
    n_epochs
        Number of batch-Kohonen epochs.
    sigma_start, sigma_end
        Neighbourhood width in lattice units at the first and last epoch,
        annealed geometrically. When ``prior`` is supplied, ``sigma_start=None``
        uses ``sigma_end`` instead: a wide start would smooth away the very
        ordering the prior stage just computed. Standalone, ``sigma_start=None``
        uses ``max(n_prototypes / 4, sigma_end)``, i.e. ``n_prototypes / 4``
        floored at ``sigma_end`` so the anneal is never inverted on a very small
        lattice.
    densify_factor
        Backbone samples per prototype segment.
    orient_by_velocity
        If ``True``, flip the result so the chord increases *along* the mean
        velocity, mirroring :class:`~phasecurvefit.orderers.MSTOrderer`'s
        option of the same name. The SOM has no progenitor anchor -- the paper
        fixes the lattice's first point to the origin (§2.2.2 step 1) and this
        implementation does not -- so a standalone ordering's direction is
        otherwise arbitrary: it comes from the sign of the initializer's
        principal-axis eigenvector, which is stable but meaningless.

        Note this **overrides** an inherited direction rather than deferring
        to it: chained after a stage that already fixed one, setting this can
        silently reverse that stage's choice. Default ``False``, matching
        ``MSTOrderer``.
    outlier_mixture
        A :class:`~phasecurvefit.som.SOMMixture` to reject outliers, or
        ``None`` (default) for none. Without it the SOM has no outlier
        rejection, and field contamination drags the backbone off the curve
        while the *ordering* still looks good. With it, each tracer's position
        is modelled as drawn either from the curve or from a flat background,
        and each tracer counts in the prototype update by its posterior
        membership. A tracer whose final membership is below 0.5 gets ``-1`` in
        :attr:`OrderingResult.indices` and ``nan`` in
        :attr:`OrderingResult.chord`, the same contract as a point a prior
        stage never visited. It combines with ``weights``: a weight multiplies
        a tracer's terms, so a tracer of weight ``w`` counts like ``w``
        coincident copies. The weights also set each segment's share of the
        members, so they shift every tracer's membership a little, but a weight
        does not scale its own tracer's membership directly. See
        :func:`phasecurvefit.som.fit` for the algorithm.
    nan_policy
        What to do with a NaN velocity when this stage reads velocities, i.e.
        with a velocity-aware ``metric`` or ``orient_by_velocity``. A
        position-only stage never reads them, so never raises.

        ``"raise"`` (default) raises :class:`ValueError` (under ``jit``, at run
        time, a JAX runtime error carrying the same message). ``"omit"``
        treats NaN as a missing measurement (catalogues often lack radial
        velocities): it is left out of the
        prototype velocity averages, a tracer whose ``metric`` distances are
        not all finite is matched by position alone, and it is skipped when
        orienting. More missing velocities move the ordering toward the
        position-only one.

        A zero velocity is data (a stationary tracer), not missing. An
        infinite one is neither, so it raises under either policy.

    Notes
    -----
    ``order()`` is JAX-traceable under ``jit``, ``vmap`` and ``grad``, both
    standalone and chained after another stage. Chained, the SOM keeps all
    ``N`` observations at a fixed shape and masks out the ones the prior stage
    left unvisited: they get zero weight in the fit and stay ``-1`` in
    :attr:`OrderingResult.indices`. The equi-frequency binning that seeds the
    lattice counts only the visited ones, in the prior stage's order. The
    disagreement warning needs concrete values, so it is skipped under
    ``jit`` and ``vmap``.

    ``weights`` are multiplicities: a tracer of weight ``w`` pulls on the
    lattice like ``w`` copies of it. A tracer of weight 0 is absent: it does
    not pull on the lattice or tilt the axis the lattice is seeded along, and
    it stays ``-1`` in :attr:`OrderingResult.indices`. ``position_errors``
    and ``velocity_errors`` are validated and carried on the result; the SOM
    does not use them.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    >>> ang = jnp.linspace(0.0, jnp.pi, 60)
    >>> pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    >>> vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}

    >>> result = pcf.order(pos, vel, pcf.orderers.SOMOrderer(n_prototypes=10))
    >>> int(result.n_visited)
    60

    The result carries both a smooth backbone and the arc-length chord:

    >>> result.backbone["x"].shape
    (46,)
    >>> result.chord.shape
    (60,)

    As a refinement stage after another orderer:

    >>> chain = pcf.orderers.MSTOrderer(k=8, jump_cap=3.0) | pcf.orderers.SOMOrderer(
    ...     n_prototypes=10
    ... )
    >>> int(pcf.order(pos, vel, chain).n_visited)
    60

    """

    n_prototypes: int = eqx.field(static=True, default=25)
    metric: AbstractDistanceMetric | None = eqx.field(static=True, default=None)
    # Not static: it may be a Quantity, which holds an array. A bare number
    # becomes a Python float, so the orderer still hashes (``ChainOrderer``).
    metric_scale: float | FSz0 | None = eqx.field(default=None, converter=static_scalar)
    n_epochs: int = eqx.field(static=True, default=10)
    sigma_start: float | None = eqx.field(static=True, default=None)
    sigma_end: float = eqx.field(static=True, default=0.7)
    densify_factor: int = eqx.field(static=True, default=5)
    orient_by_velocity: bool = eqx.field(static=True, default=False)
    outlier_mixture: _som.SOMMixture | None = eqx.field(static=True, default=None)
    nan_policy: Literal["raise", "omit"] = eqx.field(static=True, default="raise")

    __citation__: ClassVar[str] = "https://arxiv.org/abs/2212.00949"

    def __check_init__(self) -> None:
        """Reject invalid configuration early, at construction."""
        check_nan_policy(self.nan_policy)
        check_metric_scale(self.metric_scale)
        if self.metric is not None:
            # Documented on ``metric`` above; enforced here so the failure lands
            # at construction rather than deep inside a jitted fit.
            _som._check_symmetric(self.metric)  # noqa: SLF001
        # ``None``: ``sigma_start`` is still checked where it is resolved, in ``fit``.
        _som._check_schedule(  # noqa: SLF001
            self.n_prototypes, self.n_epochs, None, self.sigma_end
        )
        if self.densify_factor < 1:
            msg = f"densify_factor must be >= 1, got {self.densify_factor}."
            raise ValueError(msg)
        if self.outlier_mixture is not None and not isinstance(
            self.outlier_mixture, _som.SOMMixture
        ):
            msg = (  # type: ignore[unreachable]  # runtime check on a field given the wrong type
                f"outlier_mixture must be a phasecurvefit.som.SOMMixture or "
                f"None, got {type(self.outlier_mixture).__name__}."
            )
            raise TypeError(msg)
        # ``isinstance`` first: it is static, so naming a velocity-aware
        # metric explicitly skips the scale comparison below entirely and the
        # orderer stays buildable under ``jit`` with a traced scale.
        if (
            isinstance(self.metric, SpatialDistanceMetric)
            and self.metric_scale is not None
            and _scale_is_nonzero(
                self.metric_scale,
                remedy=(
                    "Use a concrete metric_scale, or build the orderer "
                    "outside the transform."
                ),
            )
        ):
            msg = (
                f"metric_scale={self.metric_scale} has no effect with "
                "SpatialDistanceMetric, which ignores it. For velocity to "
                "participate in the best-matching-unit search, pass "
                "metric=FullPhaseSpaceDistanceMetric() as well."
            )
            raise ValueError(msg)

    def _resolve_metric(
        self,
        sub_q: VectorComponents,
        sub_p: VectorComponents,
        prior: AbstractResult | None,
        mask: BSzN | None = None,
        /,
    ) -> tuple[AbstractDistanceMetric, float | FSz0]:
        """Pick the metric and scale, following ``prior`` when unset.

        A stage that orders on position alone, chained after one that used
        velocity, re-conflates whatever the earlier stage separated with it: at
        a self-crossing the two branches are spatially coincident and only
        their velocities differ. So when ``prior`` reports ``velocity_aware`` and
        neither ``metric`` nor ``metric_scale`` was set explicitly, use the
        phase-space metric with a scale derived from the data.

        The derived scale is ``sigma_phys / (2 |v|)``: it makes the velocity
        term separate anti-parallel branches by about the same distance the
        lattice can already resolve. Larger and "nearest prototype" becomes
        "nearest in velocity", which on a winding curve conflates points a whole
        turn apart.
        """
        follows_velocity = prior is not None and prior.velocity_aware

        # The metric and the scale are *independent* choices. Resolving them
        # together is what made naming a velocity-aware ``metric`` force the
        # scale to zero: the caller asked for more velocity awareness and got a
        # numerically position-only SOM, still reporting ``velocity_aware``.
        if self.metric is not None:
            metric = self.metric
        elif self.metric_scale is not None:
            # A non-zero scale is a request for velocity to participate, so pick
            # a metric that uses it rather than one that discards it. An
            # explicit zero is a request for position only.
            metric = (
                FullPhaseSpaceDistanceMetric()
                if _scale_is_nonzero(
                    self.metric_scale,
                    remedy=(
                        "Pass metric=FullPhaseSpaceDistanceMetric() (or "
                        "SpatialDistanceMetric()) explicitly, which makes "
                        "this inference unnecessary."
                    ),
                )
                else SpatialDistanceMetric()
            )
        else:
            metric = (
                FullPhaseSpaceDistanceMetric()
                if follows_velocity
                else SpatialDistanceMetric()
            )

        # ``None`` means "unset, derive"; every other value is an explicit
        # choice, ``0.0`` included -- testing truthiness here would make
        # ``metric_scale=0.0`` mean "unset" and quietly re-derive a non-zero
        # scale, which is the opposite of what the caller asked for.
        if self.metric_scale is not None:
            return metric, self.metric_scale
        if not (follows_velocity and metric.uses_velocity):
            # Nothing to derive: either there is no velocity-aware stage to
            # follow, or the metric discards the velocity term regardless.
            return metric, 0.0

        v = jnp.stack([sub_p[k] for k in sorted(sub_p)], axis=-1)
        # ``sub_q`` is already in the prior stage's order, so consecutive
        # differences are steps along the track. The padding after the visited
        # points repeats the last one, so its steps are exactly zero.
        length = _polyline_length(sub_q)
        sigma_phys = self.sigma_end * length / (self.n_prototypes - 1)
        # Over finite speeds only: one NaN made the median NaN, and the guard
        # below then silently set the scale -- and velocity awareness -- to 0.
        norm = jnp.linalg.norm(v, axis=-1)
        ok = jnp.isfinite(norm) if mask is None else jnp.isfinite(norm) & mask
        speed = jnp.nanmedian(jnp.where(ok, norm, jnp.nan))
        # A uniformly tiny (not zero) ``speed`` -- a near-static clump, or a
        # unit system where the numeric magnitude is small -- does not blow
        # this up: ``scale`` and ``speed`` are reciprocal by construction, so
        # a typical velocity's contribution to the metric, ``scale * speed``,
        # is ``sigma_phys / 2`` regardless of how small ``speed`` itself is.
        # Only an exact zero (guarded below) or an individual point whose
        # velocity is a large outlier relative to the median needs the guard.
        #
        # Left as a JAX scalar rather than ``float(scale)``: ``_train_and_project``
        # is ``eqx.filter_jit``-ed, which treats a Python float as static, so a
        # data-derived scale would trigger a recompile for every new dataset
        # (measured: 0.33 s vs 0.009 s on a cached shape).
        scale = jnp.where(speed > 0, sigma_phys / (2.0 * speed), 0.0)
        return metric, scale

    def _warn_if_disagrees(
        self,
        perm: ISzN,
        kept: BSzN,
        sub_q: VectorComponents,
        /,
    ) -> None:
        """Warn when the refined ordering disagrees wholesale with its input.

        Called only when the working set came from a prior stage, which is the
        state's own stored order: a ``prior`` handed to ``project`` alongside a
        fitted state is ignored, so it is not what the ordering is judged against.

        A refinement stage normally keeps most of the order it is handed and
        adjusts locally. Wholesale disagreement has two causes and this cannot
        tell them apart: the prior ordering was poor and the SOM genuinely
        overhauled it, or the lattice is too coarse for the curve and the SOM
        has tangled a good ordering. Both are worth a look, so the warning
        names the smoothing length and asks the caller to compare.

        ``_DISAGREE_WARN`` is empirical. Measured on a self-intersecting
        epitrochoid, a lattice that destroys the ordering scores 0.28 while
        every lattice that improves it scores 0.89 or above.
        """
        if not (_is_concrete(kept) and _is_concrete(perm)):
            # Under ``jit``/``vmap`` there is no value to judge or print. ``kept``
            # can be concrete while ``perm`` is mapped: a fitted state projected
            # over batched data.
            return
        # ``sub_q`` is in the prior stage's order, so the prior rank is just
        # position in the array. ``perm`` is the ordering ``order`` already
        # computed; inverting it gives each observation's new rank for the
        # price of a scatter, rather than a second sort.
        n = perm.shape[0]
        old_rank = jnp.arange(n)
        rank = jnp.zeros(n, dtype=perm.dtype).at[perm].set(old_rank)
        # A point ``outlier_mixture`` rejected sorts to the tail regardless
        # of its prior rank, which is rejection showing up as reordering, not
        # reordering itself. ``kept`` is also ``False`` on the padding slots a
        # prior stage left unvisited. Slicing on it is safe: ``kept`` has a
        # value here, checked above.
        old_rank, rank = old_rank[kept], rank[kept]
        if old_rank.shape[0] < 3:
            return
        rho = float(jnp.abs(jnp.corrcoef(old_rank, rank)[0, 1]))
        if rho >= _DISAGREE_WARN:
            return
        length = float(_polyline_length(sub_q))
        sigma_phys = self.sigma_end * length / (self.n_prototypes - 1)
        # The same fraction as ``sigma_phys / length``, with ``length`` cancelled
        # algebraically rather than divided out. A coincident working set makes
        # ``length`` exactly 0.0, and 0.0/0.0 raises -- which would turn a
        # best-effort diagnostic into the failure it was trying to describe.
        # ``n_prototypes >= 2`` is enforced above, so this cannot divide by zero.
        frac = 100 * self.sigma_end / (self.n_prototypes - 1)
        # ``length == 0`` (every working-set point coincident) makes
        # ``sigma_phys`` print as 0 -- pairing that with the same nonzero
        # ``frac`` reads as self-contradictory ("a smoothing length of 0,
        # 45% of the track"), even though both are individually correct.
        # Name the degeneracy instead of leaving the two numbers to clash.
        smoothing_clause = (
            f"a smoothing length of {sigma_phys:.3g} ({frac:.1f}% of the track)"
            if length > 0
            else f"a smoothing scale of {frac:.1f}% of the track (the track's "
            "own length is 0: every working-set point is coincident)"
        )
        warnings.warn(
            f"SOMOrderer's ordering disagrees with the one it was given (rank "
            f"correlation {rho:.2f}). Either the prior ordering was poor and this "
            f"is a genuine overhaul, or the lattice is too coarse for the curve "
            f"and has tangled a good ordering: n_prototypes={self.n_prototypes} "
            f"gives {smoothing_clause}, and any structure "
            f"finer than that is smoothed away. Compare the two orderings, and "
            f"raise n_prototypes if the curve turns or self-approaches more "
            f"tightly than the smoothing length.",
            UserWarning,
            skip_file_prefixes=_NOT_CALLER,
        )

    def _with_usys(self, usys: object, /) -> "SOMOrderer":
        # ``metric_scale`` is a time: a Quantity is stripped into ``usys``.
        if self.metric_scale is None:
            return self
        return dataclasses.replace(
            self,
            metric_scale=ustrip_scalar(self.metric_scale, usys),  # type: ignore[arg-type]
        )

    def num_steps(self, n_obs: int, /) -> int:  # noqa: ARG002
        """``n_epochs``."""
        return self.n_epochs

    def _init(
        self,
        key: PRNGKeyArray,  # noqa: ARG002
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> "SOMState":
        """Seed the lattice and resolve the metric; no epoch is run yet.

        Standalone the lattice is seeded along the principal axis
        (:func:`~phasecurvefit.som.init_prototypes`); after a ``prior`` stage,
        by equi-frequency binning along its ordering.
        """
        n_obs = int(next(iter(q.values())).shape[0])
        work, mask, n_vis = _working_set(prior, n_obs)
        sub_q, sub_p, sub_w = _gather(work, q, p, weights)
        # Train in a frame where the positions' extent is ~1: at SI or cgs
        # magnitudes the metrics' squared distances overflow float32 and the fit
        # collapses. ``unit`` is an exact power of two (``1.0`` for moderate
        # data), kept in the State so ``step`` and ``project`` use the same frame
        # and the results are scaled back.
        unit = _som._unit_length(sub_q)  # noqa: SLF001
        sub_q = {k: v / unit for k, v in sub_q.items()}
        # The standalone default, ``K / 4``, smooths over a quarter of the
        # lattice on the first epoch and erases the prior stage's ordering.
        # With one supplied there is nothing to discover globally, so start at
        # ``sigma_end`` and do only the local smoothing the SOM is here for.
        sigma_start = (
            self.sigma_end
            if self.sigma_start is None and prior is not None
            else self.sigma_start
        )
        start = _som._check_schedule(  # noqa: SLF001
            self.n_prototypes, self.n_epochs, sigma_start, self.sigma_end
        )
        metric, metric_scale = self._resolve_metric(sub_q, sub_p, prior, mask)
        if self.metric_scale is not None:
            # An explicit scale is length per velocity; a derived one already
            # came from the unit-frame ``sub_q``.
            metric_scale = metric_scale / unit
        sub_p = self._check_velocities(sub_p, metric)
        if prior is None and sub_w is not None:
            proto_q, proto_p = _seed_present(sub_q, sub_p, sub_w > 0, self.n_prototypes)
        elif prior is None:
            proto_q, proto_p = _som.init_prototypes(
                sub_q, sub_p, n_prototypes=self.n_prototypes
            )
        else:
            # The slots are already in the prior stage's order, so
            # equi-frequency binning along it is binning the first ``n_vis``.
            assert n_vis is not None  # noqa: S101  # set whenever there is a prior
            proto_q, proto_p = _som._bin_prototypes(  # noqa: SLF001
                sub_q, sub_p, n_vis, self.n_prototypes
            )
        mixture = _unit_mixture(self.outlier_mixture, unit, len(sub_q))
        d = _som._prepare(sub_q, sub_p, sub_w, mask, mixture)  # noqa: SLF001
        pi, s2 = _som._init_mixture(proto_q, proto_p, d)  # noqa: SLF001
        dtype = d.clean.dtype
        return SOMState(
            prototype_positions=dict(proto_q),
            prototype_velocities=dict(proto_p),
            pi=pi,
            s2=s2,
            metric_scale=jnp.asarray(metric_scale, dtype),
            unit=jnp.asarray(unit, dtype),
            epoch=jnp.zeros((), jnp.int32),
            work=work,
            mask=mask,
            metric=metric,
            sigma_start=start,
            n_fit=n_obs if prior is None else None,
        )

    def _step(
        self,
        state: "SOMState",
        q: dict[str, Array],
        p: dict[str, Array],
        weights: Float[Array, " N"] | None,
        /,
    ) -> tuple["SOMState", OrderInfo]:
        """Run one batch-Kohonen epoch.

        The neighbourhood width follows the schedule from ``sigma_start`` to
        ``sigma_end`` over ``n_epochs`` epochs, and stays at ``sigma_end`` for
        any epoch past those.
        """
        n_obs = int(next(iter(q.values())).shape[0])
        check_fitted_size(state.work, n_obs, size=state.n_fit)
        sub_q, sub_p, sub_w = _gather(state.work, q, p, weights)
        sub_q = {k: v / state.unit for k, v in sub_q.items()}
        sub_p = self._check_velocities(sub_p, state.metric)
        mixture = _unit_mixture(self.outlier_mixture, state.unit, len(sub_q))
        d = _som._prepare(sub_q, sub_p, sub_w, state.mask, mixture)  # noqa: SLF001
        pq, pp, pi, s2 = _som._epoch(  # noqa: SLF001
            state.prototype_positions,
            state.prototype_velocities,
            state.pi,
            state.s2,
            jnp.minimum(state.epoch, self.n_epochs - 1),
            d,
            metric=state.metric,
            metric_scale=state.metric_scale,
            n_epochs=self.n_epochs,
            sigma_start=state.sigma_start,
            sigma_end=self.sigma_end,
        )
        epoch = state.epoch + 1
        new = dataclasses.replace(
            state,
            prototype_positions=dict(pq),  # type: ignore[arg-type]
            prototype_velocities=dict(pp),  # type: ignore[arg-type]
            pi=pi,
            s2=s2,
            epoch=epoch,
        )
        return new, OrderInfo(step=epoch)

    def _project(
        self,
        state: "SOMState",
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> OrderingResult:
        """Order the tracers by their chord along the densified lattice.

        ``weights`` weigh each tracer in the mixture's membership. Only a
        ``params(state)`` applies a ``prior``: only the tracers it visited are
        ordered, as in a fit. A state fitted on its own data keeps the tracers
        it was fitted on, and ignores ``prior``.
        """
        n_obs = int(next(iter(q.values())).shape[0])
        check_fitted_size(state.work, n_obs, size=state.n_fit)
        if state.work is None and state.n_fit is None and prior is not None:
            work, mask, _ = _working_set(prior, n_obs)
        else:
            work, mask = state.work, state.mask
        phys_q, sub_p, sub_w = _gather(work, q, p, weights)
        sub_q = {k: v / state.unit for k, v in phys_q.items()}
        sub_p = self._check_velocities(sub_p, state.metric)
        backbone_q, lam, kept = _project_core(self, state, sub_q, sub_p, sub_w, mask)
        # Back to the caller's units.
        lam = lam * state.unit
        backbone_q = {k: v * state.unit for k, v in backbone_q.items()}
        if sub_w is not None:  # a tracer with weight 0 is absent
            kept = kept & (sub_w > 0)
        if work is None:
            work = jnp.arange(n_obs)

        # ``stable=True`` is JAX's default, made explicit because the tie
        # behaviour is a contract: observations with equal chord values keep
        # the order they arrived in, i.e. the prior stage's ordering. A point
        # ``outlier_mixture`` rejected sorts to the end (its key is +inf,
        # never its -- possibly tied -- ``lam``) rather than being dropped from
        # ``work``, which would make its shape data-dependent. ``kept`` is
        # also ``False`` on the padding slots, so they sort to the end too, and
        # it is all-``True`` standalone with outlier rejection off.
        sort_key = jnp.where(kept, lam, jnp.inf)
        perm = jnp.argsort(sort_key, stable=True)
        if mask is not None:  # the working set is in a prior stage's order
            self._warn_if_disagrees(perm, kept, phys_q)
        ordered = jnp.where(kept[perm], work[perm], -1)
        indices = (
            jnp.full(n_obs, -1, dtype=jnp.int32)
            .at[: ordered.shape[0]]
            .set(ordered.astype(jnp.int32))
        )
        # Padding slots scatter to ``n_obs``, which ``mode="drop"`` discards, so
        # a point the prior stage left unvisited keeps its ``nan``.
        target = work if mask is None else jnp.where(mask, work, n_obs)
        chord_full = (
            jnp.full(n_obs, jnp.nan, dtype=lam.dtype)
            .at[target]
            .set(jnp.where(kept, lam, jnp.nan), mode="drop")
        )
        return OrderingResult(
            positions=q,
            velocities=p,
            indices=indices,
            gamma_range=(-1.0, 1.0),
            backbone=backbone_q,
            chord=chord_full,
            # The *resolved* metric, not ``self.metric``: standalone it is
            # position-only, but chained after a velocity-aware stage it is
            # derived from ``prior``. A stage after this one reads the flag off
            # the result, so it has to report what was actually used.
            velocity_aware=state.metric.uses_velocity,
        )

    def params(self, state: "SOMState", /) -> "SOMState":
        """Keep the lattice and mixture, dropping the fitted tracers' working set.

        The result forgets which tracers a prior stage kept, so ``project`` can
        order other data. ``step`` or ``run`` on it fit every tracer given; to
        keep training on the prior's tracers, step the full state instead.
        """
        return dataclasses.replace(state, work=None, mask=None, n_fit=None)

    def _check_velocities(
        self, sub_p: dict[str, Array], metric: AbstractDistanceMetric, /
    ) -> dict[str, Array]:
        if not (metric.uses_velocity or self.orient_by_velocity):
            return sub_p
        return check_velocities(
            sub_p,
            self.nan_policy,
            name="SOMOrderer",
            nan_msg="SOMOrderer reads velocities here (a velocity-aware metric "
            "or orient_by_velocity) and found a NaN. To treat NaN as a missing "
            "velocity pass nan_policy='omit'; or drop those tracers; or order "
            "on position alone (metric=SpatialDistanceMetric(), no "
            "orient_by_velocity).",
        )


class SOMState(eqx.Module):
    """What a :class:`SOMOrderer` fit has learned so far.

    Attributes
    ----------
    prototype_positions, prototype_velocities
        The lattice, shape ``(K,)`` per component.
    pi
        The outlier mixture's member fraction (``0.5`` without
        ``outlier_mixture``).
    s2
        The mixture's squared tube width (unused without ``outlier_mixture``).
    metric_scale
        The metric's scale: the orderer's, or derived from the data after a
        velocity-aware stage. In the unit frame (see ``unit``).
    unit
        The length the fit divides positions by, an exact power of two (``1.0``
        for moderate data), so the fit runs on positions of extent ~1.
    epoch
        Epochs run.
    work
        The tracers the fit works on, in a prior stage's order and padded by
        repeating the last (``None``: all, in input order). Fit-only.
    mask
        Which slots of ``work`` are real tracers (``None``: all). Fit-only.
    metric
        The metric, resolved at ``init``. Static.
    sigma_start
        The neighbourhood width at the first epoch, resolved at ``init``.
        Static.
    n_fit
        The number of tracers a standalone fit saw, so ``step`` and ``project``
        refuse other data (``None``: after a prior stage, whose ``work`` records
        it, or after ``params``). Static.

    """

    prototype_positions: dict[str, Array]
    prototype_velocities: dict[str, Array]
    pi: FSz0
    s2: FSz0
    metric_scale: FSz0
    unit: FSz0
    epoch: Int[Array, ""]
    work: Int[Array, " N"] | None
    mask: BSzN | None
    metric: AbstractDistanceMetric = eqx.field(static=True)
    sigma_start: float = eqx.field(static=True)
    n_fit: int | None = eqx.field(static=True, default=None)


def _gather(
    work: Int[Array, " N"] | None,
    q: dict[str, Array],
    p: dict[str, Array],
    weights: Float[Array, " N"] | None,
    /,
) -> tuple[dict[str, Array], dict[str, Array], Float[Array, " N"] | None]:
    """Gather the working set's positions, velocities and weights.

    The SOM fit needs inexact data (``jnp.finfo``), so integer tracers (pixel
    indices) are cast, as ``MSTOrderer`` and ``RidgeOrderer`` do.
    """
    dtype = jnp.result_type(*q.values(), *p.values(), float)
    q = {k: v.astype(dtype) for k, v in q.items()}
    p = {k: v.astype(dtype) for k, v in p.items()}
    if work is not None:
        q = {k: v[work] for k, v in q.items()}
        p = {k: v[work] for k, v in p.items()}
        weights = None if weights is None else weights[work]
    return q, p, weights


@eqx.filter_jit
def _project_core(
    orderer: SOMOrderer,
    state: SOMState,
    sub_q: dict[str, Array],
    sub_p: dict[str, Array],
    sub_w: Float[Array, " N"] | None,
    mask: BSzN | None,
    /,
) -> tuple[dict[str, Array], Float[Array, " N"], BSzN]:
    """Densify the lattice, project onto it, and find each tracer's membership.

    Jitted so the metric's ``(N, M)`` intermediates fuse; run eagerly each is
    materialized separately, costing roughly 15x the memory at catalogue scale.
    Returns the (oriented) backbone positions, each slot's chord and whether
    it is kept, all in the unit frame: ``sub_q`` is already divided by
    ``state.unit`` and the caller scales the results back.
    """
    metric, metric_scale = state.metric, state.metric_scale
    mixture = _unit_mixture(orderer.outlier_mixture, state.unit, len(sub_q))
    d = _som._prepare(sub_q, sub_p, sub_w, mask, mixture)  # noqa: SLF001
    kept, _ = _som._membership(state.prototype_positions, state.pi, state.s2, d)  # noqa: SLF001
    backbone_q, backbone_p = _som.densify(
        state.prototype_positions,
        state.prototype_velocities,
        factor=orderer.densify_factor,
    )
    lam = _som.chord(
        backbone_q, backbone_p, sub_q, sub_p, metric=metric, metric_scale=metric_scale
    )
    if orderer.orient_by_velocity:
        # Flip so the chord runs along the mean velocity rather than
        # against it. Branchless to stay traceable; the arrays are
        # backbone-sized, so both branches are cheap.
        comps = sorted(backbone_q)
        bb = jnp.stack([backbone_q[k] for k in comps], axis=-1)
        bb_vel = jnp.stack([backbone_p[k] for k in comps], axis=-1)
        tangent = jnp.diff(bb, axis=0)
        vel_mid = 0.5 * (bb_vel[:-1] + bb_vel[1:])
        # Finite terms only, as in MSTOrderer: ``nan < 0`` is False, so a
        # NaN term would silently forbid the flip, and an inf one would
        # outvote every other segment.
        dots = tangent * vel_mid
        flip = jnp.sum(jnp.where(jnp.isfinite(dots), dots, 0.0)) < 0.0
        total = _polyline_length(backbone_q)
        # ``total - lam`` also reverses the end-cap extrapolations, which
        # sit outside [0, total], symmetrically.
        lam = jnp.where(flip, total - lam, lam)
        # Only ``backbone_q`` is carried on the result, so only it is
        # flipped; ``backbone_p`` is not read again.
        backbone_q = {k: jnp.where(flip, v[::-1], v) for k, v in backbone_q.items()}
    return dict(backbone_q), lam, kept


def _seed_present(
    q: dict[str, Array], p: dict[str, Array], present: BSzN, n_prototypes: int, /
) -> tuple[ArrayComponents, ArrayComponents]:
    """Seed the lattice along the first principal axis of the present tracers.

    :func:`~phasecurvefit.som.init_prototypes` with the zero-weight tracers
    left out: they do not tilt the axis and fall in no bin. The count is
    traced, so this works under ``jit``.
    """
    # Present rows first: the sign of the SVD's axis depends on the leading rows,
    # so zeros among them could reverse the lattice.
    front = jnp.argsort(~present, stable=True)
    q = {k: v[front] for k, v in q.items()}
    p = {k: v[front] for k, v in p.items()}
    present = present[front]
    keys = sorted(q)
    x = jnp.stack([q[k] for k in keys], axis=-1)
    keep = present[:, None]
    centre = jnp.sum(jnp.where(keep, x, 0.0), 0) / jnp.sum(present)
    centred = jnp.where(keep, x - centre, 0.0)
    axis = jnp.linalg.svd(centred, full_matrices=False)[2][0]
    order = jnp.lexsort((centred @ axis, ~present))  # present first
    return _som._bin_prototypes(  # noqa: SLF001
        {k: v[order] for k, v in q.items()},
        {k: v[order] for k, v in p.items()},
        jnp.sum(present),
        n_prototypes,
    )


def _working_set(
    prior: AbstractResult | None, n_obs: int, /
) -> tuple[Int[Array, " N"] | None, BSzN | None, Int[Array, ""] | None]:
    """Find the tracers a fit works on: ``(work, mask, n_visited)``.

    With no ``prior``: everything, in input order (``None, None, None``).
    Otherwise exactly what the prior stage visited, in its order, then padding
    that repeats the last visited tracer; points it rejected stay rejected.
    """
    if prior is None:
        return None, None, None
    # ``indices`` is the only ordering field ``AbstractResult`` guarantees.
    idx = jnp.asarray(prior.indices)
    # The core's own range guard cannot see these: the binning runs on slots
    # already gathered into the prior stage's order, not on these indices.
    # Without this, a ``prior`` carried over from a larger dataset gathers out
    # of bounds, which JAX silently clamps -- the result then reports every
    # observation visited while several carry a nan chord.
    idx = value_error_if(
        idx,
        jnp.any(idx >= n_obs) | jnp.any(idx < -1),
        "prior.indices contains an index outside [-1, n_obs). Too large "
        "means the prior result was computed on a different, larger "
        "dataset; below -1 means a sentinel other than the documented "
        "-1, which the `>= 0` filter below would silently treat as "
        "unvisited, dropping those observations with no error. "
        f"Indices must be in [-1, n_obs) with n_obs={n_obs}, using -1 "
        "and only -1 for unvisited.",
    )
    # A repeated visited index would gather one observation twice into the
    # working set while silently dropping another. That is exactly what
    # ``init_prototypes``'s own repeat guard exists to catch, but the binning
    # sees slots already gathered into the prior stage's order, never the
    # indices themselves, so it can never trigger that guard.
    visited_counts = jnp.bincount(jnp.where(idx >= 0, idx, n_obs), length=n_obs + 1)
    idx = value_error_if(
        idx,
        jnp.any(visited_counts[:n_obs] > 1),
        "prior.indices contains a repeated visited index. A repeat "
        "gathers the same observation into the working set twice and "
        "drops another silently; each visited index must appear at "
        "most once.",
    )
    # Fixed shape: all ``n_obs`` slots, the visited observations first in the
    # prior stage's order, then padding. Slicing out the visited subset
    # instead would give a shape that depends on the prior stage's values,
    # which no trace can hold. The padding repeats the last visited
    # observation, so it holds finite data whenever the visited data do (a
    # zero weight times a NaN is still NaN), its polyline steps are exactly
    # zero, and the velocity checks see nothing they would not see anyway.
    # ``mask`` keeps it out of the binning, the fit and the result.
    n_prior = idx.shape[0]
    if n_prior < n_obs:
        idx = jnp.pad(idx, (0, n_obs - n_prior), constant_values=-1)
    visited = idx >= 0
    # Stable, so the visited keep their order. A repeat-free index set in
    # range has at most ``n_obs`` visited entries, so truncating to ``n_obs``
    # (when ``indices`` is longer) drops only padding.
    compact = idx[jnp.argsort(~visited, stable=True)][:n_obs]
    n_vis = jnp.sum(visited)
    mask = jnp.arange(n_obs) < n_vis
    work = jnp.where(mask, compact, compact[jnp.maximum(n_vis - 1, 0)])
    return work, mask, n_vis
