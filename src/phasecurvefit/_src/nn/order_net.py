r"""Ordering Network for interpolating skipped tracers."""

__all__: tuple[str, ...] = (
    # Network components
    "OrderingNet",
    # Training functions
    "train_ordering_net",
    "OrderingTrainingConfig",
    # Loss functions
    "encoder_loss",
)

from dataclasses import dataclass
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import plum
from jaxtyping import Array, ArrayLike, Bool, Float, Int, PRNGKeyArray

from jaxmore.nn import masked_mean

from .trainer import EqxScanTrainer, EqxTrainCarry, PhaseConfig, eqx_step
from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.checks import check_weights, drop_absent, value_error_if
from phasecurvefit._src.custom_types import FSz0, FSzN


class OrderingNet(ReprMixin, eqx.Module):
    r"""Interpolation network:$(x, v) \;\mapsto\; (\gamma, p),$.

    This network takes N-D phase-space coordinates and outputs:

    - $\gamma \in [0, 1]$: The ordering parameter along the track
    - $p \in [0, 1]$: The membership probability (1 = likely track member)

    The architecture follows Appendix B.3 of Nibauer et al. (2022).

    Uses scan-over-layers for improved compilation speed. See:
    https://docs.kidger.site/equinox/tricks/#improve-compilation-speed-with-scan-over-layers

    Parameters
    ----------
    in_size : int
        Number of spatial + kinematic dimensions (6 for 3D: x, y, z, vx, vy,
        vz).
    width_size : int
        The size of each hidden layer.
    depth : int, optional
        The number of hidden layers, not include the input layer or output
        heads.  For example, `depth=2` results in an network with layers:

        ``[Linear(in_size, width_size), Linear(width_size, width_size),
        Linear(width_size, out_size), (output_heads)]``

    key : PRNGKeyArray
        JAX random key for initialization.

    """

    mlp: eqx.nn.MLP
    gamma_head: eqx.nn.Linear
    prob_head: eqx.nn.Linear

    in_size: int = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    gamma_range: tuple[float, float] = eqx.field(static=True)

    __citation__: ClassVar[str] = (
        "https://ui.adsabs.harvard.edu/abs/2022ApJ...940...22N/abstract"
    )

    def __init__(
        self,
        in_size: int = 6,
        width_size: int = 100,
        depth: int = 2,
        *,
        gamma_range: tuple[float, float] = (0.0, 1.0),
        key: PRNGKeyArray,
    ) -> None:
        # Store parameters
        self.in_size = in_size
        self.width_size = width_size
        self.depth = depth
        self.gamma_range = gamma_range

        keys = jr.split(key, 3)

        # MLP backbone: input -> hidden layers -> (hidden_size,) The output of
        # this MLP has size hidden_size, which feeds to both output heads
        self.mlp = eqx.nn.MLP(
            in_size=in_size,
            width_size=width_size,
            out_size=width_size,  # Output fed to the two heads
            depth=depth,
            activation=jax.nn.tanh,
            final_activation=jax.nn.tanh,
            use_bias=True,
            use_final_bias=True,
            scan=True,
            key=keys[0],
        )

        # Output heads: hidden_size -> 1 (to be squeezed)
        self.gamma_head = eqx.nn.Linear(width_size, 1, key=keys[1])
        self.prob_head = eqx.nn.Linear(width_size, 1, key=keys[2])

    @eqx.filter_jit
    def __call__(
        self, ws: Float[Array, " {self.n_dims}"], /, key: PRNGKeyArray | None = None
    ) -> tuple[FSz0, FSz0]:
        """Forward pass through the interpolation network.

        Parameters
        ----------
        ws : Array
            Phase-space coordinates of shape (..., 2*n_dims).
            For each point: [x, y, z, vx, vy, vz] (or 2D equivalent).
        key : PRNGKeyArray | None
            Optional key.

        Returns
        -------
        gamma : Array
            Ordering parameter in [0, 1], shape (...).
        prob : Array
            Membership probability in [0, 1], shape (...).

        """
        # MLP backbone
        x = self.mlp(ws, key=key)

        # Output heads with appropriate activations
        gamma_raw = jax.nn.tanh(self.gamma_head(x)).squeeze(-1)  # [-1, 1]
        prob = jax.nn.sigmoid(self.prob_head(x)).squeeze(-1)

        # Rescale gamma from [-1, 1] to gamma_range
        gmin, gmax = self.gamma_range
        gamma = gmin + (gmax - gmin) * (gamma_raw + 1) / 2

        return gamma, prob


# ===================================================================


@eqx.filter_jit
def encoder_loss(
    gamma_true: FSzN,
    gamma_pred: FSzN,
    prob_pred_ordered: FSzN,
    prob_pred_random: FSzN,
    mask: Bool[Array, " N"],
    *,
    lambda_prob: float = 1.0,
    weights: FSzN | None = None,
) -> FSz0:
    r"""Compute loss for interpolation network training.

    Parameters
    ----------
    gamma_true : Array, shape (N,)
        True $\gamma$ values for ordered tracers.
    gamma_pred : Array, shape (N,)
        Predicted $\gamma$ values from the interpolation network.
    prob_pred_ordered : Array, shape (N,)
        Predicted membership probabilities for ordered tracers.
        Should be pushed toward 1.
    prob_pred_random : Array, shape (M,)
        Predicted membership probabilities for random phase-space samples.
        Should be pushed toward 0.
    mask : Array, shape (N,)
        Binary mask where True = real data, False = padding.
        Only masked positions contribute to the loss.
    lambda_prob : float, optional
        Weight for probability penalties. Default: 1.0.
    weights : Array, shape (N,), optional
        Per-tracer weights on the $\gamma$ term, normalized to mean 1 over the
        training set. ``None`` (default) weighs every tracer equally. The
        membership terms are not weighted: a weight says how much a tracer
        counts in the track, not how sure we are that it belongs, and a
        weighted membership term would let faint tracers (the tails of a
        density field) fall below the membership threshold and drop out.

    Returns
    -------
    loss : Array
        Scalar loss value.

    """
    w = 1.0 if weights is None else weights
    # Compute per-element losses
    gamma_sq_error = w * jnp.square(gamma_true - gamma_pred)
    prob_ordered_sq_error = jnp.square(1.0 - prob_pred_ordered)
    prob_random_sq_error = jnp.square(prob_pred_random)

    # Compute masked mean only over real data
    gamma_loss = masked_mean(gamma_sq_error, mask)
    prob_ordered_penalty = masked_mean(prob_ordered_sq_error, mask)
    prob_random_penalty = masked_mean(prob_random_sq_error, mask)

    return gamma_loss + lambda_prob * (prob_ordered_penalty + prob_random_penalty)


def compute_loss(
    model: OrderingNet,
    ws: Float[Array, " B TwoF"],
    gamma: Float[Array, " B"],
    weights: FSzN,
    rand_ws: Float[Array, "B TwoF"],
    mask: Bool[Array, " B"],
    /,
    lambda_prob: float = 1.0,
    *,
    key: PRNGKeyArray | None = None,
) -> FSz0:
    r"""Compute interpolation network loss.

    The arguments are in the order `OrderingNetTrainer` passes its batch: the
    data columns, then the mask.

    Parameters
    ----------
    model : OrderingNet
        The interpolation network being trained.
    ws : Array, shape (B, 2*n_dims)
        Batch of ordered phase-space coordinates from tracers.
    gamma : Array, shape (B,)
        Target $\gamma$ values for the ordered tracers.
    weights : Array, shape (B,)
        Per-tracer weights; see `encoder_loss`.
    rand_ws : Array, shape (B, 2*n_dims)
        Batch of random phase-space samples (not on the track).
    mask : Array, shape (B,)
        Binary mask where True = real data, False = padding.
        Only masked positions contribute to the loss.
    lambda_prob : float, optional
        Weight for probability loss terms. Default: 1.0.
    key : PRNGKeyArray | None
        Random key.

    Returns
    -------
    loss : Array
        Scalar loss value.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from phasecurvefit.nn import OrderingNet

    >>> key = jax.random.key(0)
    >>> net = OrderingNet(in_size=4, key=key)
    >>> ws = jax.random.normal(key, (10, 4))
    >>> gamma = jnp.linspace(-0.5, 0.5, 10)
    >>> weights = jnp.ones(10)
    >>> rand_ws = jax.random.normal(key, (10, 4))
    >>> mask = jnp.ones(10, dtype=bool)

    >>> loss = compute_loss(net, ws, gamma, weights, rand_ws, mask, lambda_prob=1.0)

    """
    # Predictions on ordered tracers (vectorized over batch)
    model_fn = jax.vmap(model, (0, None))
    gamma_pred, prob_pred_ordered = model_fn(ws, key)

    # Predictions on random phase-space samples (vectorized over batch)
    _, prob_pred_random = model_fn(rand_ws, key)

    # Compute loss using the loss function
    return encoder_loss(
        gamma_true=gamma,
        gamma_pred=gamma_pred,
        prob_pred_ordered=prob_pred_ordered,
        prob_pred_random=prob_pred_random,
        mask=mask,
        lambda_prob=lambda_prob,
        weights=weights,
    )


@plum.dispatch
def _chord_values(chord: ArrayLike, /) -> Float[Array, " N"]:
    """Return the chord as a plain array. The unxt interop adds Quantities."""
    return jnp.asarray(chord)


def _mean_one(w: Float[Array, " N"], mask: Bool[Array, " N"], /) -> Float[Array, " N"]:
    """Rescale ``w`` to mean 1 over the masked tracers, so a loss keeps its scale."""
    mean = masked_mean(w, mask)
    return w / jnp.where(mean > 0, mean, 1.0)


def _cumulative_weight_gamma(
    weights: Float[Array, " N"],
    gamma_range: tuple[float, float],
    n: Int[Array, ""] | int | None = None,
    /,
) -> Float[Array, " N"]:
    r"""Spread ``gamma_range`` over tracers in order, by weight rather than count.

    Each tracer sits at the midpoint of its share of the cumulative weight, so a
    tracer of weight 2 takes the room of two tracers of weight 1. With equal
    weights this is ``linspace(*gamma_range, N)``, and it falls back to that
    when the weights give no spread (e.g. a single ordered tracer), rather than
    dividing by zero.

    ``n`` is the number of leading real entries (default: all); the rest is
    zero-weight padding whose values are unspecified.
    """
    gmin, gmax = gamma_range
    last = weights.shape[0] - 1 if n is None else jnp.maximum(n - 1, 0)
    c = jnp.cumsum(weights) - 0.5 * weights
    span = c[last] - c[0]
    frac = (c - c[0]) / jnp.where(span > 0, span, 1.0)
    # Clamped so zero-weight padding rows stay inside ``gamma_range``.
    uniform = jnp.minimum(
        jnp.arange(weights.shape[0], dtype=frac.dtype) / jnp.maximum(last, 1), 1.0
    )
    frac = jnp.clip(frac, 0.0, 1.0)
    return gmin + (gmax - gmin) * jnp.where(span > 0, frac, uniform)


@dataclass(kw_only=True)
class OrderingTrainingConfig(PhaseConfig):
    """Configuration for interpolation network training."""

    n_epochs: int = 800
    """Number of training epochs."""

    lambda_prob: float = 1.0
    """Weight for probability loss terms."""

    arclength_alpha: float = 0.8
    r"""Blend factor for arclength-like targets.

    If 0.0, the training targets use uniform spacing in $\gamma$. If 1.0, the
    targets are proportional to cumulative arclength along the ordered tracers:
    the orderer's ``chord`` when `train_ordering_net` is given one, otherwise
    the sum of straight-line steps between consecutive ordered positions in
    `all_ws`. Values in (0, 1) linearly blend the two targets; values outside
    [0, 1] are clipped. The default, 0.8, leans towards arclength.

    """


@dataclass(frozen=True)
class OrderingNetTrainer(EqxScanTrainer):
    """Scan trainer for `OrderingNet`.

    Fresh random (off-track) phase-space samples are drawn every epoch, so that
    the membership head sees new negatives each pass rather than memorising a
    fixed set. That is what `prepare_data_args` is for.

    """

    random_ws_shape: tuple[int, ...] = ()
    """Shape of the random negative samples: ``(n_ordered, 2 * n_dims)``."""

    ws_min: FSzN | None = None
    """Lower bound of the phase-space box the negatives are drawn from."""

    ws_max: FSzN | None = None
    """Upper bound of the phase-space box the negatives are drawn from."""

    def prepare_data_args(
        self,
        carry: EqxTrainCarry,
        data_args: tuple[Array, ...],
        /,
        *,
        epoch_idx: Int[Array, ""],
        num_epochs: int,
        epoch_key: PRNGKeyArray,
        **kw: Any,
    ) -> tuple[Array, ...]:
        """Draw fresh random negatives for this epoch."""
        del carry, epoch_idx, num_epochs, kw
        ordered_ws, gamma_target, weights, _ = data_args
        random_ws = jr.uniform(
            epoch_key,
            shape=self.random_ws_shape,
            # ws_min / ws_max default to None but are set before training.
            minval=self.ws_min,  # type: ignore[arg-type]
            maxval=self.ws_max,  # type: ignore[arg-type]
        )
        return (ordered_ws, gamma_target, weights, random_ws)


def train_ordering_net(
    model: OrderingNet,
    all_ws: Float[Array, "N TwoF"],
    ordering_indices: Int[Array, "N"],
    /,
    config: OrderingTrainingConfig | None = None,
    *,
    chord: Float[Array, " N"] | None = None,
    weights: Float[Array, " N"] | None = None,
    key: PRNGKeyArray,
) -> tuple[OrderingNet, optax.OptState, Float[Array, "E"]]:
    r"""Train the interpolation network on ordered tracers.

    This implementation uses lax.scan for efficient batching and supports Orbax
    checkpointing. The training follows the pattern from the original
    autoencoder for maximum performance.

    Parameters
    ----------
    model : OrderingNet
        The interpolation network to train.
    all_ws : Array, shape (N, 2*n_dims)
        Phase-space coordinates from the walk algorithm.
    chord : Array or Quantity, shape (N,) | None, keyword-only
        The orderer's arc-length parameter per observation, in input order
        (``OrderingResult.chord``). When given it supplies the arclength target
        that ``arclength_alpha`` blends toward; when ``None`` that target is
        approximated by summing straight-line steps between consecutive ordered
        observations, which is noisier and lives in normalized space. A
        Quantity chord is stripped in its own unit; only ratios of it are used.
    weights : Array, shape (N,) | None, keyword-only
        Per-tracer weights, in input order, e.g. the density at each pixel of
        a density field. They weight each tracer's terms in the loss, and the
        uniform-spacing part of the $\gamma$ target spreads tracers by
        cumulative weight rather than by count, so a tracer of weight 2 is
        treated like two coincident tracers of weight 1. ``None`` (default)
        weighs every tracer equally.
    ordering_indices : Array, shape (N,)
        Ordering indices from walk algorithm: one entry per ordering slot, holding
        the index of the tracer visited there (valid indices are >= 0). Unused
        slots, which come last, are -1; they are not tracers.
    config : OrderingTrainingConfig | None
        Training configuration. If None, uses default config. Its
        `arclength_alpha` (default 0.8) blends the targets towards cumulative
        arclength along the ordered tracers, which reduces local compression of
        $\gamma$ and improves rolling-mean decoders; set it to 0.0 for uniform
        spacing in $\gamma$.
    key : PRNGKeyArray
        Random key for shuffling and random sampling.

    Returns
    -------
    trained_net : OrderingNet
        The trained interpolation network.
    opt_state : optax.OptState
        The optimizer state after training.
    losses : Array, shape (n_epochs,)
        Training loss per epoch.

    """
    if config is None:
        config = OrderingTrainingConfig()
    trainer, data, mask = _ordering_problem(
        model, all_ws, ordering_indices, config, chord=chord, weights=weights
    )
    return trainer.fit(model, data, mask, config, key=key)


def _ordering_problem(
    model: OrderingNet,
    all_ws: Float[Array, "N TwoF"],
    ordering_indices: Int[Array, " N"],
    config: OrderingTrainingConfig,
    /,
    *,
    chord: Float[Array, " N"] | None,
    weights: Float[Array, " N"] | None,
) -> tuple[
    "OrderingNetTrainer",
    tuple[Array, Array, Array, Array],
    Bool[Array, " N"],
]:
    """Build the encoder phase: its trainer, epoch data and mask.

    A pure function of the data, so each piece of a training run in pieces
    rebuilds the same problem.
    """
    # Ordered tracers are moved to the front of a fixed-size array, in ordering
    # sequence, and any tail is padding that `ordered_mask` hides from the
    # trainer. Nothing is boolean-indexed, so shapes stay static and this is
    # jit/vmap safe; `n_ord` may be a traced count. The same path runs eagerly
    # and traced, so the two cannot drift apart.
    if weights is not None:
        # Cast to the data's dtype: float64 weights must not upcast the training.
        weights = check_weights(weights, all_ws.shape[0], all_ws.dtype)
        ordering_indices = drop_absent(ordering_indices, weights)
    is_ordered = ordering_indices >= 0
    n_ord = jnp.sum(is_ordered)
    n_pad = is_ordered.shape[0]  # always padded to N: one path, eager or traced
    # A `ValueError` when concrete; under jit/vmap a run-time error, so an
    # all-unvisited input fails instead of training on nothing.
    ordering_indices = value_error_if(
        ordering_indices,
        n_ord == 0,
        "`ordering_indices` has no ordered tracers (all are -1 or have weight 0).",
    )
    # Stable, so ordered tracers keep their ordering sequence.
    front = jnp.argsort(~is_ordered, stable=True)[:n_pad]
    sel = ordering_indices[front]  # padding entries are -1; masked below
    ordered_mask = jnp.arange(n_pad) < n_ord
    ordered_ws = jnp.where(ordered_mask[:, None], all_ws[sel], 0.0)

    # Shapes (static: the padded size)
    shape = ordered_ws.shape
    n_total = shape[0]
    last = jnp.maximum(n_ord - 1, 0)  # index of the last ordered tracer

    # Compute phase-space bounds for random sampling
    # Over the gathered rows: `is_ordered` is per ordering slot and `all_ws` is per
    # tracer, so masking one with the other picks the wrong tracers.
    ws_min = jnp.min(jnp.where(ordered_mask[:, None], ordered_ws, jnp.inf), axis=0)
    ws_max = jnp.max(jnp.where(ordered_mask[:, None], ordered_ws, -jnp.inf), axis=0)

    # Edge case: if the curve is degenerate (e.g., 1D line), some dimensions
    # will have min=max. Expand bounds to avoid random samples landing on curve.
    extent = ws_max - ws_min
    has_degenerate_dims = extent == 0
    extent = jnp.where(
        has_degenerate_dims, 1.0, extent
    )  # Use unit extent if degenerate
    ws_min = ws_min - 0.5 * extent
    ws_max = ws_max + 0.5 * extent

    # Initialize gamma targets.
    # Base target: uniform spacing in [gamma_min, gamma_max]
    gmin, gmax = model.gamma_range
    if weights is None:
        # == linspace(gmin, gmax, n_ord) on the ordered rows, clamped on padding.
        frac = jnp.minimum(
            jnp.arange(n_total, dtype=all_ws.dtype) / jnp.maximum(last, 1), 1.0
        )
        gamma_lin = gmin + (gmax - gmin) * frac
        w_ord = ordered_mask.astype(all_ws.dtype)
    else:
        w_ord = jnp.where(ordered_mask, weights[sel], 0.0)
        # Mean 1 over the ordered tracers, so the loss keeps its scale.
        w_ord = _mean_one(w_ord, ordered_mask)
        gamma_lin = _cumulative_weight_gamma(w_ord, (gmin, gmax), n_ord)

    # Arclength-like target. This mitigates tanh-compression in gamma by
    # encouraging gamma to track cumulative arclength rather than index.
    #
    # ``chord`` is the orderer's own along-track coordinate, measured along the
    # curve it fitted and in physical position units. Prefer it: the fallback
    # below sums straight-line steps between consecutive *observations* in
    # normalized space, so it carries their scatter and weights each component
    # by its spread.
    if chord is not None:
        s = jnp.where(ordered_mask, _chord_values(chord)[sel], 0.0)
        s = s - s[0]
        # Padding repeats the last ordered value so `s` stays flat past it.
        s = jnp.where(ordered_mask, s, s[last])
    else:
        D = ordered_ws.shape[1] // 2
        qs_ord = ordered_ws[:, :D]
        dqs = qs_ord[1:] - qs_ord[:-1]
        ds = jnp.linalg.norm(dqs, axis=1)
        ds = jnp.where(ordered_mask[1:], ds, 0.0)  # flat past the last ordered row
        s = jnp.concat([jnp.zeros((1,), dtype=ds.dtype), jnp.cumsum(ds)])
    s_tot = s[last]

    # Map s -> gamma_range, guarding against degenerate s_tot
    gamma_arc = jnp.where(s_tot > 0, gmin + (gmax - gmin) * (s / s_tot), gamma_lin)

    # Blend: alpha=0 -> gamma_lin, alpha=1 -> gamma_arc
    alpha = jnp.asarray(config.arclength_alpha, dtype=gamma_lin.dtype)
    alpha = jnp.clip(alpha, 0.0, 1.0)
    gamma_target = (1.0 - alpha) * gamma_lin + alpha * gamma_arc

    # ----------------------------------------
    # Train

    optimizer = config.optimizer
    # `ordered_mask` flags the real ordered rows; `shuffle_and_batch` puts the
    # usable rows first and the trainer skips all-padding batches.

    trainer = OrderingNetTrainer(
        make_step=eqx.Partial(
            eqx_step,
            loss_fn=compute_loss,
            optimizer=optimizer,
            lambda_prob=config.lambda_prob,
        ),
        loss_agg_fn=masked_mean,
        random_ws_shape=shape,
        ws_min=ws_min,
        ws_max=ws_max,
    )
    # The random negatives are a placeholder, redrawn every epoch by
    # `prepare_data_args`; present only so the scan's pytree structure is fixed.
    placeholder_rand_ws = jnp.zeros(shape, dtype=ordered_ws.dtype)
    data = (ordered_ws, gamma_target, w_ord, placeholder_rand_ws)
    return trainer, data, ordered_mask
