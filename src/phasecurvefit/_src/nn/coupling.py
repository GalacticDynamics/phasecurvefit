r"""Couplings between a track's velocity direction and its tangent.

A phase-space track has a position curve $q(\gamma)$ and a velocity curve
$v(\gamma)$. Where the velocity follows the track (as for a stream on a
near-circular orbit), the angle $\theta$ between the unit velocity $\hat v$ and
the unit tangent $\hat t = \mathrm{unit}(\mathrm{d}q/\mathrm{d}\gamma)$ should be
small. A coupling
expresses this as a *prior* on $\theta$: a von Mises-Fisher (vMF) density on the
sphere $S^{D-1}$ centred on alignment,

.. math::

    p(\hat v \mid \hat t, \kappa) = \exp\!\big(\kappa\,(\cos\theta - 1)\big)
                                    \big/ Z_D(\kappa),

whose per-sample negative log is $\kappa (1 - \cos\theta) + \log Z_D(\kappa)$.
The prior is centred on $\cos\theta = 1$, so it is sensitive to the sign of the
velocity and needs $\gamma$ to run along it. On a track ordered against the
velocity, $\theta$ sits near $\pi$ and a learned $\kappa$ falls to its floor. Orient the
ordering first, for example with ``SOMOrderer(orient_by_velocity=True)``.
The normaliser term is what makes a *fitted* $\kappa$ well-posed: without it the
loss would drive $\kappa$ to whichever end helps.

Even with the normaliser, a free $\kappa$ has a degenerate maximum: the
networks can make $\theta = 0$ everywhere while $\kappa \to \infty$ sends
$-\log p \to -\infty$. This is the collapse `WidthNet` guards with
``sigma_min``. `LearnedTangentCoupling` therefore caps $\kappa$ at
$\kappa_{\max} = 1 / \sigma_{\theta,\min}^2$.

The couplings take *physical* unit vectors; turning normalised-unit derivatives
into physical directions is the caller's job.

"""

__all__: tuple[str, ...] = (
    "AbstractCoupling",
    "LearnedTangentCoupling",
    "SoftTangentCoupling",
    "vmf_neg_log_prior",
)

import abc
import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.special import i0e
from jaxtyping import Array, Float, PRNGKeyArray

from phasecurvefit._src.custom_types import FSz0, RSz0

# Below this the closed form for Z_3, (1 - exp(-2k))/k, is replaced by its
# Taylor series (the quotient is 0/0 at k = 0 and loses digits near it).
_KAPPA_SERIES: float = 1e-4

# Floor on the learned concentration. Small and fixed: it keeps the prior a
# proper (near-uniform) density at the loose end.
_KAPPA_MIN: float = 1e-2


def _log_z2(kappa: Float[Array, " N"], /) -> Float[Array, " N"]:
    r"""Log of the shifted circle normaliser, $2\pi\,e^{-\kappa} I_0(\kappa)$."""
    return jnp.log(2 * jnp.pi * i0e(kappa))


def _log_z3(kappa: Float[Array, " N"], /) -> Float[Array, " N"]:
    r"""Log of the shifted sphere normaliser, $2\pi (1 - e^{-2\kappa}) / \kappa$."""
    small = kappa < _KAPPA_SERIES
    safe = jnp.where(small, 1.0, kappa)  # keeps the unused branch's grad finite
    exact = -jnp.expm1(-2 * safe) / safe
    series = 2.0 * (1.0 - kappa + 2.0 * kappa**2 / 3.0)
    return jnp.log(2 * jnp.pi * jnp.where(small, series, exact))


def vmf_neg_log_prior(
    cos_theta: Float[Array, " N"],
    kappa: Float[Array, " N"] | float,
    /,
    *,
    n_dims: int,
) -> Float[Array, " N"]:
    r"""Per-sample negative log von Mises-Fisher density, up to alignment.

    Returns $\kappa (1 - \cos\theta) + \log Z_D(\kappa)$, where
    $Z_D(\kappa) = \int \exp(\kappa(\cos\theta - 1))\,\mathrm{d}\Omega$ is the
    normaliser of the density *shifted* by $e^{-\kappa}$, so that nothing
    overflows at large $\kappa$:

    - $Z_2 = 2\pi\, e^{-\kappa} I_0(\kappa)$ (``2π · i0e(κ)``).
    - $Z_3 = 2\pi (1 - e^{-2\kappa}) / \kappa$, with limit $4\pi$ at
      $\kappa \to 0$ (a series is used for small $\kappa$).

    Parameters
    ----------
    cos_theta : Array, shape (N,)
        Cosine of the angle between the direction and the mean direction.
    kappa : Array, shape (N,) | float
        Concentration, non-negative.
    n_dims : int
        Dimension $D$ of the ambient space; 2 (circle) or 3 (sphere).

    Raises
    ------
    ValueError
        If ``n_dims`` is not 2 or 3.

    Examples
    --------
    At $\kappa = 0$ the density is uniform on the circle, $1 / (2\pi)$:

    >>> import jax.numpy as jnp
    >>> from phasecurvefit._src.nn.coupling import vmf_neg_log_prior
    >>> nlp = vmf_neg_log_prior(jnp.array([1.0]), 0.0, n_dims=2)
    >>> bool(jnp.allclose(jnp.exp(-nlp), 1 / (2 * jnp.pi)))
    True

    """
    if n_dims not in (2, 3):
        msg = (
            f"vMF normaliser is implemented for n_dims in (2, 3), got n_dims={n_dims}."
        )
        raise ValueError(msg)
    kappa = jnp.broadcast_to(jnp.asarray(kappa, dtype=cos_theta.dtype), cos_theta.shape)
    log_z = _log_z2(kappa) if n_dims == 2 else _log_z3(kappa)
    return kappa * (1.0 - cos_theta) + log_z


def _check_warmup_frac(warmup_frac: float, /) -> None:
    """Raise unless the coupling's ``warmup_frac`` is in ``[0, 1)``.

    The trainer ramps the coupling with `membership_rampup`, which needs a
    warm-up that ends before the last epoch.
    """
    if not 0.0 <= warmup_frac < 1.0:
        msg = (
            "coupling warmup_frac must be in [0, 1) (the coupling must be fully "
            f"on before training ends), got warmup_frac={warmup_frac}."
        )
        raise ValueError(msg)


class AbstractCoupling(eqx.Module):
    r"""Prior on the angle between a track's velocity and its tangent.

    Subclasses give the concentration $\kappa(\gamma)$; the per-sample negative
    log prior is then `vmf_neg_log_prior` evaluated at that $\kappa$.

    ``warmup_frac`` is the fraction of training over which the loss ramps the
    coupling strength from zero to one, as the mixture membership does.
    """

    warmup_frac: eqx.AbstractVar[float]

    @abc.abstractmethod
    def kappa(self, gamma: RSz0, /) -> FSz0:
        r"""Concentration $\kappa$ at the (scalar) ordering parameter ``gamma``."""
        raise NotImplementedError  # pragma: no cover

    def neg_log_prior(
        self,
        v_hat: Float[Array, " D"],
        t_hat: Float[Array, " D"],
        gamma: RSz0,
        /,
    ) -> FSz0:
        r"""Negative log prior of the velocity direction given the tangent.

        Parameters
        ----------
        v_hat, t_hat : Array, shape (D,)
            Physical unit velocity and unit tangent (D = 2 or 3).
        gamma : Array, shape ()
            Ordering parameter, passed to `kappa`.

        Returns
        -------
        Array, shape ()
            $\kappa(1 - \cos\theta) + \log Z_D(\kappa)$.

        """
        cos_theta = jnp.clip(jnp.dot(v_hat, t_hat), -1.0, 1.0)
        kappa = self.kappa(gamma)
        return vmf_neg_log_prior(cos_theta[None], kappa[None], n_dims=v_hat.shape[-1])[
            0
        ]


class SoftTangentCoupling(AbstractCoupling):
    r"""Constant-concentration vMF coupling.

    Parameters
    ----------
    kappa : float
        Concentration; larger means velocity is held closer to the tangent.
        Zero is the flat prior.
    warmup_frac : float
        Fraction of training over which the coupling ramps up, in ``[0, 1)``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf
    >>> coupling = pcf.nn.SoftTangentCoupling(kappa=5.0)
    >>> float(coupling.kappa(jnp.array(0.3)))
    5.0

    """

    kappa_value: float = eqx.field(static=True)
    warmup_frac: float = eqx.field(static=True)

    def __init__(self, kappa: float, warmup_frac: float = 0.25) -> None:
        if kappa < 0:
            msg = f"kappa must be non-negative, got {kappa}."
            raise ValueError(msg)
        _check_warmup_frac(warmup_frac)
        self.kappa_value = kappa
        self.warmup_frac = warmup_frac

    def kappa(self, gamma: RSz0, /) -> FSz0:
        """Return the constant concentration."""
        del gamma
        return jnp.asarray(self.kappa_value, dtype=float)


class LearnedTangentCoupling(AbstractCoupling):
    r"""vMF coupling whose concentration $\kappa(\gamma)$ is fitted.

    $\kappa(\gamma)$ comes from a small MLP and is mapped into
    $[\kappa_{\min}, \kappa_{\max}]$ by construction,

    .. math::

        \kappa(\gamma) = \kappa_{\min}
            + (\kappa_{\max} - \kappa_{\min})\,\mathrm{sigmoid}(m(\gamma)),

    with $\kappa_{\max} = 1 / \sigma_{\theta,\min}^2$. The cap is the guard
    against the degenerate maximum described in the module docstring, the
    analogue of ``sigma_min`` in `WidthNet`. Keep the network low-capacity: with
    as much freedom as the angle itself, the best $\kappa$ would just report
    $|\theta|$.

    Parameters
    ----------
    kappa_init : float
        Concentration the network starts at, everywhere.
    sigma_theta_min : float
        Smallest angular width (radians) the prior may claim; sets
        ``kappa_max = 1 / sigma_theta_min**2``. The default is about 1 degree.
    width_size, depth : int
        Hidden-layer size and number of hidden layers of the MLP.
    warmup_frac : float
        Fraction of training over which the coupling ramps up, in ``[0, 1)``.
    key : PRNGKeyArray
        JAX random key for initialisation.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf
    >>> coupling = pcf.nn.LearnedTangentCoupling(key=jr.key(0))
    >>> bool(coupling.kappa_min <= coupling.kappa(jnp.array(0.3)) <= coupling.kappa_max)
    True

    """

    mlp: eqx.nn.MLP
    sigma_theta_min: float = eqx.field(static=True)
    warmup_frac: float = eqx.field(static=True)

    def __init__(
        self,
        kappa_init: float = 10.0,
        sigma_theta_min: float = 0.0175,
        width_size: int = 8,
        depth: int = 1,
        warmup_frac: float = 0.25,
        *,
        key: PRNGKeyArray,
    ) -> None:
        if sigma_theta_min <= 0:
            msg = f"sigma_theta_min must be positive, got {sigma_theta_min}."
            raise ValueError(msg)
        _check_warmup_frac(warmup_frac)
        kappa_max = 1.0 / sigma_theta_min**2
        if not _KAPPA_MIN < kappa_init < kappa_max:
            msg = (
                f"kappa_init must lie in ({_KAPPA_MIN}, {kappa_max:.6g}), "
                f"got {kappa_init}."
            )
            raise ValueError(msg)

        self.sigma_theta_min = sigma_theta_min
        self.warmup_frac = warmup_frac

        mlp = eqx.nn.MLP(
            in_size="scalar",
            out_size="scalar",
            width_size=width_size,
            depth=depth,
            activation=jax.nn.tanh,
            key=key,
        )
        # Start at kappa_init everywhere: zero the last layer, set its bias to
        # the logit of the target fraction of [kappa_min, kappa_max].
        frac = (kappa_init - _KAPPA_MIN) / (kappa_max - _KAPPA_MIN)
        final = mlp.layers[-1]
        self.mlp = eqx.tree_at(
            lambda m: (m.layers[-1].weight, m.layers[-1].bias),
            mlp,
            (
                jnp.zeros_like(final.weight),
                jnp.full_like(final.bias, math.log(frac / (1.0 - frac))),  # type: ignore[arg-type]
            ),
        )

    @property
    def kappa_min(self) -> float:
        """Lower floor on the concentration (fixed)."""
        return _KAPPA_MIN

    @property
    def kappa_max(self) -> float:
        """Upper cap on the concentration, ``1 / sigma_theta_min**2``."""
        return 1.0 / self.sigma_theta_min**2

    def kappa(self, gamma: RSz0, /) -> FSz0:
        """Return ``kappa(gamma)``, within ``[kappa_min, kappa_max]``."""
        raw = self.mlp(jnp.asarray(gamma, dtype=float))
        kappa = self.kappa_min + (self.kappa_max - self.kappa_min) * jax.nn.sigmoid(raw)
        # The clip guards float rounding at the saturated ends.
        return jnp.clip(kappa, self.kappa_min, self.kappa_max)
