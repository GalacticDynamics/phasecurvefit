r"""Autoencoder neural network for gap filling.

This module implements the autoencoder from Appendix A.2 of Nibauer et al.
(2022) for assigning $\gamma$ values to tracers that an orderer left
unvisited. If you use it in published work, please cite that paper (see
:doc:`/reference/citation`).

The autoencoder consists of:
1. **Interpolation Network** (Encoder): Maps $(x, v) \to (\gamma, p)$
2. **Param-Net** (Decoder): Maps $\gamma \to x$

Examples
--------
>>> import jax
>>> import jax.numpy as jnp
>>> import phasecurvefit as pcf

>>> pos = {"x": jnp.linspace(0, 5, 20), "y": jnp.zeros(20)}
>>> vel = {"x": jnp.ones(20), "y": jnp.zeros(20)}
>>> result = pcf.order(pos, vel)

>>> keys = jax.random.split(jax.random.key(0), 2)
>>> normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
>>> model = pcf.nn.PathAutoencoder.make(
...     normalizer=normalizer, gamma_range=result.gamma_range, key=keys[0]
... )
>>> cfg = pcf.nn.TrainingConfig(n_epochs_both=100, show_pbar=False)
>>> result, *_ = pcf.nn.train_autoencoder(model, result, config=cfg, key=keys[1])

"""

__all__: tuple[str, ...] = (
    # Network components
    "OrderingNet",
    "AbstractTrackNet",
    "TrackNet",
    "FourierTrackNet",
    "AbstractPhaseSpaceTrackNet",
    "PhaseSpaceTrackNet",
    # Velocity-tangent couplings
    "AbstractCoupling",
    "SoftTangentCoupling",
    "LearnedTangentCoupling",
    "AbstractAutoencoder",
    "PathAutoencoder",
    "AbstractExternalDecoder",
    "EncoderExternalDecoder",
    "RunningMeanDecoder",
    # Training
    "train_autoencoder",
    "train_ordering_net",
    "TrainingConfig",
    "OrderingTrainingConfig",
    # Resumable training
    "Plan",
    "TrainState",
    "init_train_state",
    "run_phase",
    # Membership / outlier rejection (Hogg, Bovy & Lang 2010, sec. 3)
    "MixtureMembershipConfig",
    "WidthNet",
    "posterior_membership",
    "membership_responsibility",
    "mixture_membership_loss",
    "membership_rampup",
    "sigma_ceiling",
    "uniform_background_density",
    # Loss functions
    "encoder_loss",
    # Results
    "AutoencoderResult",
    # Convenience functions
    "fill_ordering_gaps",
    # Normalizers
    "AbstractNormalizer",
    "StandardScalerNormalizer",
)

from ._src.nn.abstractautoencoder import AbstractAutoencoder
from ._src.nn.autoencoder import (
    PathAutoencoder,
    TrainingConfig,
    posterior_membership,
    train_autoencoder,
)
from ._src.nn.coupling import (
    AbstractCoupling,
    LearnedTangentCoupling,
    SoftTangentCoupling,
)
from ._src.nn.externalautoencoder import EncoderExternalDecoder
from ._src.nn.externaldecoder import AbstractExternalDecoder, RunningMeanDecoder
from ._src.nn.membership import (
    MixtureMembershipConfig,
    WidthNet,
    membership_rampup,
    membership_responsibility,
    mixture_membership_loss,
    sigma_ceiling,
    uniform_background_density,
)
from ._src.nn.normalize import AbstractNormalizer, StandardScalerNormalizer
from ._src.nn.order_net import (
    OrderingNet,
    OrderingTrainingConfig,
    encoder_loss,
    train_ordering_net,
)
from ._src.nn.phase_space_track_net import (
    AbstractPhaseSpaceTrackNet,
    PhaseSpaceTrackNet,
)
from ._src.nn.plan import Plan
from ._src.nn.result import AutoencoderResult, fill_ordering_gaps
from ._src.nn.track_net import AbstractTrackNet, FourierTrackNet, TrackNet
from ._src.nn.train_state import TrainState, init_train_state, run_phase
