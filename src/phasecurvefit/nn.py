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
>>> import jax.numpy as jnp
>>> import jax.random as jr
>>> import phasecurvefit as pcf

>>> pos = {"x": jnp.linspace(0, 5, 20), "y": jnp.zeros(20)}
>>> vel = {"x": jnp.ones(20), "y": jnp.zeros(20)}
>>> result = pcf.order(pos, vel)

>>> trainer = pcf.nn.TrackTrainer()
>>> plan = pcf.nn.Plan(encoder=20, decoder=20, joint=20)
>>> state = trainer.init(jr.key(0), pos, vel, result, plan=plan)
>>> data = trainer.prepare(pos, vel, result)
>>> state, info = trainer.run(state, data)
>>> fit = trainer.result(state, pos, vel, result)

"""

__all__: tuple[str, ...] = (
    # Network components
    "OrderingNet",
    "AbstractTrackNet",
    "TrackNet",
    "FourierTrackNet",
    "AbstractPhaseSpaceTrackNet",
    "PhaseSpaceTrackNet",
    "SharedPhaseSpaceTrackNet",
    "VelocityWidthNet",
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
    "TrackTrainer",
    "Plan",
    "TrainState",
    "TrainData",
    "TrainInfo",
    "TrainParams",
    "Projection",
    "AlreadyDoneError",
    "train_ordering_net",
    "OrderingTrainingConfig",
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
    "TrackResult",
    # Convenience functions
    "fill_ordering_gaps",
    # Normalizers
    "AbstractNormalizer",
    "StandardScalerNormalizer",
)

from ._src.nn.abstractautoencoder import AbstractAutoencoder
from ._src.nn.autoencoder import PathAutoencoder, posterior_membership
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
    SharedPhaseSpaceTrackNet,
    VelocityWidthNet,
)
from ._src.nn.plan import Plan
from ._src.nn.result import TrackResult, fill_ordering_gaps
from ._src.nn.track_net import AbstractTrackNet, FourierTrackNet, TrackNet
from ._src.nn.track_trainer import (
    AlreadyDoneError,
    Projection,
    TrackTrainer,
    TrainData,
    TrainInfo,
    TrainParams,
)
from ._src.nn.train_state import TrainState
