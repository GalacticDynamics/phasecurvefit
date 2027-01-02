r"""Tracks as values.

A track is a function of $\gamma$: its position (and velocity), its width and the
density of stars along it. It works on bare arrays in the model frame of a `Frame`.
This module does not need NumPyro; `phasecurvefit.numpyro` puts these tracks into
NumPyro models.

Examples
--------
>>> import jax.numpy as jnp
>>> import jax.random as jr
>>> import phasecurvefit as pcf

>>> ang = jnp.linspace(0.0, jnp.pi, 60)
>>> q = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
>>> p = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
>>> pipe = pcf.TrackPipeline(plan=pcf.Plan(encoder=5, decoder=5, joint=5))
>>> state, _ = pipe.fit(jr.key(0), q, p)
>>> track = pipe.track(state)
>>> track(jnp.linspace(-1.0, 1.0, 7))["x"].shape
(7,)

"""

__all__: tuple[str, ...] = (
    "Frame",
    "AbstractTrack",
    "NNTrack",
    "HSGPTrack",
    "FunctionTrack",
    "VelocityTie",
    "hsgp_start",
)

from ._src.tracks.frame import Frame
from ._src.tracks.track import (
    AbstractTrack,
    FunctionTrack,
    HSGPTrack,
    NNTrack,
    VelocityTie,
    hsgp_start,
)
