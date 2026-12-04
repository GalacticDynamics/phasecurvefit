r"""Distance metrics for the local-flow walk.

The metric system provides pluggable distance calculations that determine how
the algorithm selects the next point in a phase-space trajectory. Different
metrics enable different physical interpretations and behaviors.

Built-in Metrics
----------------

AlignedMomentumDistanceMetric
    The standard metric from Nibauer et al. (2022). Combines spatial distance
    with velocity alignment using a momentum penalty term:

    $$ d = d_0 + \lambda (1 - \cos\theta) $$

    where $d_0$ is the Euclidean distance between positions,
    :math:`\theta` is the angle between the current velocity and the
    direction to the candidate point, and $\lambda$ is the momentum
    weight parameter.

    This metric favors points that align with the current velocity direction,
    making it effective for tracing coherent flows in phase-space.

SpatialDistanceMetric
    Position-only metric that computes pure Euclidean distance, ignoring
    velocity information. Equivalent to standard nearest-neighbor search.

Custom Metrics
--------------

You can implement custom metrics by subclassing ``AbstractDistanceMetric``
and implementing the ``__call__`` method. It receives the current point's
position and velocity (scalar components), the positions and velocities of all
points (array components), and ``metric_scale``, and returns one distance per
point.

>>> import jax
>>> import jax.numpy as jnp
>>> import phasecurvefit as pcf
>>> from phasecurvefit.metrics import AbstractDistanceMetric
>>> class Full6DMetric(AbstractDistanceMetric):
...     # 6D Cartesian distance with velocity weighting.
...     def __call__(
...         self, current_pos, current_vel, positions, velocities, metric_scale
...     ):
...         pos_diff = jax.tree.map(jnp.subtract, positions, current_pos)
...         pos_sq = sum(jax.tree.leaves(jax.tree.map(jnp.square, pos_diff)))
...         vel_diff = jax.tree.map(jnp.subtract, velocities, current_vel)
...         vel_sq = sum(jax.tree.leaves(jax.tree.map(jnp.square, vel_diff)))
...         return jnp.sqrt(pos_sq + metric_scale**2 * vel_sq)

>>> pos = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.0, 0.5, 1.0])}
>>> vel = {"x": jnp.array([1.0, 1.0, 1.0]), "y": jnp.array([0.5, 0.5, 0.5])}
>>> config = pcf.WalkConfig(metric=Full6DMetric())
>>> orderer = pcf.orderers.LocalFlowOrderer(
...     config=config, start_idx=0, metric_scale=1.0
... )
>>> pcf.order(pos, vel, orderer).indices
Array([0, 1, 2], dtype=int32)

See the Metrics Guide in the documentation for more details and examples.

References
----------
Nibauer, J., Belokurov, V., Cranmer, M., Goodman, J., & Ho, S. (2022).
Charting Galactic Accelerations with Stellar Streams and Machine Learning.
ApJ 940, 22. arXiv:2205.11767, doi:10.3847/1538-4357/ac93ee

"""

__all__: tuple[str, ...] = (
    "AbstractDistanceMetric",
    "AlignedMomentumDistanceMetric",
    "SpatialDistanceMetric",
    "FullPhaseSpaceDistanceMetric",
)

from ._src.metrics import (
    AbstractDistanceMetric,
    AlignedMomentumDistanceMetric,
    FullPhaseSpaceDistanceMetric,
    SpatialDistanceMetric,
)
