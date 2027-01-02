---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Put an uncertainty band on the track

This guide shows how to fit a track together with fits to bootstrap resamples of the
data, and draw a band whose width is the track's uncertainty.
[](../explanation/track-uncertainty.md) explains what the band includes, how well it
is calibrated, and why it is a bootstrap and not a Bayesian neural network.
[](choose-uncertainty.md) helps you decide between this and a posterior, and the
[tutorial](../tutorials/bootstrap_band.md) takes you through a first band step by step.

## Fit the ensemble

{func}`~phasecurvefit.bootstrap` takes a {class}`~phasecurvefit.TrackPipeline` and
the data. It fits the data once, then refits `n_samples` resamples of it, each drawn
with replacement. Each resample costs one `pipe.fit`, and the resamples are fitted
together as one vectorized program. The epoch counts and `n_samples` here are small to
keep the example fast. On real data, keep the default epochs and use at least 20
resamples, since the band's 95% level comes from the tails of the members.

```{code-cell} python
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import phasecurvefit as pcf

rng = np.random.default_rng(0)
ang = jnp.linspace(0.0, jnp.pi, 200)
pos = {
    "x": 5 * jnp.cos(ang) + rng.normal(0, 0.2, 200),
    "y": 5 * jnp.sin(ang) + rng.normal(0, 0.2, 200),
}
vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}

plan = pcf.Plan(encoder=100, decoder=50, joint=50)
pipe = pcf.TrackPipeline(plan=plan)
ensemble = pcf.bootstrap(pipe, jr.key(0), pos, vel, n_samples=5)
len(ensemble)
```

`ensemble.reference` is the fit to all the data, an
{class}`~phasecurvefit.TrackResult` like the one `pipe.result` returns.
`ensemble[i]` is the fit to resample `i`, applied to all the data, so every member has a
$\gamma$ for every sample.

## Draw the band

{meth}`~phasecurvefit.TrackEnsemble.band_radius` gives, at points on the reference
track, the distance from it that holds a given fraction of the members. Each fit
has its own $\gamma$, so the members are compared with the reference in space, across
the track, and not at equal $\gamma$. Each member is followed along the reference, so
where the track crosses itself it is compared on the same branch. On such a track, a
member that covers only a small part of it can still be matched to the wrong part.

```{code-cell} python
import matplotlib.pyplot as plt

ref = ensemble.reference
gamma = jnp.linspace(*ref.track_range, 200)
r68 = ensemble.band_radius(gamma, 0.68)

# the normal to the track, to draw the band on either side of it
track, slope = jax.jvp(ref, (gamma,), (jnp.ones_like(gamma),))
x, y = track.values()
dx, dy = slope.values()
nx, ny = -dy / jnp.hypot(dx, dy), dx / jnp.hypot(dx, dy)

# draw the band only where enough members reach to define it
ok = jnp.isfinite(r68)

fig, ax = plt.subplots()
ax.scatter(pos["x"], pos["y"], s=2, c="0.6")
ax.plot(x, y, c="C0")
ax.fill(
    jnp.concat([(x + r68 * nx)[ok], (x - r68 * nx)[ok][::-1]]),
    jnp.concat([(y + r68 * ny)[ok], (y - r68 * ny)[ok][::-1]]),
    color="C0",
    alpha=0.3,
)
ax.set_aspect("equal")
```

The band's radius is NaN where fewer than the requested fraction of members reach that
far, usually just inside the ends of the track. A member that stops short counts as
outside the band, so the band never rests on the few members that happen to reach.

## Use the offsets directly

{meth}`~phasecurvefit.TrackEnsemble.offsets` returns each member's offset vector from
the reference, with shape `(len(ensemble), len(gamma), n_spatial_dims)`. Use it for bands
of a different shape, such as a separate width in each direction across a 3-D track.

```{code-cell} python
ensemble.offsets(gamma).shape
```

## Use draws from your own model

The members do not have to come from a bootstrap.
{meth}`TrackEnsemble.from_draws <phasecurvefit.TrackEnsemble.from_draws>` takes a
function that builds a track from one draw, the draws, and a reference track to measure
from. The result has the same `band_radius` and `offsets`.
[](numpyro.md#draw-the-band) does this for the posterior of a NumPyro model.

## With measurement errors

If you know each tracer's position error, pass it as `position_errors`, a dict with
the same keys as the positions, holding the 1σ error of each tracer, in the units of
the positions or, for Quantities, any unit that converts to them. Both `pipe.fit` and
{func}`~phasecurvefit.bootstrap` take it, and a resampled tracer keeps its
error. With a {class}`~phasecurvefit.nn.MixtureMembershipConfig` the errors enter the
likelihood, so the fitted width `model.width` is the width of the track itself, with
the measurement error taken out. Without one, each position residual is weighted by
its inverse variance. `pcf.order` takes `position_errors` too and puts them on its
result, so {meth}`~phasecurvefit.nn.TrackTrainer.prepare` finds them there; the
orderers do not use them yet.

```{code-cell} python
err = {"x": jnp.full(200, 0.2), "y": jnp.full(200, 0.2)}
trainer = pcf.nn.TrackTrainer(membership=pcf.nn.MixtureMembershipConfig())
pipe_err = pcf.TrackPipeline(trainer=trainer, plan=plan)
state, _ = pipe_err.fit(jr.key(0), pos, vel, position_errors=err)
fitted = pipe_err.result(state, pos, vel)
fitted.model.width(jnp.array(0.0))
```

The width is in the normalized units of the networks, like `sigma_init`. The errors
are used only in the last, joint phase of training. The MST and SOM ordering ignores
them, and so do velocities, whose errors are not used at all. The band from
`bootstrap` is still the spread over resamples, and the measurement error is not
added to it a second time.

## With weights

`weights` are resampled along with the samples, so a resampled sample keeps its
weight. A bootstrap treats each sample as one independent draw. The band is then an
honest uncertainty for stars, but not for the pixels of an image, which are not
independent draws ([](../explanation/density-fields.md)).
