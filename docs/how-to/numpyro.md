---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Use a stream in a NumPyro model

This guide shows how to put a stream into a [NumPyro](https://num.pyro.ai) model of
your own, fit the track with stochastic variational inference (SVI), and read off the
track's band and each star's membership probability. The model can hold anything else
you want to infer with it, such as a physical parameter or a second stream. If this is your first
one, start with the [tutorial](../tutorials/numpyro_stream.md).

It needs the `numpyro` extra:

```bash
pip install "phasecurvefit[numpyro]"
```

Two objects do the work. A track, from {mod}`phasecurvefit.tracks`, is a plain value:
a curve with a width, built from arrays. A stream, from {mod}`phasecurvefit.numpyro`,
is a NumPyro distribution around a track. The priors are yours. Your model
samples the parameters of the track, builds the track from them, and passes it to
{func}`~phasecurvefit.numpyro.stream`.

## Put the stars in a frame

A {class}`~phasecurvefit.tracks.Frame` holds the shift and scale between your data
and the scaled coordinates the model works in, where a typical value is 1.
{meth}`~phasecurvefit.tracks.Frame.stack` turns the dictionaries into one array with a
row per star.

```{code-cell} python
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from phasecurvefit.tracks import Frame

rng = np.random.default_rng(0)
gamma = jnp.linspace(-1.0, 1.0, 150)
pos = {
    "x": 5 * jnp.cos(1.5 * gamma) + rng.normal(0, 0.2, 150),
    "y": 5 * jnp.sin(1.5 * gamma) + rng.normal(0, 0.2, 150),
}

frame = Frame.from_data(pos)
w = frame.stack(pos)
w.shape
```

Here the $\gamma$ of every star is known. For real data, take it from an ordering or
from {meth}`phasecurvefit.TrackPipeline.encode`. The model only uses it to choose a
starting point.

## Write the model

This track is a Gaussian process in $\gamma$, written in a Hilbert-space basis
({class}`~phasecurvefit.tracks.HSGPTrack`). It needs no network.

```{code-cell} python
from functools import partial

import numpyro
import numpyro.distributions as dist
import phasecurvefit.numpyro as pnp
from phasecurvefit.tracks import HSGPTrack, hsgp_start

n_basis = 12
bg = pnp.uniform_background(w)
gp_track = partial(HSGPTrack, length=jnp.full(2, 0.3), frame=frame)


def model(w):
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.5))
    f = numpyro.sample("f", dist.Beta(9.0, 1.0))
    alpha = numpyro.sample("alpha", dist.HalfNormal(1.0).expand([2]).to_event(1))
    beta = numpyro.sample("beta", dist.Normal().expand([2, n_basis]).to_event(2))
    track = gp_track(beta=beta, alpha=alpha).with_width_scale(sigma)
    pnp.stream("gd1", track, w, f=f, bg=bg)
```

`gp_track` is {class}`~phasecurvefit.tracks.HSGPTrack` with its length scale and frame
filled in. The model, the reference track and the band below all use it, so they share
those two. To infer the length scale as well, leave `length` out of the `partial` and pass
it beside `beta` and `alpha`.

`f` is the prior probability that a star belongs to the stream, and `bg` is the
distribution of the stars that do not. `with_width_scale` sets the width in the
model's scaled coordinates. {meth}`~phasecurvefit.tracks.AbstractTrack.with_width`
takes it in the units of the frame.

The stream is a sum over 64 values of $\gamma$. Neighbouring values should be no
further apart than about twice the width of the track. For a thin or long stream, pass
a larger `n_grid`.

## Fit it

Start the inference at a track through the stars. From a random start the sum over
$\gamma$ can settle on a track that visits the stars in the wrong order.

```{code-cell} python
from numpyro.infer import SVI, Predictive, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoMultivariateNormal

start = {
    "beta": hsgp_start(w, gamma, jnp.ones(len(w)), n_basis),
    "alpha": jnp.ones(2),
    "sigma": jnp.array(0.1),
    "f": jnp.array(0.95),
}
guide = AutoMultivariateNormal(model, init_loc_fn=init_to_value(values=start))
svi = SVI(model, guide, numpyro.optim.ClippedAdam(5e-3), Trace_ELBO())
result = svi.run(jr.key(0), 1000, w, progress_bar=False)
draws = guide.sample_posterior(jr.key(1), result.params, sample_shape=(100,))
print(f"width {float(draws['sigma'].mean() * frame.q_scale[0]):.2f}")
```

1000 steps keep this example fast. Check that the loss, `result.losses`, has levelled
off, and run more steps if it has not. NUTS takes the same model.

## Draw the band

{meth}`TrackEnsemble.from_draws <phasecurvefit.TrackEnsemble.from_draws>` takes the
function that builds the track, the draws, and a reference track to measure them from.
The function gets one draw, a dict of all the sites in the model, and takes what the track
needs. Here the reference is the track at the median of the guide.
{meth}`~phasecurvefit.TrackEnsemble.band_radius` then gives the distance from the
reference that holds 68% of the draws, as it does for a bootstrap
([](track-uncertainty.md)).

```{code-cell} python
import matplotlib.pyplot as plt
import phasecurvefit as pcf


def make_track(draw):
    return gp_track(beta=draw["beta"], alpha=draw["alpha"])


reference = make_track(guide.median(result.params))
ensemble = pcf.TrackEnsemble.from_draws(make_track, draws, reference=reference)

grid = jnp.linspace(-1.0, 1.0, 100)
r68 = ensemble.band_radius(grid)
ok = jnp.isfinite(r68)  # NaN where too few draws reach, near the ends

# the track and its derivative, for the normal to it
curve, slope = jax.jvp(reference, (grid,), (jnp.ones_like(grid),))
x, y = curve.values()
dx, dy = slope.values()
nx, ny = -dy / jnp.hypot(dx, dy), dx / jnp.hypot(dx, dy)

fig, ax = plt.subplots()
ax.scatter(pos["x"], pos["y"], s=4, c="0.6")
ax.plot(x, y, c="C0")
ax.fill(
    jnp.concat([(x + r68 * nx)[ok], (x - r68 * nx)[ok][::-1]]),
    jnp.concat([(y + r68 * ny)[ok], (y - r68 * ny)[ok][::-1]]),
    color="C0",
    alpha=0.3,
)
ax.set_aspect("equal")
```

Do not take the spread of the draws at equal $\gamma$ as the band. The stars do not fix
$\gamma$ itself, so a draw can slide along the stream and still pass through the same
stars. The spread at equal $\gamma$ includes that sliding, and here it is a few times
wider than the band. The ensemble measures each draw at its nearest point to the
reference, across the track.

NUTS has no guide. After it, use `make_track` of a single draw with a high posterior
density as the reference.

## Read the memberships

`stream` records each star's membership probability and mean $\gamma$ as
`gd1/p_member` and `gd1/gamma_mean`. NUTS stores them with the samples. After SVI,
`Predictive` gives them. `params` matters when your model has network weights as params:
without it, `Predictive` uses the weights the model started from. The draws of
`guide.sample_posterior` have entries with these two names as well, but for such a model
they are computed with the starting weights, so use the ones from `Predictive`.

```{code-cell} python
post = Predictive(model, posterior_samples=draws, params=result.params)(jr.key(2), w)
p_member = post["gd1/p_member"].mean(axis=0)
p_member.shape
```

## Start from a trained network

A fitted {class}`~phasecurvefit.TrackPipeline` gives its track as a value too:

```{code-cell} python
vel = {"x": -jnp.sin(1.5 * gamma), "y": jnp.cos(1.5 * gamma)}
pipe = pcf.TrackPipeline(plan=pcf.Plan(encoder=100, decoder=100, joint=50))
state, _ = pipe.fit(jr.key(0), pos, vel)

net_track = pipe.track(state)
params = pipe.params(state)
```

Its frame is the normalizer of the fit. Used as it is, the track is fixed, and the
model infers whatever else is in it. To infer its weights:

- NumPyro's own `eqx_module` makes the decoder's weights params, which SVI optimizes from
  their trained values.
- {func}`~phasecurvefit.numpyro.bayes_module` puts normal priors on the last layer,
  centred on the trained values, for NUTS or SVI. If the decoder has a fitted velocity
  width (`v_width`), the last layer of that network gets the prior too. Pass `keys=` to
  choose the weights yourself.

For the first, register the decoder inside your model and put it back into the track. The
name ends in `/decoder`, so that `from_numpyro` below finds the weights:

```python
import equinox as eqx
from numpyro.contrib.module import eqx_module


def with_decoder_params(track):
    decoder = eqx_module("trk/decoder", track.decoder)
    return eqx.tree_at(lambda t: t.decoder, track, decoder)
```

Use `eqx_module` on the decoder only. On the network of a fitted width, `track.width`, it
also trains the cap `sigma_max`. For that network, call `bayes_module` with
`part="width"`, which keeps the cap fixed.

The rest of this section uses `bayes_module`:

```{code-cell} python
net_w = net_track.frame.stack(pos)


def network_model(w):
    track = pnp.bayes_module("trk", net_track, scale=0.05)
    sigma = numpyro.sample("sigma", dist.LogNormal(jnp.log(0.1), 0.5))
    track = track.with_width_scale(sigma)
    f = numpyro.sample("f", dist.Beta(9.0, 1.0))
    pnp.stream("gd1", track, w, f=f, bg=pnp.uniform_background(w))
```

The weights that `bayes_module` samples do not start at their trained values by
themselves. Guides and NUTS draw a start that ignores the prior, which can be far from
the trained track. NumPyro's `init_to_mean` starts every site at the mean of its prior,
and for these weights that is the trained value. The other sites start at their prior
means too, so give them priors with a sensible mean. Here the width starts near 0.1:

```{code-cell} python
from numpyro.infer import init_to_mean
from numpyro.infer.autoguide import AutoNormal

net_guide = AutoNormal(network_model, init_loc_fn=init_to_mean, init_scale=0.01)
optimizer = numpyro.optim.Adam(lambda step: 1e-3 * 0.01 ** (step / 1000))
net_svi = SVI(network_model, net_guide, optimizer, Trace_ELBO())
net_result = net_svi.run(jr.key(0), 1000, net_w, progress_bar=False)
```

The network has many weights, and SVI moves them all at once. A small `init_scale` and a
learning rate that shrinks keep the track near its start. Here it stays within about 0.1
of the trained track, and the stars scatter about it by 0.2. The loss levels off here
only because the steps have become small, and with a slower decay it falls much further.
Run more steps, with a slower decay, before you use the spread of the draws. For NUTS,
pass the same start as `NUTS(network_model, init_strategy=init_to_mean)`.

A fit has a width of its own only when it used mixture membership
([](outliers.md)). `with_width_scale` multiplies that width when there is one, so then
give it a prior around 1.

{func}`~phasecurvefit.numpyro.from_numpyro` puts the inferred weights back into the
{class}`~phasecurvefit.FitParams` of the fit, so that you can save them or go on training
from them. After SVI on a `bayes_module`, some weights are params and the others are in
the guide, so pass both:

```{code-cell} python
values = net_result.params | net_guide.median(net_result.params)
fitted = pipe.track(pnp.from_numpyro(values, base=params, name="trk"))
radius = jnp.hypot(*fitted(jnp.linspace(-1.0, 1.0, 100)).values())
print(f"radius {float(radius.mean()):.1f}")
```

For a band, build one track per draw in the same way. SVI also moved the weights that are
params, and the draws of the guide do not hold those, so put them into `base` first:

```{code-cell} python
moved = pnp.from_numpyro(net_result.params, base=params, name="trk")


def make_net_track(draw):
    return pipe.track(pnp.from_numpyro(draw, base=moved, name="trk"))


net_draws = net_guide.sample_posterior(jr.key(1), net_result.params, sample_shape=(20,))
net_band = pcf.TrackEnsemble.from_draws(make_net_track, net_draws, reference=fitted)
len(net_band)
```

After NUTS, pass `base=params`, because NUTS keeps those weights at their trained values.

The default decoder has no velocity curve, so its stars are positions alone:
`track.frame.stack(q)`. A phase-space decoder
({class}`~phasecurvefit.nn.PhaseSpaceTrackNet` or
{class}`~phasecurvefit.nn.SharedPhaseSpaceTrackNet`) has one, and takes
`track.frame.stack(q, p)`. Its velocity width is the fitted `v_width` if the decoder
has one, and otherwise the constant width that `lambda_v` stands for. The tangent coupling it was trained with is
a prior on the track. Add it to the model once:

```python
def coupling_term(track, grid):
    numpyro.factor("coupling", track.coupling_log_prior(grid))
```

## Tie velocities to a track of positions

A Gaussian-process track can have rows for the velocities, and then nothing makes its
velocities point along its curve. A {class}`~phasecurvefit.tracks.VelocityTie` does. The
track holds positions only, and the stars' velocities have a mean along its tangent, in
the direction of growing $\gamma$, with a speed and a width that you infer. Pass it to
`stream` as `tie=`:

```{code-cell} python
from phasecurvefit.tracks import VelocityTie

star_vel = {c: v + rng.normal(0, 0.1, 150) for c, v in vel.items()}
tie_frame = Frame.from_data(pos, star_vel)
tie_w = tie_frame.stack(pos, star_vel)
tie_track = partial(HSGPTrack, length=jnp.full(2, 0.3), frame=tie_frame)


def tied_model(w):
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.5))
    f = numpyro.sample("f", dist.Beta(9.0, 1.0))
    alpha = numpyro.sample("alpha", dist.HalfNormal(1.0).expand([2]).to_event(1))
    beta = numpyro.sample("beta", dist.Normal().expand([2, n_basis]).to_event(2))
    speed = numpyro.sample("speed", dist.LogNormal(0.0, 0.5))
    sigma_v = numpyro.sample("sigma_v", dist.HalfNormal(0.5))

    track = tie_track(beta=beta, alpha=alpha).with_width_scale(sigma)
    tie = VelocityTie(speed=speed, sigma=sigma_v)
    pnp.stream("gd1", track, w, f=f, bg=pnp.uniform_background(w), tie=tie)


tie_start = {
    "beta": hsgp_start(tie_w[:, :2], gamma, jnp.ones(len(tie_w)), n_basis),
    "alpha": jnp.ones(2),
    "sigma": jnp.array(0.1),
    "f": jnp.array(0.95),
    "speed": jnp.array(1.0),
    "sigma_v": jnp.array(0.2),
}
tie_guide = AutoMultivariateNormal(
    tied_model, init_loc_fn=init_to_value(values=tie_start), init_scale=0.01
)
tie_svi = SVI(tied_model, tie_guide, numpyro.optim.ClippedAdam(5e-3), Trace_ELBO())
tie_result = tie_svi.run(jr.key(0), 1000, tie_w, progress_bar=False)
tie_median = tie_guide.median(tie_result.params)
print(f"speed {float(tie_median['speed']):.2f}, true 1.00")
print(f"velocity width {float(tie_median['sigma_v']):.2f}, true 0.10")
```

The speed and the width are physical: Quantities, or numbers in the units of the frame.
The speed can also be a function of $\gamma$. Add an `offset=`, another function of
$\gamma$, when the stars move a few degrees off the track. Without it, many stars pull
the track onto their velocities.

## Add a term about the track

What you know about the track itself, and not about the stars, goes into the model once,
beside the stream. Here the track is known to pass near a point `q0` at $\gamma = 0$:

```python
def through_point(track, q0):
    here = track.mean(jnp.array(0.0))
    numpyro.factor(
        "point", dist.Normal(track.frame.stack(q0), 0.05).log_prob(here).sum()
    )
```

If you know the shape of the curve, make it the track: write a function from $\gamma$ to
positions, or to positions and velocities, and wrap it in a
{class}`~phasecurvefit.tracks.FunctionTrack` ([](function-track.md)).

## Add errors, weights and units

- `err=` and `verr=` take each star's measurement errors, as dictionaries like the
  data. They are added to the width in quadrature.
- `weights=` counts stars. A star of weight 2 is two stars, and one of weight 0 is
  absent, and its row may be NaN. `Frame.from_data` takes no weights, so leave absent
  stars out of its data, or set both their positions and their velocities to NaN. A star
  whose velocity alone is NaN still counts in the scale of the positions.
- `mask=` leaves rows out. Masked rows may be NaN, so arrays can be padded to one
  length.
- With `unxt` Quantities, build the frame with `usys=` and run the model under
  `unxts.interop.numpyro.unitful` with the same unit system. Priors, widths and errors
  then take Quantities. The stars themselves have no unit in the frame. The draws come
  back as bare numbers in the unit system of `unitful`, and a track reads bare numbers in
  the units of its frame. So if you ran the model in another unit system, pass the draws
  through `unxts.interop.numpyro.attach_units` before you build tracks from them.
