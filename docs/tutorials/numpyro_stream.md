---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.6
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Write your first NumPyro stream model

+++

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/numpyro_stream.ipynb)

+++

In this tutorial we will write a small NumPyro model of a stream, fit it, and draw its band
next to the one from the [bootstrap tutorial](bootstrap_band.md). At the end we will have a
track with its band, the width of the stream, and the probability that each star belongs to
it.

```{code-cell} ipython3
# On Colab, clone the repository, install the locked dependencies, and run from
# docs/tutorials. Elsewhere it does nothing: run from docs/tutorials with the
# `tutorials` and `numpyro` extras.
import pathlib
import sys

repo = pathlib.Path("/content/phasecurvefit")
if "google.colab" in sys.modules:
    %pip install -q uv
    if not repo.exists():
        !git clone -q --depth 1 https://github.com/GalacticDynamics/phasecurvefit {repo}
    %cd {repo}
    extras = "--extra tutorials --extra numpyro"
    !uv export -q --frozen {extras} --no-dev --no-editable --no-hashes -o r.txt
    !uv pip install -q --system --python {sys.executable} -r r.txt
    %cd docs/tutorials
```

```{code-cell} ipython3
from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Predictive, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoMultivariateNormal

import phasecurvefit as pcf
import phasecurvefit.numpyro as pnp
from phasecurvefit.tracks import Frame, HSGPTrack, hsgp_start
```

## Start from the last lesson

We make the same 215 stars and run the same bootstrap. This is the slow cell again.

```{code-cell} ipython3
def curve(s):
    return {"x": 10 * s, "y": 3 * jnp.sin(jnp.pi * s)}


keys = jr.split(jr.key(0), 8)
s = jr.uniform(keys[0], (200,), minval=-1, maxval=1)
star, slope = jax.vmap(lambda s: jax.jvp(curve, (s,), (1.0,)))(s)

# 200 stars scattered by 0.3 about the curve, then 15 field stars anywhere
pos = {
    "x": jnp.concat(
        [
            star["x"] + 0.3 * jr.normal(keys[1], (200,)),
            jr.uniform(keys[2], (15,), minval=-11, maxval=11),
        ]
    ),
    "y": jnp.concat(
        [
            star["y"] + 0.3 * jr.normal(keys[3], (200,)),
            jr.uniform(keys[4], (15,), minval=-5, maxval=5),
        ]
    ),
}
vel = {
    "x": jnp.concat([slope["x"], 10 * jr.normal(keys[5], (15,))]),
    "y": jnp.concat([slope["y"], 10 * jr.normal(keys[6], (15,))]),
}

shuffle = jr.permutation(keys[7], 215)
is_star = shuffle < 200
pos, vel = jax.tree.map(lambda a: a[shuffle], (pos, vel))
print(int(is_star.sum()), "stars and", int((~is_star).sum()), "field stars")
```

```{code-cell} ipython3
pipe = pcf.TrackPipeline(plan=pcf.Plan(encoder=300, decoder=300, joint=200))
ensemble = pcf.bootstrap(pipe, jr.key(1), pos, vel, n_samples=20)
fitted = ensemble.reference
print(len(ensemble), "refits")
```

## Put the stars in one array

A NumPyro model works on one array of numbers near 1. The frame turns our dictionaries
into that array, with a row for each star.

```{code-cell} ipython3
frame = Frame.from_data(pos)
w = frame.stack(pos)
print(w.shape)
```

## Write the model

Read this cell from the bottom up. The last line is the stream. It needs a track, the
track needs two sets of numbers and a width, and every one of those has a prior.

```{code-cell} ipython3
n_basis = 12
gp_track = partial(
    HSGPTrack,
    length=jnp.full(2, 0.3),
    frame=frame,
    gamma_range=fitted.track_range,
)


def model(w):
    alpha = numpyro.sample("alpha", dist.HalfNormal(1.0).expand([2]).to_event(1))
    beta = numpyro.sample("beta", dist.Normal().expand([2, n_basis]).to_event(2))
    width = numpyro.sample("width", dist.HalfNormal(1.0))
    f = numpyro.sample("f", dist.Beta(9.0, 1.0))
    track = gp_track(beta=beta, alpha=alpha).with_width(width)
    pnp.stream("stream", track, w, f=f, bg=pnp.uniform_background(w))


print(gp_track(beta=jnp.zeros((2, n_basis)), alpha=jnp.ones(2)).track_range)
```

`gp_track` builds the track from `beta` and `alpha`, with everything else filled in
([](../how-to/numpyro.md)). `alpha` and `beta` make the curve, `width` is how far the stars
scatter about it, and `f` is the fraction of the stars that belong to it. The rest are
field stars, spread evenly over the area. The cell prints the range of $\gamma$ that the
track covers, which we took from the pipeline's fit.

## Fit it

The pipeline has already put the stars in order, so we start the model from its
$\gamma$. Then we run 2000 steps of variational inference.

```{code-cell} ipython3
member = fitted.membership_prob > 0.5
start = {
    "beta": hsgp_start(
        w, fitted.gamma, member, n_basis, gamma_range=fitted.track_range
    ),
    "alpha": jnp.ones(2),
    "width": jnp.array(0.5),
    "f": jnp.array(0.9),
}
guide = AutoMultivariateNormal(model, init_loc_fn=init_to_value(values=start))
svi = SVI(model, guide, numpyro.optim.ClippedAdam(5e-3), Trace_ELBO())
result = svi.run(jr.key(2), 2000, w, progress_bar=False)

loss = result.losses
print(f"first 100 steps {float(loss[:100].mean()):.1f}")
print(f"steps 1400 to 1700 {float(loss[1400:1700].mean()):.1f}")
print(f"last 300 steps {float(loss[-300:].mean()):.1f}")
```

Notice that the last two numbers are nearly the same. The loss has levelled off, so the fit
is done.

## Read the width

We draw 200 samples from the fitted posterior and read off the width and the fraction.

```{code-cell} ipython3
draws = guide.sample_posterior(jr.key(3), result.params, sample_shape=(200,))
for name, truth in (("width", 0.3), ("f", 200 / 215)):
    value = draws[name]
    mean, std = float(value.mean()), float(value.std())
    print(f"{name} {mean:.3f} +- {std:.3f}, true {truth:.3f}")
```

## Draw both bands

Each sample is a track. `make_track` picks `beta` and `alpha` out of a sample and builds
it. `TrackEnsemble.from_draws` collects the tracks into the same kind of object that
`bootstrap` returned, so we draw the two bands with the same function.

```{code-cell} ipython3
def make_track(draw):
    return gp_track(beta=draw["beta"], alpha=draw["alpha"])


reference = make_track(guide.median(result.params))
posterior = pcf.TrackEnsemble.from_draws(make_track, draws, reference=reference)
print(len(posterior), "draws")
```

```{code-cell} ipython3
def draw_band(ax, track, gamma, band_radius, color, label):
    line, slope = jax.jvp(track, (gamma,), (jnp.ones_like(gamma),))
    x, y = line.values()
    dx, dy = slope.values()
    nx, ny = -dy / jnp.hypot(dx, dy), dx / jnp.hypot(dx, dy)
    ok = jnp.isfinite(band_radius)
    ax.plot(x, y, c=color, label=label)
    ax.fill(
        jnp.concat([(x + band_radius * nx)[ok], (x - band_radius * nx)[ok][::-1]]),
        jnp.concat([(y + band_radius * ny)[ok], (y - band_radius * ny)[ok][::-1]]),
        color=color,
        alpha=0.3,
    )


true = curve(jnp.linspace(-1, 1, 400))


def rms_distance(track, gamma):
    x, y = track(gamma).values()
    d = jnp.hypot(x[:, None] - true["x"], y[:, None] - true["y"]).min(axis=1)
    return float(jnp.sqrt(jnp.mean(d**2)))


gamma = jnp.linspace(*fitted.track_range, 100)
fig, ax = plt.subplots()
ax.scatter(pos["x"], pos["y"], s=4, c="0.7")
for name, bands, color in (
    ("bootstrap", ensemble, "C0"),
    ("posterior", posterior, "C1"),
):
    band_radius = bands.band_radius(gamma)
    draw_band(ax, bands.reference, gamma, band_radius, color, name)
    print(
        f"{name}: median band radius {float(jnp.nanmedian(band_radius)):.2f}, "
        f"rms distance to the true curve {rms_distance(bands.reference, gamma):.2f}"
    )
ax.plot(true["x"], true["y"], "k--", lw=0.8, label="true curve")
ax.set(xlabel="x", ylabel="y")
ax.legend();
```

The posterior's band is the narrower one, by a factor of two to three. Each band is the
scatter of its own estimate about its own track. The pipeline refits every step and its
track moves a good deal from one refit to the next. The model fits one smooth curve to all
the stars at once, and that curve moves less. Its track is also closer to the dashed curve
here, by a similar factor.

A narrow band is not a better one by itself. The dashed curve leaves both bands in
places.

Look at the two ends too. In its last stretch the orange track turns up too steeply on the
left and down too steeply on the right. On the left, the track's range of $\gamma$ stops
short of the last stars, and the model gathers them near the end. Trust the track least at
its ends.

## Find the field stars

The model also gives each star a probability of belonging to the stream.

```{code-cell} ipython3
sites = Predictive(model, posterior_samples=draws)(jr.key(4), w)
p_member = sites["stream/p_member"].mean(axis=0)
print("stars kept:", int((p_member[is_star] > 0.5).sum()), "of 200")
print("field stars rejected:", int((p_member[~is_star] < 0.5).sum()), "of 15")
```

The model kept every star of the stream and 4 of the 15 field stars. The field stars are
spread over the whole area, so a few of them fall on the stream, and nothing in their
positions gives them away.

## What you made

You wrote a stream as one line of a NumPyro model, fitted it, and read off its width, its
band and its members.

- [](../how-to/numpyro.md): NUTS, networks, velocities, errors and units in the same model.
- [](../how-to/function-track.md): use a curve of your own and infer its parameters.
- [](../explanation/track-uncertainty.md): why the two bands differ.
- [](../examples/index.md): both bands on a harder curve and on a stellar stream.
