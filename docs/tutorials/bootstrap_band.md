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

# Put a band on the track with bootstrap

+++

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/bootstrap_band.ipynb)

+++

In this tutorial we will fit a track to 215 stars and draw a band around it that shows
how well those stars fix it. We will make two things: an `ensemble`, which holds the
fit and 20 refits, and a figure of the track with its band.

```{code-cell} ipython3
# On Colab, clone the repository, install the locked dependencies, and run from
# docs/tutorials. Elsewhere it does nothing: run from docs/tutorials with the
# `tutorials` extra.
import pathlib
import sys

repo = pathlib.Path("/content/phasecurvefit")
if "google.colab" in sys.modules:
    %pip install -q uv
    if not repo.exists():
        !git clone -q --depth 1 https://github.com/GalacticDynamics/phasecurvefit {repo}
    %cd {repo}
    !uv export -q --frozen --extra tutorials --no-dev --no-editable --no-hashes -o r.txt
    !uv pip install -q --system --python {sys.executable} -r r.txt
    %cd docs/tutorials
```

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt

import phasecurvefit as pcf
```

## Make some stars

First we simulate 200 stars along one wave and add 15 field stars that have nothing to
do with it. We shuffle them, so their order in the arrays says nothing.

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

## Fit the track, then refit it 20 times

`pcf.bootstrap` fits all the stars once. Then it draws 215 stars from them at random,
with repeats, and fits those, 20 times over. This is the slow cell of the page. It takes
a minute or two on a laptop.

```{code-cell} ipython3
pipe = pcf.TrackPipeline(plan=pcf.Plan(encoder=300, decoder=300, joint=200))
ensemble = pcf.bootstrap(pipe, jr.key(1), pos, vel, n_samples=20)
print(len(ensemble), "refits")
```

## Look at the refits

`ensemble.reference` is the fit to all the stars, and `ensemble[i]` is refit `i`. We draw
them all.

```{code-cell} ipython3
reference = ensemble.reference
gamma = jnp.linspace(*reference.track_range, 100)

fig, ax = plt.subplots()
ax.scatter(pos["x"], pos["y"], s=4, c="0.7")
for i in range(len(ensemble)):
    x, y = ensemble[i](jnp.linspace(*ensemble[i].track_range, 100)).values()
    ax.plot(x, y, c="C0", lw=0.4)
x, y = reference(gamma).values()
ax.plot(x, y, c="k")
ax.set(xlabel="x", ylabel="y");
```

The black line is the fit to all the stars and each thin blue line is one refit. Notice
that most of the blue lines stay in one narrow bunch, and that the black line runs along
its edge over most of the wave. One refit went wrong: it starts near the right end, cuts
back across the wave to the left end, and only then follows the stars, as far as the second
bend. We leave it in, because it is part of how uncertain this fit is.

## Measure the spread

`ensemble.band_radius` turns that spread into a number. At each point of the black line
it gives the distance that holds 68% of the refits, which is the radius of the band.

```{code-cell} ipython3
band_radius = ensemble.band_radius(gamma)
print(f"in the middle {float(band_radius[50]):.2f}")
print(f"at its largest {float(jnp.nanmax(band_radius)):.2f}")
print("undefined at", int(jnp.isnan(band_radius).sum()), "of 100 points")
```

The band's radius is undefined, NaN, where too few of the refits reach. Here that is one
point, at the very end of the track.

## Draw the band

Now we draw the band, which reaches that far on both sides of the track. The data are
simulated, so we can draw the curve they came from as well.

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

fig, ax = plt.subplots()
ax.scatter(pos["x"], pos["y"], s=4, c="0.7")
draw_band(ax, reference, gamma, band_radius, "C0", "track and band")
ax.plot(true["x"], true["y"], "k--", lw=0.8, label="true curve")
ax.set(xlabel="x", ylabel="y")
ax.legend();
```

Look at the dashed curve. It stays inside the band along most of the wave and leaves it for
a stretch on the left, before the first bend. The band shows how much the fit scatters
from one resample to the next. An error that every refit shares, such as cutting a bend
short, does not show in it.

## What you made

You fitted a track to 215 stars, refitted it to 20 resamples, and drew a band from the
spread of the refits.

- [](numpyro_stream.md): the next lesson, a model of the same stars in NumPyro.
- [](../how-to/track-uncertainty.md): bands for data with errors, weights or units.
- [](../how-to/choose-uncertainty.md): whether a bootstrap suits your data.
- [](../explanation/track-uncertainty.md): what the band includes and what it misses.
