---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Infer a physical parameter with FunctionTrack

This guide shows how to use a curve of your own as the track, and infer its parameters
from the stars. The example is a logarithmic spiral, and the parameter is its pitch angle.
It needs the `numpyro` extra ([](numpyro.md)). The answer is only as good as the choice of
curve, so use this for a curve you believe the stars follow.

## Write the curve

The curve is a function from its parameters to positions. In a logarithmic spiral the
radius grows by the same factor for every step in angle, and the pitch angle sets that
factor.

```{code-cell} python
import jax
import jax.numpy as jnp
import jax.random as jr


def spiral(phi, pitch, r0):
    """Position at the angle phi, for a pitch angle in degrees and a radius at phi = 0."""
    r = r0 * jnp.exp(phi * jnp.tan(jnp.deg2rad(pitch)))
    return {"x": r * jnp.cos(phi), "y": r * jnp.sin(phi)}
```

If you have velocities too, return a pair of dictionaries, positions and velocities.

## Simulate the stars

300 stars along a spiral with a pitch angle of 15 degrees, scattered by 0.25 kpc, and 15
field stars.

```{code-cell} python
n_stars, n_field = 300, 15

keys = jr.split(jr.key(0), 4)
star_phi = jr.uniform(keys[0], (n_stars,), minval=-1.2, maxval=1.2)
stars = spiral(star_phi, 15.0, 8.0)

pos = {}
for key, c in zip(keys[1:3], ("x", "y"), strict=True):
    k1, k2 = jr.split(key)
    lo, hi = stars[c].min() - 1, stars[c].max() + 1
    field = jr.uniform(k2, (n_field,), minval=lo, maxval=hi)
    scattered = stars[c] + 0.25 * jr.normal(k1, (n_stars,))
    pos[c] = jnp.concat([scattered, field])
```

## Write the model

{class}`~phasecurvefit.tracks.FunctionTrack` wraps a function of $\gamma$ alone, so close
over the parameters. Here $\gamma$ runs from -1 to 1, and `phi_mid` and `phi_half` turn it
into an angle.

```{code-cell} python
import numpyro
import numpyro.distributions as dist
import phasecurvefit.numpyro as pnp
from phasecurvefit.tracks import Frame, FunctionTrack

frame = Frame.from_data(pos)
w = frame.stack(pos)


def make_track(params):
    def curve(gamma):
        phi = params["phi_mid"] + gamma * params["phi_half"]
        return spiral(phi, params["pitch"], params["r0"])

    return FunctionTrack(curve, frame)


def model(w):
    params = {
        "pitch": numpyro.sample("pitch", dist.Normal(0.0, 30.0)),
        "r0": numpyro.sample("r0", dist.LogNormal(jnp.log(8.0), 0.5)),
        "phi_mid": numpyro.sample("phi_mid", dist.Normal(0.0, 0.5)),
        "phi_half": numpyro.sample("phi_half", dist.LogNormal(0.0, 0.5)),
    }
    width = numpyro.sample("width", dist.HalfNormal(1.0))
    f = numpyro.sample("f", dist.Beta(9.0, 1.0))

    track = make_track(params).with_width(width)
    bg = pnp.uniform_background(w)
    pnp.stream("stream", track, w, f=f, bg=bg, n_grid=128)
```

The prior on the pitch angle is broad, so the stars and not the prior set the answer.

## Sample it

Start the sampler near a curve that runs along the stars. For a spiral, a straight line
through the logarithm of the radius against the angle is enough. For a curve with no such
shortcut, start from the pipeline's track ([](autoencoder.md)).

```{code-cell} python
from numpyro.infer import MCMC, NUTS, init_to_value

phi = jnp.arctan2(pos["y"], pos["x"])
slope, log_r0 = jnp.polyfit(phi, jnp.log(jnp.hypot(pos["x"], pos["y"])), 1)
start = {
    "pitch": jnp.rad2deg(jnp.arctan(slope)),
    "r0": jnp.exp(log_r0),
    "phi_mid": (phi.max() + phi.min()) / 2,
    "phi_half": (phi.max() - phi.min()) / 2,
    "width": jnp.array(0.3),
    "f": jnp.array(0.9),
}
kernel = NUTS(model, init_strategy=init_to_value(values=start))
mcmc = MCMC(kernel, num_warmup=300, num_samples=300, progress_bar=False)
mcmc.run(jr.key(3), w, extra_fields=("potential_energy", "diverging"))
draws = mcmc.get_samples()
extra = mcmc.get_extra_fields()
print("divergences:", int(extra["diverging"].sum()))
```

One short chain keeps this example fast. For a result, run several chains and check
$\hat r$ with `mcmc.print_summary()`.

## Read the parameter

```{code-cell} python
for name, truth in (("pitch", 15.0), ("r0", 8.0), ("width", 0.25)):
    d = draws[name]
    print(f"{name} {float(d.mean()):.2f} +- {float(d.std()):.2f}, true {truth}")
```

## Draw the band

The draws make a {class}`~phasecurvefit.TrackEnsemble` here too. NUTS has no guide to take
a median from, so measure from the draw with the highest posterior density.

```{code-cell} python
import matplotlib.pyplot as plt
import phasecurvefit as pcf

site = {name: draws[name] for name in ("pitch", "r0", "phi_mid", "phi_half")}
best = jnp.argmin(extra["potential_energy"])
reference = make_track(jax.tree.map(lambda a: a[best], site))
ensemble = pcf.TrackEnsemble.from_draws(make_track, site, reference=reference)

gamma = jnp.linspace(-1.0, 1.0, 100)
band_radius = ensemble.band_radius(gamma)
x, y = reference(gamma).values()

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
ax.scatter(pos["x"], pos["y"], s=4, c="0.6")
ax.plot(x, y, c="C1")
ax.set(aspect="equal", xlabel="x [kpc]", ylabel="y [kpc]")
bx.plot(gamma, 1000 * band_radius, c="C1")
bx.set(xlabel=r"$\gamma$", ylabel="68% band radius [pc]");
```

The band is too narrow to see on the left panel, so the right panel shows the band's
radius. A spiral has few parameters, and every star helps to fix all of them. The band
says how well the stars fix this spiral, if a spiral is what they follow.
