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

# A stellar stream among field stars

+++

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/examples/stream.ipynb)

+++

What track, width and list of members do we get for a simulated stellar stream among field
stars, in physical units? The data are 1000 stars of the mock stream from the
[stream tutorial](../tutorials/stream_autoencoder.md) and 40 field stars. The simulation
also says which stars belong to the stream.

```{code-cell} ipython3
# On Colab, clone the repository, install the locked dependencies, and run from
# docs/examples. Elsewhere it does nothing: run from docs/examples with the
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
    %cd docs/examples
```

```{code-cell} ipython3
from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Predictive, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoMultivariateNormal

import unxt as u

import phasecurvefit as pcf
import phasecurvefit.numpyro as pnp
from phasecurvefit.tracks import Frame, HSGPTrack, hsgp_start
```

## The data

```{code-cell} ipython3
N, N_FIELD = 1000, 40
rng = np.random.default_rng(1)
with np.load("../tutorials/mockstream.npz") as cache:
    rows = rng.permutation(len(cache["q"]))[:N]
    q, p = cache["q"][rows], cache["p"][rows]

q = np.concatenate([q, rng.uniform(q.min(0), q.max(0), (N_FIELD, 3))])
p = np.concatenate([p, rng.normal(0, 0.12, (N_FIELD, 3))])
order = rng.permutation(N + N_FIELD)
in_stream = order < N
pos = {c: u.Q(jnp.asarray(q[order, i]), "kpc") for i, c in enumerate("xyz")}
vel = {c: u.Q(jnp.asarray(p[order, i]), "kpc/Myr") for i, c in enumerate("xyz")}
usys = u.unitsystems.galactic
```

## Fit the track

The mixture gives each star a membership probability while the track is fitted
([](../how-to/outliers.md)). The data are Quantities, so the fit needs a unit system
([](../how-to/units.md)).

```{code-cell} ipython3
trainer = pcf.nn.TrackTrainer(
    membership=pcf.nn.MixtureMembershipConfig(
        sigma_init=0.3, sigma_ceiling=(1.0, 0.3), warmup_frac=0.4
    )
)
pipe = pcf.TrackPipeline(
    trainer=trainer, plan=pcf.Plan(encoder=200, decoder=100, joint=200)
)
```

## Refit it to resampled data

`bootstrap` fits all the stars first and then 10 resamples
([](../how-to/track-uncertainty.md)). This is the slow cell.

```{code-cell} ipython3
ensemble = pcf.bootstrap(
    pipe,
    jr.key(1),
    pos,
    vel,
    n_samples=10,
    metadata=pcf.StateMetadata(usys=usys),
)
fitted = ensemble.reference
gamma = jnp.linspace(*fitted.track_range, 200)
r_boot = ensemble.band_radius(gamma)
print(f"median 68% band radius {jnp.nanmedian(r_boot.value):.3f} {r_boot.unit}")
```

## Model it in NumPyro

The density of stars changes along a stream and so may its width, so this Gaussian-process
track has a row for each ([](../how-to/numpyro.md)).

```{code-cell} ipython3
frame = Frame.from_data(pos, usys=usys)
w = frame.stack(pos)
n_basis = 16
gp_track = partial(
    HSGPTrack,
    frame=frame,
    line_density=True,
    varying_width=True,
    gamma_range=fitted.track_range,
)


def model(w):
    # five rows: x, y, z, the log line density and the log width
    alpha = numpyro.sample("alpha", dist.HalfNormal(1.0).expand([5]).to_event(1))
    length = numpyro.sample(
        "length", dist.LogNormal(jnp.log(0.3), 0.3).expand([5]).to_event(1)
    )
    beta = numpyro.sample("beta", dist.Normal().expand([5, n_basis]).to_event(2))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.3))
    f = numpyro.sample("f", dist.Beta(9.0, 1.0))
    track = gp_track(beta=beta, alpha=alpha, length=length)
    track = track.with_width_scale(sigma)
    pnp.stream("stream", track, w, f=f, bg=pnp.uniform_background(w), n_grid=128)


beta = hsgp_start(
    w,
    fitted.gamma,
    fitted.membership_prob > 0.5,
    n_basis,
    gamma_range=fitted.track_range,
)
start = {
    "beta": jnp.concat([beta, jnp.zeros((2, n_basis))]),
    "alpha": jnp.ones(5),
    "length": jnp.full(5, 0.3),
    "sigma": jnp.array(0.1),
    "f": jnp.array(0.95),
}
guide = AutoMultivariateNormal(
    model, init_loc_fn=init_to_value(values=start), init_scale=0.01
)
svi = SVI(model, guide, numpyro.optim.ClippedAdam(5e-3), Trace_ELBO())
result = svi.run(jr.key(2), 4000, w, progress_bar=False)
loss = result.losses
print(
    f"loss: {loss[1700:2000].mean():.1f} at 2000 steps, "
    f"{loss[3400:3700].mean():.1f}, then {loss[-300:].mean():.1f}"
)
```

The loss falls little after 2000 steps. It still moves up and down by about ten, because
the size of the steps is fixed.

```{code-cell} ipython3
def make_track(draw):
    return gp_track(beta=draw["beta"], alpha=draw["alpha"], length=draw["length"])


draws = guide.sample_posterior(jr.key(3), result.params, sample_shape=(200,))
reference = make_track(guide.median(result.params))
posterior = pcf.TrackEnsemble.from_draws(make_track, draws, reference=reference)
r_post = posterior.band_radius(gamma)

sites = Predictive(model, posterior_samples=draws)(jr.key(4), w)
p_member = sites["stream/p_member"].mean(axis=0)
print(f"median 68% band radius {jnp.nanmedian(r_post.value):.3f} {r_post.unit}")
print(
    f"f {draws['f'].mean():.3f} +- {draws['f'].std():.3f}, "
    f"simulated {N / (N + N_FIELD):.3f}"
)
```

## The track and its bands

```{code-cell} ipython3
kpc = jax.tree.map(lambda x: x.value, pos, is_leaf=lambda x: isinstance(x, u.Q))
fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
fig.get_layout_engine().set(w_pad=0.1)
for ax, c in zip(axs[:2], ("y", "z"), strict=True):
    points = ax.scatter(kpc["x"], kpc[c], s=3, c=p_member, cmap="coolwarm_r")
    ax.set(xlabel="x [kpc]", ylabel=f"{c} [kpc]")
fig.colorbar(points, ax=axs[1], label="membership probability")
for name, bands, band_radius, color in (
    ("bootstrap", ensemble, r_boot, "C0"),
    ("posterior", posterior, r_post, "C1"),
):
    line = bands.reference(gamma)
    axs[0].plot(line["x"].value, line["y"].value, c=color, label=name)
    axs[1].plot(line["x"].value, line["z"].value, c=color)
    axs[2].plot(gamma, band_radius.value, c=color, label=name)
axs[0].legend()
axs[2].set(xlabel=r"$\gamma$", ylabel="68% band radius [kpc]", yscale="log")
axs[2].legend();
```

Both tracks run along the stream and lie on top of each other at this scale. The
posterior's band is narrower by a factor of about three in the median. Each band is the
scatter of its own estimate about its own track, so a narrower band does not mean a track
closer to the truth. The posterior's band is widest at the two ends.

`f` comes out at 0.93 and we simulated 0.96. The figure shows the main reason. The track
stops where the tails of the stream thin out, and most of the stars past its ends are
counted as background.

## The width along the stream

```{code-cell} ipython3
def width(params, g):
    """Width of the stream in kpc at one gamma, averaged over x, y and z."""
    track = make_track(params).with_width_scale(params["sigma"])
    return jnp.mean(jnp.exp(track.log_sigma(g)) * frame.q_scale)


widths = jax.vmap(lambda d: jax.vmap(lambda g: width(d, g))(gamma))(draws)
low, middle, high = jnp.quantile(widths, jnp.array([0.16, 0.5, 0.84]), axis=0)

fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.plot(gamma, middle, c="C1")
ax.fill_between(gamma, low, high, color="C1", alpha=0.3)
ax.set(xlabel=r"$\gamma$", ylabel="width of the stream [kpc]", ylim=(0, None));
```

The line is the median of the draws and the band holds 68% of them. The stream is
narrowest near $\gamma = -0.5$ and widest at its two ends. This width includes everything
that scatters the stars about the track. If you know the errors of your positions, pass
them to `stream` as `err=` and the width comes out without them ([](../how-to/numpyro.md)).

## Which stars belong

```{code-cell} ipython3
for name, prob in (("pipeline", fitted.membership_prob), ("NumPyro", p_member)):
    kept = np.asarray(prob) > 0.5
    print(
        f"{name}: kept {kept[in_stream].sum()} of {N} stream stars, "
        f"rejected {(~kept[~in_stream]).sum()} of {N_FIELD} field stars"
    )
```

Both reject every field star. Most of the stream stars they lose are past the ends of the
track, where the stream has thinned out. The NumPyro model also loses a few that lie far to
the side of it.
