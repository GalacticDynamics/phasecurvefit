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

# A curve that crosses itself, with a background

+++

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/examples/epitrochoid.ipynb)

+++

How close do a fitted track and its bands come to a known curve that crosses itself, when
background points lie all around it? The data are 2400 points along an epitrochoid with
five loops, scattered by 6 m, and 120 background points.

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

import phasecurvefit as pcf
import phasecurvefit.numpyro as pnp
from phasecurvefit.tracks import Frame, HSGPTrack, hsgp_start
```

## The data

```{code-cell} ipython3
N, N_FIELD, WIDTH = 2400, 120, 6.0


def curve(t):
    """Return an epitrochoid with five loops, in metres."""
    return {
        "x": 144 * jnp.cos(t) - 108 * jnp.cos(6 * t),
        "y": 144 * jnp.sin(t) - 108 * jnp.sin(6 * t),
    }


keys = jr.split(jr.key(0), 6)
t = jr.uniform(keys[0], (N,), minval=0.09, maxval=6.2)
q, p = jax.vmap(lambda t: jax.jvp(curve, (t,), (1.0,)))(t)

pos, vel = {}, {}
for key, c in zip(keys[1:3], ("x", "y"), strict=True):
    k = jr.split(key, 3)
    field_q = jr.uniform(k[1], (N_FIELD,), minval=-280, maxval=280)
    pos[c] = jnp.concat([q[c] + WIDTH * jr.normal(k[0], (N,)), field_q])
    vel[c] = jnp.concat([p[c], 450 * jr.normal(k[2], (N_FIELD,))])

shuffle = jr.permutation(keys[3], N + N_FIELD)
on_curve = shuffle < N
t = jnp.concat([t, jnp.full(N_FIELD, jnp.nan)])[shuffle]
pos, vel = jax.tree.map(lambda a: a[shuffle], (pos, vel))
```

## Order the points

The strands meet at the crossings, so the ordering has to use the velocities. We build a
minimum spanning tree that avoids links between points moving in different directions and
refine it with a self-organizing map ([](../how-to/choose-orderer.md)).

```{code-cell} ipython3
orderer = pcf.orderers.MSTOrderer(
    k=48,
    jump_cap=float("inf"),
    velocity_factor=30.0,
    sever_cos_threshold=0.8,
    orient_by_velocity=True,
    on_disconnected="largest",
) | pcf.orderers.SOMOrderer(n_prototypes=60, outlier_mixture=pcf.som.SOMMixture())
ordering = pcf.order(pos, vel, orderer)


def report(name, ordering, t):
    """Compare an ordering with the true one."""
    idx = np.asarray(ordering.ordering)
    t = np.asarray(t)[idx]
    kept = np.isfinite(t)  # background points have no t
    rank = np.argsort(np.argsort(t[kept]))
    rho = np.corrcoef(rank, np.arange(kept.sum()))[0, 1]
    print(
        f"{name}: {kept.sum()} points on the curve, {(~kept).sum()} background, "
        f"rank correlation with the true order {abs(rho):.4f}"
    )


report("data", ordering, t)

rows = jr.choice(jr.key(6), len(t), t.shape)
pos_r, vel_r = jax.tree.map(lambda a: a[rows], (pos, vel))
report("resample", pcf.order(pos_r, vel_r, orderer), t[rows])
```

The order is right for the data and for a resample of them. Check both on your own data
before you trust a band, because a bootstrap orders every resample again. Without the true
order, plot the points coloured by their place in the order.

Two things help on a curve that crosses itself.

- **More neighbours.** Near a crossing many of the nearest points lie on another strand,
  and in a resample many are repeats of one point. With the default `k=16` the links along
  the curve can break there, and the tree then goes round by another strand.
- **More points.** A resample leaves out about 37% of them, which widens the gaps along
  the curve. Once a gap costs as much as the step to the next strand, more neighbours do
  not help.

## Fit the track

The mixture turns distance from the track into a membership probability while the track is
fitted ([](../how-to/outliers.md)). The tight loops need a
decoder with Fourier features. The `partial` below leaves out the network's key. The
pipeline fills it in, so that each bootstrap refit starts from its own random weights.

```{code-cell} ipython3
decoder = partial(pcf.nn.FourierTrackNet, out_size=2)
trainer = pcf.nn.TrackTrainer(
    membership=pcf.nn.MixtureMembershipConfig(sigma_init=0.1, sigma_ceiling=(0.5, 0.1))
)
pipe = pcf.TrackPipeline(orderer, trainer, pcf.Plan(encoder=500))
state, info = pipe.fit(jr.key(1), pos, vel, decoder=decoder)
fitted = pipe.result(state, pos, vel)


true = curve(jnp.linspace(0.09, 6.2, 4000))


def distance(track, gamma):
    """Distance from the track to the true curve at each gamma."""
    x, y = track(gamma).values()
    return jnp.hypot(x[:, None] - true["x"], y[:, None] - true["y"]).min(axis=1)


gamma = jnp.linspace(*fitted.track_range, 400)
d = distance(fitted, gamma)
print(
    f"distance to the true curve: rms {jnp.sqrt(jnp.mean(d**2)):.1f} m, "
    f"largest {d.max():.1f} m"
)
```

## Refit it to resampled data

This is the slow cell, with 8 refits ([](../how-to/track-uncertainty.md)). Use more on
your own data.

```{code-cell} ipython3
ensemble = pcf.bootstrap(pipe, jr.key(2), pos, vel, n_samples=8, decoder=decoder)
r_boot = ensemble.band_radius(gamma)
print(f"median 68% band radius {jnp.nanmedian(r_boot):.1f} m")
```

## Model it in NumPyro

The second track is a Gaussian process, started from the first one
([](../how-to/numpyro.md)). The bends are tight, so its length scale is short, it has 50
basis functions, and the stream sums over 500 values of $\gamma$. `gp_track` holds what
every track shares. The model, the reference track and the band all use it, so that the
same parameters give the same track in all three.

```{code-cell} ipython3
frame = Frame.from_data(pos)
w = frame.stack(pos)
n_basis, length = 50, 0.1
gp_track = partial(
    HSGPTrack,
    length=jnp.full(2, length),
    frame=frame,
    gamma_range=fitted.track_range,
)


def model(w):
    alpha = numpyro.sample("alpha", dist.HalfNormal(1.0).expand([2]).to_event(1))
    beta = numpyro.sample("beta", dist.Normal().expand([2, n_basis]).to_event(2))
    width = numpyro.sample("width", dist.HalfNormal(20.0))
    f = numpyro.sample("f", dist.Beta(4.0, 1.0))
    track = gp_track(beta=beta, alpha=alpha).with_width(width)
    pnp.stream("curve", track, w, f=f, bg=pnp.uniform_background(w), n_grid=500)


beta = hsgp_start(
    w,
    fitted.gamma,
    fitted.membership_prob > 0.5,
    n_basis,
    length=length,
    gamma_range=fitted.track_range,
)
start = {
    "beta": beta,
    "alpha": jnp.ones(2),
    "width": jnp.array(10.0),
    "f": jnp.array(0.9),
}
guide = AutoMultivariateNormal(
    model, init_loc_fn=init_to_value(values=start), init_scale=0.01
)
svi = SVI(model, guide, numpyro.optim.ClippedAdam(5e-3), Trace_ELBO())
result = svi.run(jr.key(3), 2000, w, progress_bar=False)
loss = result.losses
print(f"loss: {loss[1400:1700].mean():.1f}, then {loss[-300:].mean():.1f}")
```

```{code-cell} ipython3
def make_track(draw):
    return gp_track(beta=draw["beta"], alpha=draw["alpha"])


draws = guide.sample_posterior(jr.key(4), result.params, sample_shape=(200,))
reference = make_track(guide.median(result.params))
posterior = pcf.TrackEnsemble.from_draws(make_track, draws, reference=reference)
r_post = posterior.band_radius(gamma)

sites = Predictive(model, posterior_samples=draws)(jr.key(5), w)
p_member = sites["curve/p_member"].mean(axis=0)
print(
    f"width {draws['width'].mean():.2f} +- {draws['width'].std():.2f} m, true {WIDTH}"
)
print(
    f"f {draws['f'].mean():.3f} +- {draws['f'].std():.3f}, true {N / (N + N_FIELD):.3f}"
)
```

## Compare them with the truth

```{code-cell} ipython3
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
points = ax.scatter(pos["x"], pos["y"], s=3, c=p_member, cmap="coolwarm_r")
fig.colorbar(points, ax=ax, label="membership probability")
ax.plot(true["x"], true["y"], "k--", lw=0.8, label="true curve")
for name, track, band_radius, color in (
    ("bootstrap", ensemble.reference, r_boot, "C0"),
    ("posterior", reference, r_post, "C1"),
):
    x, y = track(gamma).values()
    d = distance(track, gamma)
    ax.plot(x, y, c=color, lw=1, label=name)
    bx.plot(gamma, band_radius, c=color, label=f"{name}: 68% band radius")
    bx.plot(gamma, d, c=color, ls=":", label=f"{name}: distance to the truth")
    print(
        f"{name}: median band radius {jnp.nanmedian(band_radius):.1f} m, "
        f"rms distance {jnp.sqrt(jnp.mean(d**2)):.1f} m"
    )
ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]")
ax.legend(loc="lower right", fontsize="small")
bx.set(xlabel=r"$\gamma$", ylabel="[m]", yscale="log")
bx.legend(fontsize="small");
```

Both tracks follow all five loops, and neither jumps to the wrong strand at a crossing.
The pipeline's track wavers about the curve, by up to about a width and a half. The
Gaussian process stays within about a width.

The posterior's band is narrower than the bootstrap's by a factor of three to four. Each band
is the scatter of its own estimate about its own track, and the pipeline's track is also
further from the truth, by a factor of two to three. A narrow band is not better by itself. On the
right panel the dotted lines rise above the solid ones in places for both methods. A band
does not include the bias of its own method ([](../explanation/track-uncertainty.md)).

## Which points belong

```{code-cell} ipython3
for name, prob in (("pipeline", fitted.membership_prob), ("NumPyro", p_member)):
    print(
        f"{name}: kept {int((prob[on_curve] > 0.5).sum())} of {N}, "
        f"rejected {int((prob[~on_curve] <= 0.5).sum())} of {N_FIELD}"
    )
```

Nearly every point on the curve is kept. The background points that the NumPyro model
keeps as well lie on or near it, within about three widths. About a third of the area is
within 2.5 widths of the curve, and a uniform background puts about a third of its points
there. The pipeline keeps about as many, but more than half of them lie further out, up to
about eight widths from the curve. [](../how-to/outliers.md) describes the pipeline's version
of this model.
