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

# Fitting a Track in Phase Space

+++

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/phase_space_track.ipynb)

+++

The autoencoder in the [stream autoencoder tutorial](stream_autoencoder.md) fits
the track's *position* $q(\gamma)$ and uses the velocities only to keep the
track's direction consistent with the samples' motion. This tutorial fits the whole
phase-space track: a position curve $q(\gamma)$ and a velocity curve $v(\gamma)$,
at the same time.

That brings two things:

1. **A velocity curve.** The decoder returns $v(\gamma)$ as well as $q(\gamma)$, so
   you can read the mean velocity at any point along the track.
2. **A coupling between the two.** A one-dimensional path through phase space often
   has a velocity that follows the path, as a stream does along a near-circular
   orbit. A *coupling* is a prior on the angle between the velocity and the
   track's tangent. A *learned* coupling fits its own strength $\kappa(\gamma)$,
   so it tells you where along the path the velocity follows it and where it does
   not.

We use a synthetic track whose velocity is tilted off the path over its middle third,
so we know the right answer. Along the way we see why the loss weights matter, and
what happens at their defaults.

```{code-cell} ipython3
# On Colab, clone the repository, install the locked tutorial dependencies, and run
# from docs/tutorials. Elsewhere it does nothing: run from docs/tutorials with the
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
import warnings

import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np

import phasecurvefit as pcf
```

## Data: a track with a tilted velocity

The track is an arc that drifts across the plane, $q(t) = (\cos t + Ct,\ \sin t +
Ct)$, so every sample shares a large bulk velocity $(C, C)$. The velocity follows
the track except over the middle third, where it is rotated by 0.5 radians (about
29°). The speed varies along the track.

The bulk drift is deliberate. After standardizing each axis, the velocities point in
very different directions from the physical ones, so an angle measured in the
standardized coordinates would be wrong. The coupling measures angles in physical
directions, and this track checks that it does.

```{code-cell} ipython3
n = 150  # number of samples
drift = 2.0  # bulk drift of the track
tilt_max = 0.5  # tilt of the velocity over the middle third, in radians

t = np.linspace(0.0, 2.0, n)
q = np.stack([np.cos(t) + drift * t, np.sin(t) + drift * t], axis=1)

# The unit tangent of the track, and the tilt profile: smooth edges at t = 2/3, 4/3.
tangent = np.stack([-np.sin(t) + drift, np.cos(t) + drift], axis=1)
tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
tilt = tilt_max * 0.5 * (np.tanh((t - 2 / 3) / 0.05) - np.tanh((t - 4 / 3) / 0.05))

# Rotate the tangent by the tilt to get the velocity direction.
c, s = np.cos(tilt), np.sin(tilt)
direction = np.stack(
    [c * tangent[:, 0] - s * tangent[:, 1], s * tangent[:, 0] + c * tangent[:, 1]],
    axis=1,
)
speed = 1.5 + 0.5 * np.cos(1.5 * t)
v = speed[:, None] * direction

positions = {"x": jnp.asarray(q[:, 0]), "y": jnp.asarray(q[:, 1])}
velocities = {"x": jnp.asarray(v[:, 0]), "y": jnp.asarray(v[:, 1])}
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(q[:, 0], q[:, 1], "k.", ms=3)
every = 5
ax.quiver(
    q[::every, 0], q[::every, 1], v[::every, 0], v[::every, 1],
    tilt[::every], cmap="viridis", angles="xy", width=0.004,
)  # fmt: skip
ax.set(xlabel="x", ylabel="y", title="Samples and velocities, coloured by the tilt")
ax.set_aspect("equal")
plt.show()
```

## Set up the model

A phase-space fit needs a decoder that returns a velocity too:
`PhaseSpaceTrackNet`, which pairs a position network $q(\gamma)$ with a velocity
network $v(\gamma)$ and, optionally, a coupling. We use a
`LearnedTangentCoupling`, whose strength $\kappa(\gamma)$ is a small network, so
the fit finds where the velocity follows the track.

```{code-cell} ipython3
normalizer = pcf.nn.StandardScalerNormalizer(positions, velocities)
qs, ps = normalizer.transform(positions, velocities)
ws = jnp.concat([qs, ps], axis=1)  # the normalized (position, velocity) rows

key = jr.key(0)
k_q, k_v, k_model, k_coupling, k_train = jr.split(key, 5)[:5]


def make_model(coupling):
    decoder = pcf.nn.PhaseSpaceTrackNet(
        q=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=k_q),
        v=pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=k_v),
        coupling=coupling,
    )
    return pcf.nn.PathAutoencoder.make(
        normalizer, gamma_range=(0.0, 1.0), decoder=decoder, key=k_model
    )
```

## Choose the loss weights

In the last training phase the loss is $\lambda_q L_q + \lambda_v L_v + s\,L_{\rm
couple}$. $L_q$ and $L_v$ are mean squared errors in normalized units. The coupling
term is a log prior, measured in nats. The three only share a scale if
$\lambda_q$ and $\lambda_v$ are inverse variances, about $1/(2\sigma^2)$ for the
expected scatter $\sigma$ of the samples about the track in normalized units. This
track is noiseless, so we take $\sigma = 0.07$, which gives about 100.

The next section shows what happens at the default weights of 1. For now we use 100.

```{code-cell} ipython3
config = pcf.nn.TrainingConfig(
    n_epochs_encoder=100,
    n_epochs_decoder=100,
    n_epochs_both=1000,
    batch_size=32,
    lambda_q=100.0,
    lambda_v=100.0,
    show_pbar=False,
)

# The samples are already in order along the track, so we hand that ordering to
# the trainer. For real data an orderer produces it; see the other tutorials.
ordering = jnp.arange(n)

result, _, losses = pcf.nn.train_autoencoder(
    make_model(pcf.nn.LearnedTangentCoupling(key=k_coupling)),
    ws,
    ordering,
    config=config,
    key=k_train,
)
```

## Read the result

The result decodes a position and a velocity at any $\gamma$, and measures the
angle between the decoded velocity and the track tangent, `misalignment`, and the
fitted strength, `coupling_kappa`. We evaluate them at each sample's own $\gamma$.

```{code-cell} ipython3
lo, hi = result.gamma_range
gamma = jnp.clip(result.gamma, lo, hi)  # each sample's gamma, inside the valid range

track_q, track_v = result.phase_space(gamma)
theta = np.asarray(result.misalignment(gamma))
kappa = np.asarray(result.coupling_kappa(gamma))
```

The decoded track runs through the samples, and its velocity follows theirs:

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ax = axes[0]
ax.plot(q[:, 0], q[:, 1], "k.", ms=3, label="samples")
ax.plot(track_q["x"], track_q["y"], "C3-", lw=1.5, label="decoded track")
ax.set(xlabel="x", ylabel="y", title="Position track")
ax.legend()

ax = axes[1]
ax.plot(t, v[:, 0], "k.", ms=3, label=r"samples $v_x$")
ax.plot(t, v[:, 1], "k+", ms=3, label=r"samples $v_y$")
order = np.argsort(np.asarray(gamma))
ax.plot(t, np.asarray(track_v["x"])[order], "C0-", lw=1.5, label=r"decoded $v_x$")
ax.plot(t, np.asarray(track_v["y"])[order], "C1-", lw=1.5, label=r"decoded $v_y$")
ax.set(xlabel="t (position along the track)", ylabel="velocity", title="Velocity track")
ax.legend(fontsize=8)
plt.show()
```

### Where does the velocity depart from the track?

The misalignment recovers the tilt we put in, about 0.5 radians over the middle
third and near zero elsewhere. The fitted strength $\kappa(\gamma)$ is low where the
velocity is tilted and high where it follows the track, so it marks the stretch where
the path and the velocity disagree.

```{code-cell} ipython3
inside = np.abs(tilt) > 0.9 * tilt_max  # well inside the tilted third
outside = np.abs(tilt) < 0.01 * tilt_max  # well outside it

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(t, np.abs(tilt), "k-", label="true tilt")
axes[0].plot(t, theta, "C3.", ms=4, label="fitted misalignment")
axes[0].set(xlabel="t", ylabel="angle (rad)", title="Misalignment")
axes[0].legend()

axes[1].semilogy(t, kappa, "C2.", ms=4)
axes[1].axvspan(2 / 3, 4 / 3, color="0.9", zorder=0)
axes[1].set(xlabel="t", ylabel=r"$\kappa$", title="Learned coupling strength")
plt.show()

print(f"median misalignment inside the tilt:  {np.median(theta[inside]):.2f} rad")
print(f"median misalignment outside the tilt: {np.median(theta[outside]):.3f} rad")
print(f"mean kappa inside the tilt:  {kappa[inside].mean():8.1f}")
print(f"mean kappa outside the tilt: {kappa[outside].mean():8.1f}")
```

```{code-cell} ipython3
# The recovered tilt and strength match the truth within a wide margin.
assert abs(np.median(theta[inside]) - tilt_max) < 0.15  # noqa: S101
assert np.median(theta[outside]) < 0.05  # noqa: S101
assert kappa[outside].mean() > 10 * kappa[inside].mean()  # noqa: S101
```

The strength is learned with a small, smooth network, so it pools information across
neighbouring $\gamma$. Where it is loose, the data want misalignment, and the
coupling does not force the velocity onto the track.

## Why the weights matter

The loss weights decide whether the coupling listens to the data or overrides them.
At the default weights of 1, the coupling's log prior outweighs the squared-error
terms. It then bends the position track to hide the misalignment, and the fitted
strength rises everywhere. `train_autoencoder` warns about this when a decoder has a
coupling and both weights are 1.

```{code-cell} ipython3
default_config = pcf.nn.TrainingConfig(
    n_epochs_encoder=100,
    n_epochs_decoder=100,
    n_epochs_both=1000,
    batch_size=32,
    show_pbar=False,
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    bent, _, _ = pcf.nn.train_autoencoder(
        make_model(pcf.nn.LearnedTangentCoupling(key=k_coupling)),
        ws,
        ordering,
        config=default_config,
        key=k_train,
    )
print(f"{len(caught)} warning(s); the first starts:")
print(str(caught[0].message)[:110], "...")

gamma_b = jnp.clip(bent.gamma, *bent.gamma_range)
theta_b = np.asarray(bent.misalignment(gamma_b))
kappa_b = np.asarray(bent.coupling_kappa(gamma_b))
print(f"median misalignment inside the tilt: {np.median(theta_b[inside]):.2f} rad")
print(
    "mean kappa inside / outside:",
    f"{kappa_b[inside].mean():.0f} / {kappa_b[outside].mean():.0f}",
)
```

At the defaults the fitted misalignment inside the tilted third is near zero, even
though the data are tilted by 0.5 radians: the coupling bent the track instead of
reporting the tilt. The strength is just as high inside the tilt as outside, so it no
longer tells the two apart.

```{code-cell} ipython3
assert np.median(theta_b[inside]) < 0.5 * np.median(theta[inside])  # noqa: S101
```

## Which way does $\gamma$ run?

The coupling is centred on a velocity *parallel* to the tangent, so it is sensitive to
the sign of the velocity, unlike the position-only alignment term. It needs $\gamma$
to run along the velocity. Fed a track ordered the other way, the decoded velocity
ends up antiparallel to the tangent, `misalignment` sits near $\pi$, and a learned
$\kappa$ falls to its floor, which switches the coupling off.

If your ordering might run against the velocity, orient it first, for example with
`SOMOrderer(orient_by_velocity=True)`, and check `misalignment`: values near $\pi$
mean $\gamma$ runs against the velocity.

## Where next

- [](../how-to/autoencoder.md) lists the couplings and how to pick one, and how to
  read the result.
- [](../explanation/autoencoder.md) explains why the coupling is a prior, why angles
  are measured in physical directions, and what the weights mean.
- The [stream autoencoder tutorial](stream_autoencoder.md) shows how to produce the
  ordering for a real catalogue.
