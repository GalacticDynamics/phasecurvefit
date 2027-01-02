---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Reject outliers with the mixture model

This guide shows how to train the autoencoder with a foreground-plus-background mixture
model, and read a calibrated membership probability for each sample.
[](../explanation/outliers.md) explains why the default membership cannot reject
outliers and how the mixture model fixes it. The
[outlier-rejection tutorial](../tutorials/outlier_rejection.md) runs it end to end
on a mock stream with injected interlopers.

## Turn it on

Membership modelling is opt-in: with `membership=None`, the default, training keeps
the three-phase classifier loss, whose velocity term changed in v0.5 ([](../reference/migration/v0.4-to-v0.5.md)).
Pass a {class}`~phasecurvefit.nn.MixtureMembershipConfig` to the
{class}`~phasecurvefit.nn.TrackTrainer`. Here the data are 200 points on an arc
with 10 interlopers scattered around it. The epoch counts are small to keep the
example fast; use the defaults, or more, on real data.

```{code-cell} python
import jax.numpy as jnp
import jax.random as jr
import phasecurvefit as pcf

ang = jnp.linspace(0.0, jnp.pi, 200)
k_bg, k_train = jr.split(jr.key(0))
bg = jr.uniform(k_bg, (2, 10), minval=-6.0, maxval=6.0)
pos = {
    "x": jnp.concat([5 * jnp.cos(ang), bg[0]]),
    "y": jnp.concat([5 * jnp.sin(ang), jnp.abs(bg[1])]),
}
vel = {
    "x": jnp.concat([-jnp.sin(ang), jnp.zeros(10)]),
    "y": jnp.concat([jnp.cos(ang), jnp.ones(10)]),
}

ordering = pcf.order(pos, vel)

membership = pcf.nn.MixtureMembershipConfig(
    sigma_init=0.1,  # your guess at the track width, in normalised units
    sigma_ceiling=(0.5, 0.1),  # shrink the width ceiling during training
    warmup_frac=0.3,  # fit the track before rejecting anything
)
trainer = pcf.nn.TrackTrainer(membership=membership)
plan = pcf.nn.Plan(encoder=100, decoder=50, joint=200)
state = trainer.init(k_train, pos, vel, ordering, plan=plan)
state, info = trainer.run(state, trainer.prepare(pos, vel, ordering))
result = trainer.result(state, pos, vel, ordering)
```

## Read the membership

Use {func}`~phasecurvefit.nn.posterior_membership` on the trained network,
`result.model`, not the encoder's raw probability. It takes the samples as one array
of positions and velocities in the normalised coordinates the network was trained
in:

```{code-cell} python
qn, pn = result.model.normalizer.transform(pos, vel)
ws = jnp.concat([qn, pn], axis=1)

q = pcf.nn.posterior_membership(result.model, ws)  # posterior, in [0, 1]
members = q > 0.5
print(q.shape)
```

The encoder's probability is only the prior: what it believes from a sample's
coordinates before seeing how far the sample landed from the track.
`posterior_membership` folds in that distance. Hogg, Bovy & Lang (2010) recommend
keeping the posterior as a weight rather than thresholding it.

If you gave `order` some samples of weight 0, pass the training's background density too, as
`background_density=jnp.exp(trainer.params(state).log_bg_density)`. The default takes
it from every row of `ws`, and the training left those samples out. Weights given only
to `TrackTrainer.prepare` don't change this density.

## Keep the two schedules

Both settings below close off a way the fit can fail. Keep them on.

- **`sigma_ceiling=(start, stop)`** caps the track width from above, with a ceiling
  that shrinks during training. Without it, outliers a few widths from the track are
  absorbed by widening the track instead of being rejected.
- **`warmup_frac`** fits the track first, with every sample held as a member, and
  only then lets the model reject samples. Without it, training can declare the
  whole dataset background and never recover.

With `membership` set, the encoder's $\gamma$ is also frozen during the joint phase,
because an encoder that keeps training can make the same collapse happen. Leave
`TrackTrainer.freeze_encoder` at its default ([](../explanation/outliers.md)
explains why).

## What to expect

These numbers are for v0.4 with its default settings: a `lambda_p` ramp of
`(1.0, 5.0)`, and a velocity term without a gradient
([](../reference/migration/v0.4-to-v0.5.md)).

On a synthetic arc of 400 members with width $\sigma = 0.15$, plus 30 outliers
displaced across the track, thresholding the posterior at 0.5 gave:

| outlier offset | caught (no warm-up) | members lost | caught (warm-up 0.3) | members lost |
| -------------: | ------------------: | -----------: | -------------------: | -----------: |
|           3 σ  |              0 / 30 |            0 |               0 / 30 |            0 |
|           5 σ  |              2 / 30 |            0 |              21 / 30 |            0 |
|          10 σ  |             30 / 30 |            0 |              30 / 30 |            0 |
|          20 σ  |             30 / 30 |          400 |              30 / 30 |            0 |

- With the warm-up, no genuine members were lost at any offset.
- Catching none at 3σ is correct: a sample 3σ from the track is consistent with
  membership, since the track has Gaussian tails.
- Without the warm-up, the 20σ case lost every member.

The fitted width came out at 0.150, against a true 0.15.

To reject outliers while ordering, before any training, use the MST's
`edge_clip_sigma` or the SOM's `outlier_mixture` ([](som.md)).

## Reject outliers in an image

For an image, order the pixels with their values as weights
([order a density field](choose-orderer.md#order-a-density-field)), then train with
the mixture and the two settings a wide curve needs ([](autoencoder.md)):

```{code-cell} python
trainer = pcf.nn.TrackTrainer(
    freeze_encoder=True,
    batch_size=1000,
    membership=pcf.nn.MixtureMembershipConfig(),
)
```

Pass the weighted ordering to `trainer.init` and `trainer.prepare` as above, and
`prepare` reads the weights from there. A positive weight sets how much a pixel counts in the fit, not whether it is a
member, so the faint pixels at the edges of the curve stay members
([](../explanation/density-fields.md) derives why).

On the density-field tutorial's image, with pixels of 0.1 and three bright blobs
added, ordered with `RidgeOrderer() | SOMOrderer(n_prototypes=30)` and trained with
these settings (also measured with v0.4), thresholding the posterior at 0.5 kept
every pixel on the curve. It
rejected every pixel of the two blobs 2.0 and 3.2 from the curve. The third blob's
centre is 0.59 from the curve, inside its half-width of 0.63 there, and the blob
stayed a member.

## Use a background of your own

The mixture here has a uniform background. If you can write down a better one, put the
stream into a NumPyro model, where {func}`~phasecurvefit.numpyro.stream` takes the
background as `bg=` and the prior membership probability as `f=` ([](numpyro.md)).
