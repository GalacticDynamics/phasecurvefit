---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Fill gaps and fit a track with the autoencoder

This guide shows how to give every sample a value of $\gamma$, including samples an
orderer left out, and fit a smooth mean track through them.
[](../explanation/autoencoder.md) explains how the network is trained.

## With a pipeline

A {class}`~phasecurvefit.TrackPipeline` orders the samples, builds an autoencoder,
and trains it. `fit` runs the whole fit and returns its state and a record of the
losses, and `result` reads the fitted track from the state:

```{code-cell} python
import jax.numpy as jnp
import jax.random as jr

import phasecurvefit as pcf

pos = {"x": jnp.linspace(0, 5, 50), "y": jnp.sin(jnp.linspace(0, jnp.pi, 50))}
vel = {"x": jnp.ones(50), "y": jnp.cos(jnp.linspace(0, jnp.pi, 50))}

pipe = pcf.TrackPipeline()
state, info = pipe.fit(jr.key(0), pos, vel)
ordering = pipe.project(state, pos, vel)
result = pipe.result(state, pos, vel)
losses = info.train.loss
```

`ordering` is the orderer's result, `result` the trained
{class}`~phasecurvefit.TrackResult`, and `losses` the training loss per
epoch. The state remembers how far each stage has run, so
`pipe.run(state, pos, vel, num_epochs={"joint": 100})` trains the joint phase for
100 more epochs. Pass the same data to every call on a state: `run` raises a
`ValueError` on other data.

By default the pipeline leaves out of the ordering the samples its outlier mixture
calls background, so the track does not bend out to interlopers at its ends
([](../explanation/autoencoder.md) explains how). Left-out samples have `-1` in
`ordering.indices`. The fitted `result.indices` lists the members (probability at or
above the threshold) in order of $\gamma$, padded with `-1` to one entry per sample.
To keep every sample in the ordering, pass the same orderer without the mixture,
which is what `pcf.order(pos, vel)` runs:

```{code-cell} python
mst = pcf.orderers.MSTOrderer(
    jump_cap=float("inf"),
    velocity_factor=30.0,
    orient_by_velocity=True,
    on_disconnected="connect",
    nan_policy="omit",
)
som = pcf.orderers.SOMOrderer(n_prototypes=15, nan_policy="omit")
pipe = pcf.TrackPipeline(orderer=mst | som)
state, info = pipe.fit(jr.key(0), pos, vel)
result = pipe.result(state, pos, vel)
```

## Step by step

Build the pieces yourself to train on an ordering you already have. A
{class}`~phasecurvefit.nn.TrackTrainer` holds the loss weights, and a
{class}`~phasecurvefit.Plan` holds the number of epochs of each phase. The trainer
accepts any orderer's result. `init` builds the autoencoder, `prepare` packs the data,
`run` trains, and `result` reads the fit:

```{code-cell} python
ordering = pcf.order(pos, vel)

trainer = pcf.nn.TrackTrainer()
plan = pcf.nn.Plan()  # 800 encoder, 100 decoder and 200 joint epochs
state = trainer.init(jr.key(0), pos, vel, ordering, plan=plan)
data = trainer.prepare(pos, vel, ordering)
state, info = trainer.run(state, data)
result = trainer.result(state, pos, vel, ordering)
losses = info.loss
```

`state.model` is the trained {class}`~phasecurvefit.nn.PathAutoencoder`. The state
remembers how many epochs each phase has run, so you can call `run` again with
`num_epochs={"joint": 100}` to train the joint phase for longer.

## Read the result

`result.gamma` holds $\gamma$ for every sample, and `result.membership_prob` the
encoder's membership probability. Calling the result with values of $\gamma$
evaluates the track. Draw it over `result.track_range`, which stops where the
samples thin out at each end:

```{code-cell} python
import matplotlib.pyplot as plt

track = result(jnp.linspace(*result.track_range, 200))

fig, ax = plt.subplots(figsize=(6, 3))
im = ax.scatter(pos["x"], pos["y"], c=result.gamma, s=15)
ax.plot(track["x"], track["y"], c="k", lw=1, label="track")
fig.colorbar(im, ax=ax, label=r"$\gamma$")
ax.legend();
```

Training runs in three phases with different objectives, so compare `losses` only
within a phase. The
[stream autoencoder tutorial](../tutorials/stream_autoencoder.md) shows how to
read the loss curve and check the final model.

With a {class}`~phasecurvefit.TrackPipeline` you can go on from here.
{func}`~phasecurvefit.bootstrap` puts a band on the track ([](track-uncertainty.md)), and
`pipe.track(state)` gives the track as a value for a model of your own
([](numpyro.md)).

## Change the training settings

The {class}`~phasecurvefit.Plan` sets the epochs of each phase, and the
{class}`~phasecurvefit.nn.TrackTrainer` sets the loss weights:

```{code-cell} python
plan = pcf.nn.Plan(
    encoder=800,  # encoder only
    decoder=100,  # decoder only
    joint=200,  # both networks together
)
trainer = pcf.nn.TrackTrainer(
    batch_size=100,
    lambda_prob=1.0,  # membership loss weight
    lambda_q=1.0,  # spatial reconstruction loss weight
    lambda_p=(0.1, 0.5),  # velocity alignment weight, ramped over phase 3
)
state = trainer.init(jr.key(0), pos, vel, ordering, plan=plan)
state, info = trainer.run(state, trainer.prepare(pos, vel, ordering))
result = trainer.result(state, pos, vel, ordering)
```

`pcf.TrackPipeline(trainer=trainer, plan=plan)` takes the same two objects.

- `lambda_p` is the `(start, stop)` of the velocity-alignment ramp in the joint
  phase. Larger values weight the velocity term more. On the mock stream of the
  [migration guide](../reference/migration/v0.4-to-v0.5.md), the ramps `(0.3, 1.5)`
  and `(1.0, 5.0)` also moved the track away from the samples. The defaults are `(0.1, 0.5)`.
- `Plan.encoder` defaults to 800. A few hundred gives a quicker, rougher fit.
- `batch_size`: larger batches are more stable but use more memory.

[](../reference/options.md) lists every setting with its default.

### Train on an image or a wide curve

When the samples spread wide across the track, as the pixels of an image do, freeze
the encoder in the joint phase and use large batches ([](../explanation/density-fields.md)
explains why):

```{code-cell} python
trainer = pcf.nn.TrackTrainer(freeze_encoder=True, batch_size=1000)
```

If the image is a mask, such as a segmentation map, also pass `track_ends="mask"` when
you read the result, so the track ends where the curve inside the mask ends, rather
than partway into the mask's rounded ends. `trainer.result` and `pipe.result` both take
it:

```python
result = trainer.result(state, pos, vel, ordering, track_ends="mask")
```

## Track the velocity as well

The default decoder returns a position for each $\gamma$. A phase-space decoder returns
a velocity too, so `result.phase_space` gives the track in position and velocity, and
`result.misalignment` gives the angle between the track's velocity and its tangent.
The position-only decoder stays the default, and code that does not ask for a
phase-space decoder runs as before. For a worked example, see the
[phase-space track tutorial](../tutorials/phase_space_track.md).

A {class}`~phasecurvefit.nn.PhaseSpaceTrackNet` joins two track networks, one for the
position and one for the velocity, and takes an optional coupling that ties the
velocity direction to the tangent of the position track. This example uses the
{class}`~phasecurvefit.nn.LearnedTangentCoupling`. It trains for a few epochs only, so
the fitted strength has not moved far from its starting value:

```{code-cell} python
def make_decoder(key):
    kq, kv, kc = jr.split(key, 3)
    return pcf.nn.PhaseSpaceTrackNet(
        q=pcf.nn.TrackNet(out_size=2, key=kq),
        v=pcf.nn.TrackNet(out_size=2, key=kv),
        coupling=pcf.nn.LearnedTangentCoupling(key=kc),
    )


trainer = pcf.nn.TrackTrainer(
    lambda_q=100.0,  # see the note on weights below
    lambda_v=100.0,
)
plan = pcf.nn.Plan(encoder=100, decoder=50, joint=100)
state = trainer.init(jr.key(1), pos, vel, ordering, plan=plan, decoder=make_decoder)
state, info = trainer.run(state, trainer.prepare(pos, vel, ordering))
result = trainer.result(state, pos, vel, ordering)

gamma = jnp.linspace(*result.track_range, 5)
track_pos, track_vel = result.phase_space(gamma)
theta = result.misalignment(gamma)  # radians, in [0, pi]
kappa = result.coupling_kappa(gamma)  # fitted strength along the track
```

`decoder=` takes the decoder itself or, as here, a function that is called as
`make_decoder(key=...)` and returns a decoder, which gives fresh weights for each key.

`track_pos` and `track_vel` are dicts of components in physical units, with the keys of
the data you trained on. `track_pos` equals `result(gamma)`.

The velocity components must be Cartesian, and all the position components must share
one unit. They must follow the position components in
order, so the first velocity component is the rate of change of the first position
component. When the velocity keys are the position keys, or the position keys with a
leading `v`, in a different order, training and `result.misalignment` raise an error.
The coupling works for two or three components.

### Share one network between the position and the velocity

{class}`~phasecurvefit.nn.SharedPhaseSpaceTrackNet` replaces the two networks with one
trunk and two linear heads, one for the position and one for the velocity. The heads
share what the trunk learns about the track's shape. With two or more hidden layers the
decoder has about half the parameters of two networks of the same width and depth. It takes the same `coupling` and `v_width`
options:

```{code-cell} python
decoder = pcf.nn.SharedPhaseSpaceTrackNet(2, width_size=32, depth=2, key=jr.key(0))
```

Use it when the position and the velocity curves have the same structure, for example
when both bend at the same place along the track. Keep two networks when they do not,
since a feature that serves one head also moves the other.

### Choose a coupling

| Coupling | Build it with | Pick it when |
|---|---|---|
| none | `PhaseSpaceTrackNet(q, v)` | you want the velocity track and no assumption about how it relates to the position track |
| fixed | `coupling=SoftTangentCoupling(kappa)` | the velocity should follow the track about equally everywhere, and you know how closely |
| learned | `coupling=LearnedTangentCoupling(key=key)` | you want to see where along the track the velocity follows the track and where it does not |

Without a coupling, `result.coupling_kappa` raises, and `result.misalignment` still
works. An autoencoder with an `EncoderExternalDecoder` decodes a velocity with
`decode_phase_space`, and a `RunningMeanDecoder` has `phase_space`. Neither has a
coupling or a `misalignment`.
[](../explanation/autoencoder.md) explains the three couplings.

### Set the loss weights

In a phase-space fit the phase 3 loss is `lambda_q * L_q + lambda_v * L_v +
ramp * L_couple`, plus the membership term. The position term is `lambda_q * L_q`
(with `membership=`, it is the mixture likelihood and `lambda_q` does not apply).
`lambda_p` and the tangent term it weights are not used, and
`MixtureMembershipConfig.lambda_velocity` does not switch the velocity and coupling
terms on or off. `lambda_v` is the weight of the velocity
error, and it is ignored by position-only decoders.

With `membership=` the velocity can also enter the mixture itself. Set
`MixtureMembershipConfig(velocity_membership=True)` and the foreground density gets a
Gaussian factor in the velocity about the track velocity (width from the decoder's
`v_width`, or `1 / sqrt(2 * lambda_v)` without one, plus any velocity error in
quadrature), while the background gets a flat density over the velocity extent. A star
that sits on the track but moves against it is then background, which a position-only
mixture cannot tell. The velocity term is then part of the mixture likelihood and is not
added again. A velocity error spreads the background as well, so a velocity component
that was hardly measured, such as a missing radial velocity with a very large error,
drops out of the likelihood, and the star's position and other components decide it. The
encoder does not see the errors. It still reads the value you put in for the missing
component when it predicts `gamma` and the prior membership, so score stars with the same
placeholder value you trained with. Every velocity component must vary over the data.
`velocity_background_density` overrides the flat density.

To score stars the same way, pass `velocity=True` to `posterior_membership`, with the
values you trained with: `lambda_v` if the decoder has no `v_width`, and the normalized
`position_errors` and `velocity_errors` if you gave any. Also pass `background_density`
and `velocity_background_density` if you set them, changed `background_inflate`, gave
some tracers weight 0 or score other data than you trained on. When the ordering
carries the weights, the training takes both from the tracers of positive weight only.
After a `TrackTrainer` run, with
`params = trainer.params(state)`, the training values are `jnp.exp(params.log_bg_density)`
and `jnp.exp(params.log_bg_velocity)`.

The coupling term is a log prior, in nats. `lambda_q` and `lambda_v` weight mean squared
errors in normalized coordinates, so the three terms share a scale only if you set the
two weights as inverse variances, `lambda_q = lambda_v = 1 / (2 sigma**2)`, with
`sigma` the expected scatter of the samples about the track in normalized units. A
`sigma` of 0.07 gives about 100, the value used above and in the validation tests. With
the default weight of 1 the coupling can outweigh the data. A fixed coupling then bends
the position track to hide a real misalignment, and a learned strength rises
everywhere. `TrackTrainer.init` warns when a decoder has a coupling and both weights
are left at 1. To fit the velocity width instead of choosing it, give the decoder a
`VelocityWidthNet`:

```{code-cell} python
kq, kv, kw = jr.split(jr.key(0), 3)
decoder = pcf.nn.PhaseSpaceTrackNet(
    q=pcf.nn.TrackNet(out_size=2, key=kq),
    v=pcf.nn.TrackNet(out_size=2, key=kv),
    v_width=pcf.nn.VelocityWidthNet(2, key=kw),
)
```

The velocity term becomes the Gaussian negative log likelihood with a width
$\sigma_v(\gamma)$ for each component. Phase 3 then does not use `lambda_v`, so of its
two weights only `lambda_q` needs setting. `TrackTrainer.init` warns if you leave it at 1,
unless you use `membership=`, where it does not apply. Phase 2 still uses `lambda_v`.
After training, `result.velocity_width(gamma)` returns the fitted widths in physical
units.

The learned strength also needs a long phase 3 to show contrast along the track. The
validation stream has a stretch where the velocity is tilted off the track. There the
strength stayed near its starting value, `kappa_init` (10 by default), and over the
aligned stretches it rose. [](../explanation/autoencoder.md) gives the contrast measured
for three training lengths. A few epochs, as in the example above, leave the strength
within a factor of two of its starting value everywhere.

### Weight by the velocity errors

If you know each tracer's velocity error, pass it as `velocity_errors`, a dict with the
velocity keys holding the 1σ error of each tracer in the units of the velocities (for
Quantities, any unit that converts to them). `lambda_v` stands for an intrinsic
velocity width, $\sigma_v^2 = 1 / (2 \lambda_v)$, and the errors add to it in
quadrature: each squared velocity residual is divided by $1 + 2 \lambda_v e^2$, with
$e$ in normalized units. So a zero error changes nothing, and a poorly measured
velocity pulls less on the velocity track, with or without `membership=`. They combine
with `position_errors`. If the decoder has a `VelocityWidthNet`, the errors add to its
fitted width instead of the one `lambda_v` stands for. `pcf.order` takes `velocity_errors` too and puts them on its
result, so {meth}`~phasecurvefit.nn.TrackTrainer.prepare` finds them there, or you
can pass them to `prepare` yourself. A decoder without a velocity raises an error if
given them.

```{code-cell} python
vel_err = {k: jnp.full_like(v, 0.1) for k, v in vel.items()}
ordering_err = pcf.order(pos, vel, velocity_errors=vel_err)
state_err = trainer.init(
    jr.key(1), pos, vel, ordering_err, plan=plan, decoder=make_decoder
)
state_err, _ = trainer.run(state_err, trainer.prepare(pos, vel, ordering_err))
result_err = trainer.result(state_err, pos, vel, ordering_err)
```

## Use a faster, training-free track

If speed matters more than accuracy, for example inside a likelihood evaluated at
every step of an MCMC, a {class}`~phasecurvefit.nn.RunningMeanDecoder` can replace
the trained decoder. The
[stream running-mean tutorial](../tutorials/stream_runningmean.md) shows how, and
when it is accurate enough.

To reject interlopers while training, see [](outliers.md).
