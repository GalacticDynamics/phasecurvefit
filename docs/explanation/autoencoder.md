# The autoencoder

An ordering is not yet a smooth track, and it may be incomplete. The local-flow walk
follows a single thread through the data, so it leaves out samples off to the side of
its path and everything beyond a gap larger than `max_dist`. On the simulated stream
in the [stream autoencoder tutorial](../tutorials/stream_autoencoder.md), the walk
orders 248 of 8000 stars. An outlier-rejecting chain also leaves samples out on
purpose. And any orderer gives only an order, not a curve you can evaluate. The
autoencoder, from Appendix A.2 of Nibauer et al. (2022), fills both gaps.
[](../how-to/autoencoder.md) shows how to train it.

## Two networks

- The **encoder** maps a sample's phase-space coordinates to an ordering coordinate
  and a membership probability, $(x, v) \rightarrow (\gamma, p)$. It learns from the
  ordered samples and generalizes to the ones the orderer skipped.
- The **decoder** maps $\gamma$ back to a position, $\gamma \rightarrow x$. It is the
  smooth mean track $x(\gamma)$, which you can evaluate at any $\gamma$.

## Training

1. The orderer assigns $\gamma$ over its `gamma_range` ($[-1, 1]$ for the default
   pipeline) to the samples it ordered.
2. In the first training phase, the encoder learns to predict $\gamma$ from
   phase-space coordinates, and a membership probability $p$ that separates the
   track from a background.
3. In the second, with the encoder frozen, the decoder is fitted to a running mean of
   the ordered member samples' positions, as a warm start for the track.
4. In the third, both networks train together on reconstructing positions plus
   aligning the track with the velocities. The alignment weight ramps linearly from
   `lambda_p[0]` to `lambda_p[1]` over this phase, which keeps the track's direction
   consistent with the samples' motion.
   The two directions are compared as physical vectors: the loss undoes the
   standardization first, because centering and rescaling each velocity component
   would otherwise change their directions. The comparison ignores the sign of the velocity, so
   it does not matter which way $\gamma$ runs along the track. The ordering
   parameter is held fixed in this term, so it moves the decoder and leaves the
   encoder alone.

Each phase optimizes a different objective, so the training losses can be compared
only within a phase, and the returned model holds the final epoch's weights.

## Tracking the velocity as well

The decoder above returns a position. A
{class}`~phasecurvefit.nn.PhaseSpaceTrackNet` returns a velocity too, as a second
network $v(\gamma)$ beside the position network $q(\gamma)$. The velocity is fitted to
the data, not computed as the tangent of $q$, so the track can have a velocity that
differs from its own tangent. [](../how-to/autoencoder.md) shows how to use it. The
position-only decoder remains the default.

### Three couplings, one family

The two networks share $\gamma$, and an optional coupling ties them together further.
A coupling is a prior on the angle $\theta(\gamma)$ between the unit velocity
$\hat v$ and the unit tangent $\hat t = \mathrm{unit}(\mathrm{d}q/\mathrm{d}\gamma)$.
The prior is a von Mises-Fisher density centred on alignment, on the circle for two
components and on the sphere for three. Its negative log, per sample, is

$$
\kappa\,(1 - \cos\theta) + \log Z_D(\kappa),
$$

where $Z_D$ normalizes the density. The three couplings differ in how $\kappa$ is
chosen.

- With no coupling the prior is flat, which is the limit $\kappa \to 0$.
- A {class}`~phasecurvefit.nn.SoftTangentCoupling` holds $\kappa$ at a constant you
  set.
- A {class}`~phasecurvefit.nn.LearnedTangentCoupling` fits $\kappa(\gamma)$ along the
  track.

The normalizer $\log Z_D$ is what makes a fitted $\kappa$ well posed. Without it the
loss would pick whichever $\kappa$ lowered it, whatever the data said.

### Angles are measured in physical directions

The networks work in standardized coordinates, where each component is centred and
scaled by its own standard deviation. An angle between two vectors in that space is not
the angle between the same vectors in physical space, because each axis is stretched
differently. The coupling therefore maps $\mathrm{d}q/\mathrm{d}\gamma$ and $v$ back
through the normalizer's affine map before it takes directions. This is why the
components must be Cartesian and share one unit, with each velocity component matching
the position component it moves. The coupling supports two or three components, the cases in which
$Z_D$ has a closed form: in terms of the Bessel function $I_0$ for $D = 2$, and of
exponentials for $D = 3$. The map is read off the normalizer once before training, so
only affine normalizers work, which includes the one the library provides.

During training the coupling sees $\gamma$ with its gradient stopped. It moves the two
decoder networks, and it does not move the encoder, so the encoder cannot slide samples
along the track to where the velocity and the tangent happen to agree.

Unlike the q-only alignment term, the coupling is sensitive to the sign of the velocity.
It is centred on $\cos\theta = 1$, so it needs $\gamma$ to run along the velocity. On
a track ordered the other way, the decoded velocity ends up antiparallel to the tangent,
$\theta$ is near $\pi$, and a learned $\kappa$ falls to its floor, which switches the
coupling off. Orient the ordering by the velocity first (for example
`SOMOrderer(orient_by_velocity=True)`), or check `misalignment`: values near $\pi$ mean
$\gamma$ runs against the velocity.

### Partial pooling

The learned $\kappa(\gamma)$ comes from a small network, with a hidden layer of 8 units
by default, mapped into $[\kappa_{\min}, \kappa_{\max}]$, and it is kept small on
purpose: if $\kappa(\gamma)$ could vary as freely as $\theta(\gamma)$, the best
$\kappa$ at each $\gamma$ would only report $|\theta|$ there and tell you nothing. A
smooth, low-capacity profile pools information across neighbouring $\gamma$. It comes out
loose where the data want misalignment, relative to the rest of the track, and tight
where they do not. The scatter of samples about the track velocity is a separate
quantity, which a fitted velocity dispersion $\sigma_v(\gamma)$ measures (see below).

### Why $\kappa$ has a ceiling and a warm-up

A free $\kappa$ has a degenerate maximum. The networks can set $\theta = 0$ everywhere
while $\kappa$ grows without bound, and $-\log p$ then tends to minus infinity. The
membership width has the same problem, and `sigma_min` guards it. The learned coupling
caps $\kappa$ at $\kappa_{\max} = 1/\sigma_{\theta,\min}^2$, with
$\sigma_{\theta,\min}$ of 0.0175 radians (about one degree) by default. The coupling
is also ramped in from zero over the first `warmup_frac` of the joint phase, as the
mixture membership is, so the position and velocity networks fit the data before the
prior pulls on them.

### Loss weights

In the joint phase of a phase-space fit the loss is
$\lambda_q L_q + \lambda_v L_v + s\,L_\mathrm{couple}$ plus the membership term, with
$s$ the warm-up ramp. The position term is $\lambda_q L_q$ (with `membership=`, the
position term is the mixture likelihood, and `lambda_q` does not apply). The `lambda_p` alignment
term is not used for phase-space decoders, since the coupling replaces it. Nor does
`MixtureMembershipConfig.lambda_velocity` switch the velocity and coupling terms on or
off.

By default the mixture is over positions only, and the velocity residual is a term
weighted by each star's responsibility. With `velocity_membership=True` the mixture is
over phase space: the foreground density multiplies the position Gaussian by a velocity
Gaussian about $v(\gamma)$ with variance $\sigma_v^2 + e^2$, and the background is flat
in the velocity as well as the position. A velocity error spreads the flat background
too: on each axis its width goes from $L$, the extent of the velocities on that axis, to
$\sqrt{L^2 + 2\pi e^2}$. A velocity component that was hardly measured then drops
out of the likelihood ratio, while the others still count. The encoder does not see the
errors, so the value given for that component still enters $\gamma$ and the prior
membership. The responsibility of a star
falls when its velocity disagrees with the track's, even if its position agrees, and the
velocity residual enters through the likelihood rather than as a separate term.

The coupling term is a log prior in nats. $\lambda_q$ and $\lambda_v$ weight mean
squared errors in normalized coordinates. The three terms share a scale only if the two
weights are inverse variances, $\lambda_q = \lambda_v \approx 1/(2\sigma^2)$, with
$\sigma$ the expected scatter of the samples about the track in normalized units. A
$\sigma$ of 0.07 gives about 100, which is what the validation tests use. With the
default weight of 1 the coupling can outweigh the data. A fixed coupling then bends the
position track to hide a real misalignment, and a learned strength rises everywhere.
Training warns when a decoder has a coupling and both weights are left at 1.
With a `VelocityWidthNet`, described next, it warns whenever `lambda_q` is left at 1,
unless mixture membership is on.

Giving the decoder a `VelocityWidthNet` replaces the constant $\lambda_v$ with a fitted
velocity dispersion $\sigma_v(\gamma)$, one width per velocity component. The velocity
term then becomes the Gaussian negative log likelihood of each sample's velocity, in
nats like the coupling term, with variance $\sigma_v(\gamma)^2 + e^2$ for a
measurement error $e$. The width falls where the samples follow the track velocity
closely and rises where they scatter, and the data set it, so `lambda_v` no longer
applies in the joint phase and only `lambda_q` is left to choose there. The width has a floor `sigma_min` but no
ceiling. `result.velocity_width(gamma)` gives it in physical units.

The learned strength also needs a long joint phase to show contrast. The validation
stream has a stretch where the velocity is tilted off the track. Over that stretch
$\kappa$ stayed near its starting value, `kappa_init` (10 by default), and over the
aligned stretches it rose, so it ends loose over the misaligned stretch relative to the
rest. The ratio of the mean $\kappa$ off the tilted stretch to the mean $\kappa$ on it
was about 1.07 after 300 epochs with a batch size of 100, about 15 after 1000 epochs
with the same batch size, and about 84 after 1000 epochs with a batch size of 32. Those
are the measurements recorded in `tests/integration/test_phase_space_recovery.py`, which
runs the last of the three.

## A faster alternative

A running-mean decoder, {class}`~phasecurvefit.nn.RunningMeanDecoder`, can replace
the trained decoder. It averages the positions of member samples within a window in
$\gamma$, needs no training, and is fast enough to evaluate inside a likelihood at
every step of an MCMC. It cuts inside tight bends, by an amount set by the window size
([epitrochoid running-mean tutorial](../tutorials/epitrochoid_runningmean.md)).

## Membership

The encoder's membership probability is trained as a classifier against random
points, and on its own it cannot reject interlopers that the orderer threaded into the
ordering. [](outliers.md) explains why, and the mixture model that fixes it.

## Interlopers at the tips

The default pipeline orders every sample it is given, interlopers included. An
interloper beyond the end of a track lands at the end of the ordering, so the encoder
learns to map it to the most extreme $\gamma$, and the decoder bends the end of the
track out to reach it. On a gapped stream of width 0.2 with 4% interlopers (the
reproducer in issue #224, measured with v0.4), the two interlopers ordered last got
$\gamma$ of 0.92 and 0.94, while no member went past 0.65, and the track ran 5.3 off
the true curve.

Two things guard against this.

- `track_range` does not count scattered samples as the end of the track. Each end
  needs the few bins of line density just inside it to be non-empty. A track that
  bends out to a handful of interlopers passes them one at a time, with empty bins
  in between, and that stretch is cut. This applies to every trained result.
- {class}`~phasecurvefit.TrackPipeline` can order with the SOM's outlier mixture,
  `outlier_mixture=SOMMixture()` ([](som.md)). A sample the mixture calls background
  is left out of the ordering, so the encoder learns it as a non-member and the track
  has no reason to reach for it. On the gapped stream this left out 13 of the 16
  interlopers and none of the 404 members (measured with v0.4). It is on by default. Samples that fill
  their own bounding box, as a mask or an image does, look like background to it,
  but a fit that calls most samples background keeps them all, so on a filled mask
  it leaves out none of the 1071 pixels (also measured with v0.4).

The table gives the largest distance from the track over `track_range` to the true
curve, for two training seeds, with the default training settings of v0.4
([](../reference/migration/v0.4-to-v0.5.md)), with and without `outlier_mixture`. The last three rows are
one sine-shaped stream of 420 samples with 4% interlopers, at three widths.

| stream | without the outlier mixture | with it (default) | interlopers left out |
|---|---|---|---|
| near-closed loop, no interlopers | 0.35, 0.40 | 0.33, 0.39 | - |
| gapped, width 0.2 | 0.60, 0.53 | 0.17, 0.26 | 13 of 16 |
| width 0.3 | 0.64, 0.60 | 0.14, 0.14 | 11 of 16 |
| width 1.0 | 1.11, 1.51 | 2.39, 1.76 | 4 of 16 |

With the mixture, in the v0.4 runs of the table, every sample of the loop stayed in the
ordering, and so did every member of the sine streams except one on the widest. On the widest stream the
interlopers sit among the members, the mixture left out only 4, and the track strayed
further than without it.

The mixture model of [](outliers.md) also removes the hook, but it is not on by
default. On the clean loop it rejected between a quarter and three fifths of the
genuine members on three of six seeds (issue #257, measured with v0.4).

## References

Nibauer, J., Belokurov, V., Cranmer, M., Goodman, J., & Ho, S. (2022). "Charting
Galactic Accelerations with Stellar Streams and Machine Learning." ApJ 940, 22.
[arXiv:2205.11767](https://arxiv.org/abs/2205.11767).
