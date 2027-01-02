# Track uncertainty

A fitted track comes from one draw of the data, and a different draw from the same
stream would give a slightly different track. This page explains where that
uncertainty comes from, why phasecurvefit estimates it with a bootstrap of the whole
pipeline, and how well the resulting bands are calibrated.
[](../how-to/track-uncertainty.md) shows how to compute them, and
[](../how-to/choose-uncertainty.md) helps you pick between a bootstrap and a posterior.

## Where the uncertainty enters

The track passes through four stages, and each adds its own uncertainty.

- The ordering. The MST and the SOM are discrete. A small change in the data can
  change which samples are linked, which are called background, and where the
  ordering starts and stops.
- Membership. A sample counted as a member pulls the track towards it, and a sample
  counted as background doesn't.
- The encoder's $\gamma$. Where a sample lands along the track decides which part of
  the track it pulls on.
- The decoder. Even with the ordering, membership and $\gamma$ fixed, the track is
  fitted to noisy positions.

In the pipeline the first three are discrete choices or come from networks trained on
them, so no likelihood connects them to the data. A posterior over the decoder's weights
alone holds them fixed. A model that sums over $\gamma$ and membership does not, and
[the section below](#a-posterior-from-your-own-model) compares it with the bootstrap.

## Methods considered

| method | cost | captures | measured here |
|---|---|---|---|
| bootstrap of the whole pipeline (Efron 1979) | one fit per member | all four stages | yes |
| deep ensemble, seeds only (Lakshminarayanan et al. 2017) | one fit per member | training randomness | yes |
| last-layer Laplace (Kristiadi et al. 2020; Daxberger et al. 2021) | about one fit | decoder, with $\gamma$ and features fixed | yes |
| last-layer HMC or NUTS (Hoffman & Gelman 2014; BlackJAX, Cabezas et al. 2024) | about one fit | the same as last-layer Laplace | no, see below |
| full-network HMC (Izmailov et al. 2021) | many fits | decoder | no |
| variational inference, Bayes by Backprop (Blundell et al. 2015) | a few fits | decoder | no |
| MC dropout (Gal & Ghahramani 2016) | one fit, retrained with dropout | decoder | no |
| SWAG (Maddox et al. 2019) | about one fit | decoder, near one optimum | no |
| Gaussian process on the residuals | about one fit | decoder, with $\gamma$ fixed | no |

Every method below the bootstrap in this table puts a posterior on the decoder only,
given one ordering, one membership and one set of $\gamma$. A posterior also needs a likelihood.
The default joint loss is a weighted sum of a squared distance and a velocity-alignment
term, with no noise model, so a Gaussian noise level has to be added for any of them.
The mixture model of [](outliers.md) supplies one, $\sigma(\gamma)$, but only when it
is turned on. With per-sample weights that are not counts, such as image intensities,
the weighted loss is a pseudo-likelihood and its curvature isn't an uncertainty
([](density-fields.md)).

The decoder's last layer is linear, so with a Gaussian likelihood and prior the
posterior over it is Gaussian, and the Laplace approximation is exact. HMC on the
last layer would sample the same distribution.
Full-network HMC, VI, MC dropout, SWAG and a GP on the residuals all
leave the ordering, membership and $\gamma$ fixed, and the v0.4 measurements
below show that the decoder alone carries only part of the variance.

## A posterior from your own model

You can also write the stream as a likelihood, with
{func}`phasecurvefit.numpyro.stream`, and sample the track's posterior
([](../how-to/numpyro.md)). The two answer different questions.

- The bootstrap refits every stage on resampled data, the ordering included. It needs no
  likelihood, no priors and no NumPyro.
- The posterior is conditional on the model you write: its priors, the shape of its
  width and its background. Its likelihood sums over each star's $\gamma$ and over
  whether the star is a member, so neither is held fixed. The ordering is not refitted.
  It chooses where the inference starts, and with
  {func}`~phasecurvefit.numpyro.bayes_module` it also set the trained weights that the
  priors are centred on.

Both give a {class}`~phasecurvefit.TrackEnsemble`, so the band is drawn and compared in
the same way. The measurements below are for the bootstrap.

## Measured calibration

The test data are a sine-shaped arc, $x = 10 s$, $y = 2 \sin(1.5 \pi s)$, with 400
samples, a Gaussian width of 0.2 across the track, and velocities along it. There
were 12 independent datasets and 20 members per ensemble, with the default
`TrainingConfig` of v0.4, whose `lambda_p` ramp was
`(1.0, 5.0)`. These numbers were measured with v0.4, which used a different default ramp
and whose velocity term had no gradient ([](../reference/migration/v0.4-to-v0.5.md)).
At 46 points along the true curve, the test compares each member's signed offset along
the true normal with 0. The true curve counts as covered when the offset 0 lay inside the central 68% or 95% of the members.

| method | 68% coverage | 95% coverage | 68% half-width | cost per member |
|---|---|---|---|---|
| bootstrap (v0.4 `bootstrap_track`) | 0.56 | 0.84 | 0.027 | 8.6 s |
| seed ensemble | 0.36 | 0.56 | 0.015 | 8.8 s |
| last-layer Laplace | 0.38 | 0.66 | 0.018 | 1.9 s on top of one fit |

The bootstrap row is `bootstrap_track` as it shipped in v0.4. In v0.5
{func}`~phasecurvefit.bootstrap` replaces it, and applies each member to all the data
instead of to its own resample, so the numbers may shift a little. The other two
rows were measured on an earlier version of the pipeline, before the fit used a
{class}`~phasecurvefit.som.SOMMixture` by default. On that version a bootstrap built from weights instead of rows covered 0.59
and 0.85, so the comparison between methods holds.

The error of a single fit was 0.038 rms. The tube about the reference fit that
{meth}`~phasecurvefit.TrackEnsemble.band_radius` returns covered the truth 0.58 and 0.88 of
the time, with a median 68% band radius of 0.032.

Training randomness alone gives about 30% of the bootstrap's variance, and the
last-layer posterior about the same. Most of the variance comes from the data and the
stages that depend on it, so a method that fixes those stages gives bands that are
too narrow.

## What the bootstrap misses

The numbers in this section were measured with v0.4, like those above. The bootstrap gets the variance right. Its spread at each point averaged 0.028, and
the scatter of a single fit across the 12 datasets averaged 0.030. The coverage falls
short because of bias. The fit's mean offset from the true curve had an rms of 0.022,
close to the spread, and it was largest where the track bends, 0.047 at $s = 0.83$,
and at the far tip, 0.074 at $s = 0.95$. The 68% coverage dropped to 0.25–0.33 at those
points. A track fitted to a resample is smoothed in the same way as the reference, so
the bootstrap cannot see this bias. Treat the band as a lower limit on the
uncertainty where the track curves sharply.

On the earlier pipeline, with 4% interlopers spread over the field, the bands were
wider (68% half-width 0.048) and covered 0.77 and 0.97 of the time, because which
interlopers are drawn and clipped changes from member to member. That run changed two
things at once, so it doesn't separate the two effects.

## Measurement errors

The default joint loss has no noise model, so by itself every tracer counts as equally
well measured. `position_errors` gives each tracer a 1σ error per axis, and the fit
uses it in one of two ways.

With the mixture model of [](outliers.md), each axis has variance
$\sigma^2(\gamma) + \sigma_{\mathrm{obs},n,d}^2$, the foreground's width plus that
tracer's own error. The fitted $\sigma(\gamma)$ is then the width left once the errors are
accounted for. It is one width shared by every axis, so it estimates the intrinsic
width of the track only when the axes along the track are not much more precisely
measured than the ones across it. A tracer with a large error is neither pulled hard onto the track nor
called background for lying off it. This is a likelihood, so the errors are absolute.

Without the mixture there is no width to separate from the error, so each position
residual is divided by its error. Two parallel lines measured to 0.1 and 0.4 give a
track at $0.4^{-2} / (0.1^{-2} + 0.4^{-2})$ of the way across, close to the more
precise line. The weights are rescaled to a mean of 1, so the loss keeps its scale,
and the result is a relative weighting and not a likelihood. Very unequal errors
dominate it: one tracer with a tiny error gets nearly all the weight. The errors are
scaled by each axis's spread, so a uniform error still weights the axes differently
when their spreads differ.

The errors enter only the final, joint phase of training. The MST and SOM orderers
accept them, check them and carry them on the result, but do not use them yet.
The errors are taken as independent and Gaussian on each
axis. A correlated error would need a covariance for each tracer.

### Velocity errors

A phase-space fit (see [](autoencoder.md)) also takes `velocity_errors`, a 1σ error
per axis for each tracer's velocity. The velocity weight `lambda_v` stands for an
intrinsic velocity width: the term $\lambda_v \lVert\Delta v\rVert^2$ is a Gaussian
with variance $\sigma_v^2 = 1 / (2 \lambda_v)$ on each component. A measurement error
adds to that variance, $\sigma_v^2 + e^2$, so each squared residual is divided by
$1 + 2 \lambda_v e^2$, in normalized units. A zero error leaves the loss as it was, an
error well below $\sigma_v$ changes little, and an error well above it drops the
tracer's velocity from the fit. It works the same with and without the mixture model.
With `velocity_membership=True` the velocity also enters the membership, and it drops out
of that likelihood only when its error is well above the extent of the velocities (see
[](autoencoder.md)).
By default the width $\sigma_v$ is one constant for every axis and every $\gamma$, set
by `lambda_v`. Give the decoder a `VelocityWidthNet` and $\sigma_v(\gamma)$ is fitted
instead, one width per axis. The velocity term is then the Gaussian negative log
likelihood with variance $\sigma_v(\gamma)^2 + e^2$, and the joint phase does not use
`lambda_v`. The velocity-alignment term of a position-only decoder uses only the direction of the
velocity and does not use velocity errors, so they need a phase-space decoder.

## Why repeated samples are passed as rows

A bootstrap resample can be written as integer weights.
{func}`~phasecurvefit.bootstrap` passes repeated samples as repeated rows
instead, so `weights` keep their own meaning, such as the density at each pixel, and a
resampled sample keeps its weight.

## References

Blundell, C., Cornebise, J., Kavukcuoglu, K., & Wierstra, D. (2015). "Weight
Uncertainty in Neural Networks." ICML. [arXiv:1505.05424](https://arxiv.org/abs/1505.05424).

Cabezas, A., Corenflos, A., Lao, J., Louf, R., et al. (2024). "BlackJAX: Composable
Bayesian inference in JAX." [arXiv:2402.10797](https://arxiv.org/abs/2402.10797).

Daxberger, E., Kristiadi, A., Immer, A., Eschenhagen, R., et al. (2021). "Laplace
Redux -- Effortless Bayesian Deep Learning." NeurIPS.
[arXiv:2106.14806](https://arxiv.org/abs/2106.14806).

Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife." Annals of
Statistics 7, 1.

Gal, Y., & Ghahramani, Z. (2016). "Dropout as a Bayesian Approximation: Representing
Model Uncertainty in Deep Learning." ICML. [arXiv:1506.02142](https://arxiv.org/abs/1506.02142).

Hoffman, M. D., & Gelman, A. (2014). "The No-U-Turn Sampler: Adaptively Setting Path
Lengths in Hamiltonian Monte Carlo." [arXiv:1111.4246](https://arxiv.org/abs/1111.4246).

Izmailov, P., Vikram, S., Hoffman, M. D., & Wilson, A. G. (2021). "What Are Bayesian
Neural Network Posteriors Really Like?" [arXiv:2104.14421](https://arxiv.org/abs/2104.14421).

Kristiadi, A., Hein, M., & Hennig, P. (2020). "Being Bayesian, Even Just a Bit, Fixes
Overconfidence in ReLU Networks." ICML. [arXiv:2002.10118](https://arxiv.org/abs/2002.10118).

Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). "Simple and Scalable
Predictive Uncertainty Estimation using Deep Ensembles." NeurIPS.
[arXiv:1612.01474](https://arxiv.org/abs/1612.01474).

Maddox, W., Garipov, T., Izmailov, P., Vetrov, D., et al. (2019). "A Simple Baseline
for Bayesian Uncertainty in Deep Learning." NeurIPS.
[arXiv:1902.02476](https://arxiv.org/abs/1902.02476).
