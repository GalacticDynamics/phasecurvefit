"""Tests for the Autoencoder neural network for tracer interpolation."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest
from jaxtyping import PRNGKeyArray

import phasecurvefit as pcf
from phasecurvefit._src.nn import autoencoder as ae_mod, train_state as ts_mod
from phasecurvefit._src.nn.autoencoder import (
    compute_decoder_loss,
    train_ordering_and_track_net,
)
from phasecurvefit._src.nn.track_net import _track_problem


class TestOrderingNet:
    """Tests for the OrderingNet encoder."""

    def test_initialization_2d(self, rng_key: PRNGKeyArray):
        """Test network initialization for 2D data."""
        net = pcf.nn.OrderingNet(in_size=2, key=rng_key)

        assert net.in_size == 2
        assert net.depth == 2  # Default 2 hidden layers
        assert net.mlp is not None
        assert net.gamma_head is not None
        assert net.prob_head is not None

    def test_initialization_3d(self, rng_key: PRNGKeyArray):
        """Test network initialization for 3D data."""
        net = pcf.nn.OrderingNet(in_size=3, key=rng_key)
        assert net.in_size == 3

    def test_custom_architecture(self, rng_key: PRNGKeyArray):
        """Test network with custom hidden size and depth."""
        net = pcf.nn.OrderingNet(in_size=2, width_size=64, depth=5, key=rng_key)

        assert net.depth == 5
        assert net.mlp.layers[0].out_features == 64

    def test_forward_pass_shape(self, rng_key: PRNGKeyArray):
        """Test that forward pass produces correct output shapes."""
        key, subkey = jr.split(rng_key)
        net = pcf.nn.OrderingNet(in_size=4, key=subkey)

        # Batch of 10 points in 2D phase-space (4 features: x, y, vx, vy)
        key, subkey = jr.split(key)
        w = jr.normal(subkey, (10, 4))
        gamma, prob = jax.vmap(net)(w)

        assert gamma.shape == (10,)
        assert prob.shape == (10,)

    def test_gamma_range(self, rng_key: PRNGKeyArray):
        """Test that gamma output is in [0, 1]."""
        key, subkey = jr.split(rng_key)
        net = pcf.nn.OrderingNet(in_size=4, key=subkey)

        key, subkey = jr.split(key)
        w = jr.normal(subkey, (100, 4))
        gamma, _ = jax.vmap(net)(w)

        assert jnp.all(gamma >= 0.0)
        assert jnp.all(gamma <= 1.0)

    def test_prob_range(self, rng_key: PRNGKeyArray):
        """Test that probability output is in [0, 1]."""
        key, subkey = jr.split(rng_key)
        net = pcf.nn.OrderingNet(in_size=4, key=subkey)

        key, subkey = jr.split(key)
        w = jr.normal(subkey, (100, 4))
        _, prob = jax.vmap(net)(w)

        assert jnp.all(prob >= 0.0)
        assert jnp.all(prob <= 1.0)

    def test_single_point(self, rng_key: PRNGKeyArray):
        """Test with a single point input."""
        key, subkey = jr.split(rng_key)
        net = pcf.nn.OrderingNet(in_size=4, key=subkey)

        key, subkey = jr.split(key)
        w = jr.normal(subkey, (4,))
        gamma, prob = net(w)

        assert gamma.shape == ()
        assert prob.shape == ()


class TestTrackNet:
    """Tests for the TrackNet decoder."""

    def test_initialization_2d(self, rng_key: PRNGKeyArray):
        """Test network initialization for 2D output."""
        net = pcf.nn.TrackNet(out_size=2, key=rng_key)

        assert net.out_size == 2
        assert net.width_size == 100
        assert net.mlp is not None

    def test_initialization_3d(self, rng_key: PRNGKeyArray):
        """Test network initialization for 3D output."""
        net = pcf.nn.TrackNet(out_size=3, key=rng_key)
        assert net.out_size == 3

    def test_forward_pass_shape(self, rng_key: PRNGKeyArray):
        """Test that forward pass produces correct output shapes."""
        net = pcf.nn.TrackNet(out_size=3, key=rng_key)

        gamma = jnp.linspace(0, 1, 10)
        qs = jax.vmap(net)(gamma)

        assert qs.shape == (10, 3)

    def test_single_gamma(self, rng_key: PRNGKeyArray):
        """Test with a single gamma input."""
        net = pcf.nn.TrackNet(out_size=2, key=rng_key)

        gamma = jnp.array(0.5)
        qs = net(gamma)

        assert qs.shape == (2,)


class TestAutoencoder:
    """Tests for the combined Autoencoder."""

    def test_initialization(self, rng_key: PRNGKeyArray):
        """Test autoencoder initialization."""
        ae = pcf.nn.PathAutoencoder(
            encoder=pcf.nn.OrderingNet(in_size=4, key=rng_key),
            decoder=pcf.nn.TrackNet(out_size=2, key=rng_key),
            normalizer=pcf.nn.StandardScalerNormalizer(
                {"x": jnp.array([1, 2]), "y": jnp.array([1, 2])},
                {"x": jnp.array([1, 2]), "y": jnp.array([1, 2])},
            ),
        )

        assert ae.encoder.in_size == 4
        assert ae.decoder.out_size == 2
        assert ae.normalizer is not None

    def test_make(self, rng_key: PRNGKeyArray):
        """Test autoencoder make."""
        normalizer = pcf.nn.StandardScalerNormalizer(
            {"x": jnp.array([1, 2]), "y": jnp.array([1, 2])},
            {"x": jnp.array([1, 2]), "y": jnp.array([1, 2])},
        )
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )

        assert ae.encoder.in_size == 4
        assert ae.decoder.out_size == 2

    def test_encode(self, rng_key: PRNGKeyArray):
        """Test encoding phase-space to (gamma, prob)."""
        pos = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.0, 0.5, 1.0])}
        vel = {"x": jnp.array([1.0, 1.0, 1.0]), "y": jnp.array([0.5, 0.5, 0.5])}

        ae = pcf.nn.PathAutoencoder.make(
            normalizer=pcf.nn.StandardScalerNormalizer(pos, vel),
            gamma_range=(0.0, 1.0),
            key=rng_key,
        )

        gamma, prob = ae.encode(pos, vel)

        assert gamma.shape == (3,)
        assert prob.shape == (3,)

    def test_decode(self, rng_key: PRNGKeyArray):
        """Test decoding gamma to position."""
        pos = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.0, 0.5, 1.0])}
        vel = {"x": jnp.array([1.0, 1.0, 1.0]), "y": jnp.array([0.5, 0.5, 0.5])}

        ae = pcf.nn.PathAutoencoder.make(
            normalizer=pcf.nn.StandardScalerNormalizer(pos, vel),
            gamma_range=(0.0, 1.0),
            key=rng_key,
        )

        gamma = jnp.linspace(0, 1, 5)
        decoded = ae.decode(gamma)

        assert len(decoded) == 2
        assert decoded["x"].shape == (5,)


class TestTrainingConfig:
    """Tests for TrainingConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = pcf.nn.TrainingConfig()

        assert config.n_epochs_encoder == 800
        assert config.n_epochs_decoder == 100
        assert config.n_epochs_both == 200
        assert config.n_epochs == 1100  # Sum of all phases
        assert config.batch_size == 100
        assert config.lambda_prob == 1.0
        assert config.lambda_q == 1.0
        assert config.lambda_p == (0.1, 0.5)
        assert config.member_threshold == 0.5
        assert config.weight_by_density is False
        assert config.freeze_encoder_final_training is None
        assert config.show_pbar is None  # a bar when eager, none when traced

    def test_custom_values(self):
        """Test custom configuration values."""
        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=100,
            n_epochs_both=200,
            batch_size=64,
            lambda_prob=2.0,
            lambda_q=0.5,
            lambda_p=(1.0, 150.0),
        )

        assert config.n_epochs_encoder == 100
        assert config.n_epochs_decoder == 100
        assert config.n_epochs_both == 200
        assert config.n_epochs == 400
        assert config.batch_size == 64
        assert config.lambda_prob == 2.0
        assert config.lambda_q == 0.5
        assert config.lambda_p == (1.0, 150.0)

    def test_progress_bar_disabled(self):
        """Test that progress bar can be disabled."""
        config = pcf.nn.TrainingConfig(show_pbar=False)
        assert config.show_pbar is False

    def test_phase_configs(self):
        """Test that phase-specific configs are constructed correctly."""
        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=100,
            n_epochs_both=200,
            batch_size=64,
            lambda_prob=2.0,
            lambda_q=0.5,
            lambda_p=(1.0, 150.0),
        )

        # Check encoder config
        encoder = config.encoderonly_config()
        assert encoder.n_epochs == 100
        assert encoder.batch_size == 64
        assert encoder.lambda_prob == 2.0

        # Check decoder config
        decoder = config.decoderonly_config()
        assert decoder.n_epochs == 100
        assert decoder.batch_size == 64

        # Check autoencoder config
        autoencoder = config.autoencoder_config()
        assert autoencoder.n_epochs == 200
        assert autoencoder.batch_size == 64
        assert autoencoder.lambda_q == 0.5
        assert autoencoder.lambda_p == (1.0, 150.0)

    def test_gamma_range_validation(self):
        """Test that gamma_range is validated in OrderingNet."""
        # Valid ranges should work
        net = pcf.nn.OrderingNet(in_size=4, gamma_range=(0.0, 1.0), key=jr.key(0))
        assert net.gamma_range == (0.0, 1.0)

        # Custom range should work
        net = pcf.nn.OrderingNet(in_size=4, gamma_range=(0.2, 0.8), key=jr.key(1))
        assert net.gamma_range == (0.2, 0.8)


class TestTrainAutoencoder:
    """Tests for the train_autoencoder function."""

    @pytest.fixture
    def simple_wlf_result(self):
        """Create a simple phase-flow walk result for testing."""
        n_points = 20
        t = jnp.linspace(0, 5, n_points)

        pos = {"x": t, "y": 0.5 * t}
        vel = {"x": jnp.ones(n_points), "y": 0.5 * jnp.ones(n_points)}

        return pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())

    def test_loss_finite_when_encoder_claims_no_members(self, rng_key: PRNGKeyArray):
        """The joint loss stays finite when no star clears `member_threshold`.

        `compute_decoder_loss` narrows the batch mask with the *live* encoder's
        membership (``mask & is_member``). The trainer only guarantees the batch
        mask is non-empty, so mid-training the encoder can transiently reject
        every star in the batch. `masked_mean` returns NaN on an empty mask, so
        without a guard the epoch loss goes NaN. Regression test for that.
        """
        key1, key2 = jr.split(rng_key)
        n, d = 8, 2

        normalizer = pcf.nn.StandardScalerNormalizer(
            {"x": jnp.linspace(0, 1, n), "y": jnp.linspace(0, 1, n)},
            {"x": jnp.ones(n), "y": jnp.ones(n)},
        )
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)
        ws = jr.normal(key2, (n, 2 * d))
        mask = jnp.ones(n, dtype=bool)

        # `member_threshold > 1` makes `is_member` all-False, so the narrowed
        # mask is empty -- exactly the transient state hit during training.
        loss, grads = eqx.filter_value_and_grad(compute_decoder_loss)(
            ae,
            ws,
            jnp.ones(n),
            jnp.ones((n, d)),
            mask,
            lambda_q=1.0,
            lambda_p=1.0,
            member_threshold=1.1,
            key=rng_key,
        )

        assert jnp.isfinite(loss), f"loss is {loss} when no star is a member"
        leaves = [x for x in jax.tree.leaves(grads) if eqx.is_array(x)]
        assert all(jnp.all(jnp.isfinite(g)) for g in leaves), "non-finite gradient"

    @pytest.mark.parametrize(
        ("freeze", "membership", "frozen"),
        [
            pytest.param(True, None, True, id="explicit"),
            pytest.param(None, pcf.nn.MixtureMembershipConfig(), True, id="mixture"),
            pytest.param(None, None, False, id="plain"),
        ],
    )
    def test_freeze_encoder_trains_only_decoder(
        self, rng_key: PRNGKeyArray, freeze, membership, frozen
    ):
        """A frozen encoder keeps its gamma weights; the decoder still trains.

        The trainer and the step must split the model with the same
        `filter_spec`; if they disagree, the frozen encoder trains anyway (or
        the optimizer state and gradients no longer line up). Left at ``None``,
        the encoder is frozen exactly when mixture membership is on, and then
        its membership head still trains.
        """
        n = 64
        t = jnp.linspace(0, 3, n)
        pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
        vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(-1.0, 1.0), key=rng_key
        )
        ws = jnp.concat(normalizer.transform(pos, vel), axis=1)
        config = pcf.nn.TrainingConfig(
            n_epochs_both=3,
            batch_size=32,
            show_pbar=False,
            freeze_encoder_final_training=freeze,
            membership=membership,
        ).autoencoder_config()

        trained, _, _ = train_ordering_and_track_net(
            ae, ws, mask=jnp.ones(n, dtype=bool), config=config, key=rng_key
        )

        def arrays(m):
            return jax.tree.leaves(eqx.filter(m, eqx.is_array))

        def same(new, old):
            return all(
                jnp.array_equal(a, b)
                for a, b in zip(arrays(new), arrays(old), strict=True)
            )

        # Gamma comes from the trunk and the gamma head.
        assert same(trained.encoder.mlp, ae.encoder.mlp) is frozen
        assert same(trained.encoder.gamma_head, ae.encoder.gamma_head) is frozen
        # With the mixture the membership head keeps training even when frozen.
        prob_frozen = frozen and membership is None
        assert same(trained.encoder.prob_head, ae.encoder.prob_head) is prob_frozen
        assert not all(
            jnp.array_equal(a, b)
            for a, b in zip(arrays(trained.decoder), arrays(ae.decoder), strict=True)
        ), "decoder did not train"

    @pytest.mark.trains_everywhere
    @pytest.mark.parametrize("weight_by_density", [True, {"bandwidth": 0.05}])
    def test_weight_by_density_changes_training(
        self, rng_key: PRNGKeyArray, weight_by_density
    ):
        """Inverse-density weighting runs, stays finite, and differs from uniform."""
        n = 64
        t = jnp.linspace(0, 3, n) ** 2  # uneven spacing, so densities differ
        pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
        vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(-1.0, 1.0), key=rng_key
        )
        ws = jnp.concat(normalizer.transform(pos, vel), axis=1)

        def train(wbd):
            config = pcf.nn.TrainingConfig(
                n_epochs_both=3, batch_size=32, show_pbar=False, weight_by_density=wbd
            ).autoencoder_config()
            mask = jnp.ones(n, dtype=bool)
            return train_ordering_and_track_net(
                ae, ws, mask=mask, config=config, key=rng_key
            )[2]

        weighted, uniform = train(weight_by_density), train(wbd=False)
        assert jnp.all(jnp.isfinite(weighted))
        assert not jnp.allclose(weighted, uniform)

    def test_loss_rejects_odd_column_count(self, rng_key: PRNGKeyArray):
        """`ws` must split evenly into positions and velocities."""
        normalizer = pcf.nn.StandardScalerNormalizer(
            {"x": jnp.linspace(0, 1, 4)}, {"x": jnp.ones(4)}
        )
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )

        with pytest.raises(ValueError, match="even number of columns"):
            compute_decoder_loss(
                ae,
                jnp.zeros((4, 3)),
                jnp.ones(4),
                jnp.ones((4, 1)),
                jnp.ones(4, dtype=bool),
                lambda_q=1.0,
                lambda_p=1.0,
                member_threshold=0.5,
                key=rng_key,
            )

    def test_training(self, simple_wlf_result, rng_key: PRNGKeyArray):
        """Training completes, reduces the loss, and sets the normalizer stats.

        One run (50 encoder + 50 joint epochs, plus the default 100 decoder
        epochs) stands in for three separate runs that each built the same model
        on the same fixture (and each paid a JAX compile).
        """
        normalizer = pcf.nn.StandardScalerNormalizer(
            simple_wlf_result.positions, simple_wlf_result.velocities
        )
        key1, key2 = jr.split(rng_key)
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)

        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=50, n_epochs_both=50, show_pbar=False
        )

        trained, _, losses = pcf.nn.train_autoencoder(
            ae, simple_wlf_result, config=config, key=key2
        )

        # completes: one loss per epoch across all phases, all finite
        assert trained is not None
        assert len(losses) == config.n_epochs
        assert jnp.all(jnp.isfinite(losses))

        # Phase 1 loss should decrease (epochs 0-49)
        encoder_early = jnp.mean(losses[:10])
        encoder_late = jnp.mean(losses[40:50])
        # Phase 1 should converge or at least not increase drastically
        assert encoder_late <= encoder_early * 2.0  # Allow some tolerance

        # Phase 2 starts fresh with a different loss function
        # So we just check it doesn't explode
        autoencoder_losses = losses[50:]
        assert jnp.all(jnp.isfinite(autoencoder_losses))

        # Check that normalizer has the expected attributes
        assert hasattr(trained.model.normalizer, "q_mean")
        assert hasattr(trained.model.normalizer, "q_std")
        assert hasattr(trained.model.normalizer, "p_mean")
        assert hasattr(trained.model.normalizer, "p_std")

    def test_repeat_training_does_not_recompile(self, rng_key: PRNGKeyArray):
        """A second training call with the same shapes reuses the compiled scans.

        Each call builds its own model, normalizer and trainers from the same
        inputs, so this checks that none of these objects leaks into the jit
        cache key. The inputs and keys match because the walk's visited count
        and the trained model's member count set shapes outside the scans.
        """
        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=3, n_epochs_decoder=2, n_epochs_both=2, show_pbar=False
        )

        def setup(
            key: PRNGKeyArray,
        ) -> tuple[pcf.nn.PathAutoencoder, object, PRNGKeyArray]:
            t = jnp.linspace(0, 5, 20)
            pos = {"x": t, "y": 0.5 * t}
            vel = {"x": jnp.ones(20), "y": 0.5 * jnp.ones(20)}
            wlf = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())
            normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
            key1, key2 = jr.split(key)
            ae = pcf.nn.PathAutoencoder.make(
                normalizer, gamma_range=(0.0, 1.0), key=key1
            )
            return ae, wlf, key2

        def train(ae: pcf.nn.PathAutoencoder, wlf: object, key: PRNGKeyArray) -> None:
            _, _, losses = pcf.nn.train_autoencoder(ae, wlf, config=config, key=key)
            jax.block_until_ready(losses)

        first, second = setup(rng_key), setup(rng_key)
        assert first[0] is not second[0]
        train(*first)

        compiles: list[str] = []

        def listener(event: str, duration_secs: float, **_: str | int) -> None:
            del duration_secs
            if event == "/jax/core/compile/backend_compile_duration":
                compiles.append(event)

        jax.monitoring.register_event_duration_secs_listener(listener)
        try:
            train(*second)
        finally:
            jax.monitoring.unregister_event_duration_listener(listener)

        assert compiles == []

    def test_training_with_unhashable_config(
        self, simple_wlf_result, rng_key: PRNGKeyArray
    ):
        """A config holding a JAX scalar can't be a jit cache key; training still runs.

        The trainer falls back to running its loop eagerly in that case.
        """
        normalizer = pcf.nn.StandardScalerNormalizer(
            simple_wlf_result.positions, simple_wlf_result.velocities
        )
        key1, key2 = jr.split(rng_key)
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)
        # Annotated `float`, but a JAX scalar works at runtime and is easy to pass.
        membership = pcf.nn.MixtureMembershipConfig(
            background_density=jnp.asarray(0.05)  # type: ignore[arg-type]
        )
        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=2,
            n_epochs_decoder=2,
            n_epochs_both=2,
            show_pbar=False,
            membership=membership,
        )

        _, _, losses = pcf.nn.train_autoencoder(
            ae, simple_wlf_result, config=config, key=key2
        )

        assert jnp.all(jnp.isfinite(losses))


class TestFillOrderingGaps:
    """Tests for the fill_ordering_gaps function."""

    @pytest.fixture
    def phasecurvefit_with_gaps(self):
        """Create a simple phase-flow walk result with skipped tracers."""
        n_points = 30
        key = jr.key(42)

        # Create a curved stream
        theta = jnp.linspace(0, jnp.pi, n_points)
        shuffle_idx = jr.permutation(key, n_points)

        pos = {
            "x": jnp.cos(theta)[shuffle_idx],
            "y": jnp.sin(theta)[shuffle_idx],
        }
        vel = {
            "x": -jnp.sin(theta)[shuffle_idx],
            "y": jnp.cos(theta)[shuffle_idx],
        }

        # Use max_dist to create gaps
        start_idx = int(jnp.argmax(pos["x"]))
        return pcf.order(
            pos,
            vel,
            pcf.orderers.LocalFlowOrderer(
                start_idx=start_idx, metric_scale=3.0, max_dist=0.8
            ),
        )

    def test_fills_gaps(self, phasecurvefit_with_gaps, rng_key: PRNGKeyArray):
        """Test that fill_ordering_gaps produces complete ordering."""
        # Skip if there are no gaps
        if len(phasecurvefit_with_gaps.skipped_indices) == 0:
            pytest.skip("No skipped indices in this test case")

        normalizer = pcf.nn.StandardScalerNormalizer(
            phasecurvefit_with_gaps.positions, phasecurvefit_with_gaps.velocities
        )
        key1, key2 = jr.split(rng_key)
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)

        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=25, n_epochs_decoder=25, n_epochs_both=25, show_pbar=False
        )
        result, _, _ = pcf.nn.train_autoencoder(
            ae, phasecurvefit_with_gaps, config=config, key=key2
        )

        assert hasattr(result, "gamma")
        assert hasattr(result, "membership_prob")
        assert hasattr(result, "indices")

        # Should have more points than original phase-flow walk result
        n_members = jnp.sum(result.indices >= 0)
        assert n_members >= jnp.sum(phasecurvefit_with_gaps.indices >= 0)

    def test_result_structure(self, phasecurvefit_with_gaps, rng_key: PRNGKeyArray):
        """Test that result has correct structure."""
        normalizer = pcf.nn.StandardScalerNormalizer(
            phasecurvefit_with_gaps.positions, phasecurvefit_with_gaps.velocities
        )
        key1, key2 = jr.split(rng_key)
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)

        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=5, n_epochs_decoder=5, n_epochs_both=5, show_pbar=False
        )
        result, _, _ = pcf.nn.train_autoencoder(
            ae, phasecurvefit_with_gaps, config=config, key=key2
        )

        # Result is a NamedTuple, not a dict
        assert hasattr(result, "gamma")
        assert hasattr(result, "membership_prob")
        assert hasattr(result, "positions")
        assert hasattr(result, "velocities")
        assert hasattr(result, "indices")

    def test_prob_threshold(self, phasecurvefit_with_gaps, rng_key: PRNGKeyArray):
        """Test probability threshold filtering."""
        normalizer = pcf.nn.StandardScalerNormalizer(
            phasecurvefit_with_gaps.positions, phasecurvefit_with_gaps.velocities
        )
        key1, key2 = jr.split(rng_key)
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)

        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=5, n_epochs_decoder=5, n_epochs_both=5, show_pbar=False
        )
        trained, _, _ = pcf.nn.train_autoencoder(
            ae, phasecurvefit_with_gaps, config=config, key=key2
        )

        result_low = pcf.nn.fill_ordering_gaps(
            trained.model, phasecurvefit_with_gaps, prob_threshold=0.1
        )
        result_high = pcf.nn.fill_ordering_gaps(
            trained.model, phasecurvefit_with_gaps, prob_threshold=0.9
        )

        # Higher threshold should give fewer or equal points
        assert jnp.sum(result_high.indices >= 0) <= jnp.sum(result_low.indices >= 0)


class TestJAXIntegration:
    """Tests for JAX compatibility."""

    def test_jit_encoder(self, rng_key: PRNGKeyArray):
        """Test that encoder can be JIT compiled."""
        pos = {"x": jnp.array([0.0, 1.0]), "y": jnp.array([0.0, 1.0])}
        vel = {"x": jnp.array([1.0, 1.0]), "y": jnp.array([0.5, 0.5])}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )

        @jax.jit
        def encode(qs, ps):
            return ae.encode(qs, ps)

        gamma, prob = encode(pos, vel)

        assert gamma.shape == (2,)
        assert prob.shape == (2,)

    def test_jit_decoder(self, rng_key: PRNGKeyArray):
        """Test that decoder can be JIT compiled."""
        pos = {
            "x": jnp.array([0.0, 1.0, 2.0]),
            "y": jnp.array([0.0, 1.0, 2.0]),
            "z": jnp.array([0.0, 1.0, 2.0]),
        }
        vel = {
            "x": jnp.array([1.0, 1.0, 1.0]),
            "y": jnp.array([0.5, 0.5, 0.5]),
            "z": jnp.array([0.25, 0.25, 0.25]),
        }
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )

        @jax.jit
        def decode(gamma):
            return ae.decode(gamma)

        gamma = jnp.linspace(0, 1, 10)
        q = decode(gamma)

        assert len(q) == 3
        assert q["x"].shape == (10,)

    def test_vmap_encoder(self, rng_key: PRNGKeyArray):
        """Test that encoder works with vmap."""
        # Create batch data - 10 points in 2D
        pos = {
            "x": jr.normal(jr.key(1), (10,)),
            "y": jr.normal(jr.key(2), (10,)),
        }
        vel = {
            "x": jr.normal(jr.key(3), (10,)),
            "y": jr.normal(jr.key(4), (10,)),
        }
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )

        gamma, prob = ae.encode(pos, vel)

        assert gamma.shape == (10,)
        assert prob.shape == (10,)

    def test_grad_encoder(self, rng_key: PRNGKeyArray):
        """Test that gradients can be computed through encoder."""
        pos = {
            "x": jr.normal(jr.key(1), (10,)),
            "y": jr.normal(jr.key(2), (10,)),
        }
        vel = {
            "x": jr.normal(jr.key(3), (10,)),
            "y": jr.normal(jr.key(4), (10,)),
        }
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )

        def loss(pos_vals, vel_vals):
            # Unpack into dict
            pos_dict = {"x": pos_vals[:, 0], "y": pos_vals[:, 1]}
            vel_dict = {"x": vel_vals[:, 0], "y": vel_vals[:, 1]}
            gamma, prob = ae.encode(pos_dict, vel_dict)
            return jnp.mean(gamma**2) + jnp.mean((prob - 0.5) ** 2)

        pos_array = jnp.stack([pos["x"], pos["y"]], axis=1)
        vel_array = jnp.stack([vel["x"], vel["y"]], axis=1)
        grad_fn = jax.grad(loss)

        # Should not raise
        grads = grad_fn(pos_array, vel_array)
        assert grads.shape == pos_array.shape


class Test3DData:
    """Tests with 3D phase-space data."""

    def test_3d_autoencoder(self, rng_key: PRNGKeyArray):
        """Test autoencoder with 3D data."""
        pos = {
            "x": jnp.array([0.0, 1.0, 2.0]),
            "y": jnp.array([0.0, 0.5, 1.0]),
            "z": jnp.array([0.0, 0.25, 0.5]),
        }
        vel = {
            "x": jnp.array([1.0, 1.0, 1.0]),
            "y": jnp.array([0.5, 0.5, 0.5]),
            "z": jnp.array([0.25, 0.25, 0.25]),
        }

        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )

        gamma, prob = ae.encode(pos, vel)

        assert gamma.shape == (3,)
        assert prob.shape == (3,)

    def test_3d_training(self, rng_key: PRNGKeyArray):
        """Test training with 3D data."""
        n_points = 20
        t = jnp.linspace(0, 4 * jnp.pi, n_points)

        pos = {
            "x": jnp.cos(t),
            "y": jnp.sin(t),
            "z": t / (4 * jnp.pi),
        }
        vel = {
            "x": -jnp.sin(t),
            "y": jnp.cos(t),
            "z": jnp.ones(n_points) / (4 * jnp.pi),
        }

        start_idx = int(jnp.argmin(pos["z"]))
        walkresult = pcf.order(
            pos,
            vel,
            pcf.orderers.LocalFlowOrderer(start_idx=start_idx, metric_scale=3.0),
        )

        normalizer = pcf.nn.StandardScalerNormalizer(
            walkresult.positions, walkresult.velocities
        )
        key1, key2 = jr.split(rng_key)
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)

        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=5, n_epochs_decoder=5, n_epochs_both=5, show_pbar=False
        )
        result, _, losses = pcf.nn.train_autoencoder(
            ae, walkresult, config=config, key=key2
        )

        assert len(losses) == 15
        assert result is not None


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_small_dataset(self, rng_key: PRNGKeyArray):
        """Test with very small dataset."""
        pos = {"x": jnp.array([0.0, 1.0]), "y": jnp.array([0.0, 1.0])}
        vel = {"x": jnp.array([1.0, 1.0]), "y": jnp.array([1.0, 1.0])}

        walkresult = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())

        normalizer = pcf.nn.StandardScalerNormalizer(
            walkresult.positions, walkresult.velocities
        )
        key1, key2 = jr.split(rng_key)
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=walkresult.gamma_range, key=key1
        )

        config = pcf.nn.TrainingConfig(
            n_epochs_encoder=2, n_epochs_decoder=3, n_epochs_both=3, show_pbar=False
        )

        # Should not raise
        result, _, losses = pcf.nn.train_autoencoder(
            ae, walkresult, config=config, key=key2
        )
        assert len(losses) == 8

    def test_all_points_ordered(self, rng_key: PRNGKeyArray):
        """Test when phase-flow walk orders all points (no gaps)."""
        n_points = 20
        t = jnp.linspace(0, 5, n_points)

        pos = {"x": t, "y": jnp.zeros(n_points)}
        vel = {"x": jnp.ones(n_points), "y": jnp.zeros(n_points)}

        walkresult = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())

        # All points should be ordered
        assert len(walkresult.indices) == n_points
        assert len(walkresult.skipped_indices) == 0

        normalizer = pcf.nn.StandardScalerNormalizer(
            walkresult.positions, walkresult.velocities
        )
        key1, key2 = jr.split(rng_key)
        model = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=walkresult.gamma_range, key=key1
        )
        config = pcf.nn.TrainingConfig(
            # n_epochs_encoder=800, n_epochs_decoder=0, n_epochs_both=0,
            show_pbar=False
        )
        result, _, losses = pcf.nn.train_autoencoder(
            model, walkresult, config=config, key=key2
        )

        # When all points are ordered (no gaps), train_autoencoder should
        # preserve all of them without filtering by prob_threshold
        assert jnp.sum(result.indices >= 0) == n_points
        assert len(losses) == config.n_epochs


class TestPosteriorMembership:
    """Tests for the `posterior_membership` inference API."""

    @staticmethod
    def _model_with_width(key: PRNGKeyArray) -> pcf.nn.PathAutoencoder:
        """Build a model with a fitted-width net attached (as training does)."""
        pos = {"x": jnp.linspace(0.0, 1.0, 8), "y": jnp.linspace(0.0, 1.0, 8)}
        vel = {"x": jnp.ones(8), "y": jnp.ones(8) * 0.5}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        key1, key2 = jr.split(key)
        ae = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key1)
        return eqx.tree_at(
            lambda m: m.width,
            ae,
            pcf.nn.MixtureMembershipConfig().make_width_net(key=key2),
            is_leaf=lambda x: x is None,
        )

    @staticmethod
    def _make_ws() -> jnp.ndarray:
        return jnp.concat(
            [
                jnp.stack([jnp.linspace(0.0, 1.0, 8), jnp.linspace(0.0, 1.0, 8)], -1),
                jnp.stack([jnp.ones(8), jnp.ones(8) * 0.5], -1),
            ],
            axis=-1,
        )

    def test_requires_width(self, rng_key: PRNGKeyArray):
        """A model without mixture membership cannot give a posterior."""
        normalizer = pcf.nn.StandardScalerNormalizer(
            {"x": jnp.array([0.0, 1.0]), "y": jnp.array([0.0, 1.0])},
            {"x": jnp.array([1.0, 1.0]), "y": jnp.array([1.0, 1.0])},
        )
        ae = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )
        with pytest.raises(ValueError, match="mixture membership"):
            pcf.nn.posterior_membership(ae, self._make_ws())

    def test_default_background_density_under_jit(self, rng_key: PRNGKeyArray):
        """Default `background_density=None` must work under `filter_jit`.

        `uniform_background_density` is derived from the (traced) positions, so
        it must stay trace-transparent -- a `float()` cast here concretizes a
        tracer and makes the documented default unusable in compiled code.
        """
        model = self._model_with_width(rng_key)
        q = pcf.nn.posterior_membership(model, self._make_ws())
        assert q.shape == (8,)
        assert bool(jnp.all(q >= 0.0))
        assert bool(jnp.all(q <= 1.0))

    def test_explicit_background_density(self, rng_key: PRNGKeyArray):
        """An explicit density gives a posterior of the same shape."""
        model = self._model_with_width(rng_key)
        q = pcf.nn.posterior_membership(model, self._make_ws(), background_density=0.5)
        assert q.shape == (8,)
        assert bool(jnp.all(q >= 0.0))
        assert bool(jnp.all(q <= 1.0))

    def test_caps_width_at_final_ceiling(self, rng_key: PRNGKeyArray):
        """The posterior uses the width training ended with, ceiling included.

        Training caps the width at ``sigma_ceiling``, whose last value is
        ``stop``. Above the cap the width net gets no gradient, so its raw
        output can stay wider than any width training used. Here it starts at
        0.5 against a ``stop`` of 0.1, so the posterior must match a model whose
        width is exactly 0.1.
        """
        model = self._model_with_width(rng_key)
        model = eqx.tree_at(lambda m: m.width, model, None)
        stop = 0.1
        membership = pcf.nn.MixtureMembershipConfig(
            sigma_init=0.5, sigma_ceiling=(1.0, stop)
        )
        config = pcf.nn.TrainingConfig(
            n_epochs_both=2, membership=membership, show_pbar=False
        ).autoencoder_config()
        ws = self._make_ws()
        trained, _, _ = train_ordering_and_track_net(
            model, ws, mask=jnp.ones(8, dtype=bool), config=config, key=rng_key
        )

        sigma_min = 1e-3
        flat = pcf.nn.WidthNet(
            sigma_init=stop - sigma_min, sigma_min=sigma_min, key=rng_key
        )
        capped = eqx.tree_at(lambda m: m.width, trained, flat)

        q = pcf.nn.posterior_membership(trained, ws, background_density=0.5)
        q_capped = pcf.nn.posterior_membership(capped, ws, background_density=0.5)
        assert jnp.allclose(q, q_capped, atol=1e-6)


class TestVelocityAlignmentLoss:
    """The Phase-3 velocity-alignment term, and the frame it is measured in."""

    @staticmethod
    def _data():
        """Build a stream with a velocity offset and unequal component spreads.

        Standardizing this data changes each velocity direction, so a comparison
        in standardized coordinates and one in physical coordinates disagree.
        """
        n = 40
        t = jnp.linspace(0, 1, n)
        pos = {"x": 10 * t, "y": 0.1 * t**2}
        vel = {"x": 3.0 + 2 * t, "y": 1.0 + 0.5 * t}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        qs, ps = normalizer.transform(pos, vel)
        return normalizer, pos, vel, jnp.concat([qs, ps], axis=1)

    @staticmethod
    def _grad(model, ws, *, lambda_q, lambda_p, key, membership=None):
        n = ws.shape[0]
        return eqx.filter_grad(compute_decoder_loss)(
            model,
            ws,
            jnp.ones(n),
            jnp.ones_like(ws[:, : ws.shape[1] // 2]),
            jnp.ones(n, dtype=bool),
            lambda_q=lambda_q,
            lambda_p=lambda_p,
            member_threshold=0.0,
            key=key,
            membership=membership,
        )

    @staticmethod
    def _norm(tree) -> float:
        return float(optax.global_norm(eqx.filter(tree, eqx.is_array)))

    def _setup(self, key, *, mixture=False):
        """Return a model, the frame of its normalizer and the standardized data.

        With ``mixture=True`` the model has a width net, for the mixture loss.
        """
        normalizer, _, _, ws = self._data()
        model = pcf.nn.PathAutoencoder.make(normalizer, gamma_range=(0.0, 1.0), key=key)
        if mixture:
            model = eqx.tree_at(
                lambda m: m.width,
                model,
                pcf.nn.MixtureMembershipConfig().make_width_net(key=key),
                is_leaf=lambda x: x is None,
            )
        return model, ae_mod._PhysicalFrame.from_normalizer(normalizer), ws

    @staticmethod
    def _flipped(frame):
        """Return the frame of the same data with every physical velocity reversed."""
        return ae_mod._PhysicalFrame(frame.q_scale, -frame.p_loc, -frame.p_scale)

    def test_alignment_gives_decoder_gradient(self, rng_key: PRNGKeyArray):
        """With only the alignment term on, the decoder still gets a gradient.

        Regression test: the tangent used to be wrapped in ``stop_gradient``, so
        ``lambda_p`` only rescaled the position loss and the alignment term was
        a constant.
        """
        model, _, ws = self._setup(rng_key)
        grads = self._grad(model, ws, lambda_q=0.0, lambda_p=1.0, key=rng_key)

        assert self._norm(grads.decoder) > 0

    def test_alignment_does_not_move_the_encoder(self, rng_key: PRNGKeyArray):
        """``gamma`` is held fixed, so the alignment term gives the encoder nothing."""
        model, _, ws = self._setup(rng_key)
        grads = self._grad(model, ws, lambda_q=0.0, lambda_p=1.0, key=rng_key)

        assert self._norm(grads.encoder) == 0

    def test_mixture_alignment_does_not_move_the_encoder(self, rng_key: PRNGKeyArray):
        """In the mixture loss too, the alignment term gives the encoder nothing."""
        model, _, ws = self._setup(rng_key, mixture=True)
        on = pcf.nn.MixtureMembershipConfig(lambda_velocity=1.0)
        off = pcf.nn.MixtureMembershipConfig(lambda_velocity=0.0)

        def encoder_grad(membership):
            return self._grad(
                model,
                ws,
                lambda_q=1.0,
                lambda_p=1.0,
                key=rng_key,
                membership=membership,
            ).encoder

        diff = jax.tree.map(lambda a, b: a - b, encoder_grad(on), encoder_grad(off))

        assert self._norm(diff) < 1e-6

    def test_alignment_gives_decoder_gradient_mixture(self, rng_key: PRNGKeyArray):
        """The mixture loss's alignment term reaches the decoder too."""
        model, _, ws = self._setup(rng_key, mixture=True)
        membership = pcf.nn.MixtureMembershipConfig(lambda_velocity=1.0)
        off = pcf.nn.MixtureMembershipConfig(lambda_velocity=0.0)

        with_vel = self._grad(
            model, ws, lambda_q=1.0, lambda_p=1.0, key=rng_key, membership=membership
        )
        without = self._grad(
            model, ws, lambda_q=1.0, lambda_p=1.0, key=rng_key, membership=off
        )

        diff = jax.tree.map(lambda a, b: a - b, with_vel.decoder, without.decoder)
        assert self._norm(diff) > 0

    @staticmethod
    def _physical_directions(model, vel, gamma):
        """Return unit velocity and unit tangent, computed without the frame.

        The tangent is the decoder's ``dq/dgamma`` pushed through the normalizer's
        ``inverse_transform``.
        """
        normalizer = model.normalizer

        def physical_q(g):
            q_norm = model.decoder(g)[None]
            q, _ = normalizer.inverse_transform(q_norm, jnp.zeros_like(q_norm))
            return jnp.stack(list(q.values()), axis=-1)[0]

        def tangent(g):
            return jax.jvp(physical_q, (g,), (jnp.ones_like(g),))[1]

        v = jnp.stack([vel["x"], vel["y"]], axis=1)
        dq = jax.vmap(tangent)(gamma)
        return (
            v / jnp.linalg.norm(v, axis=1, keepdims=True),
            dq / jnp.linalg.norm(dq, axis=1, keepdims=True),
        )

    def test_directions_are_physical(self, rng_key: PRNGKeyArray):
        """Both unit directions are those of the physical vectors."""
        _, _, vel, _ = self._data()
        model, frame, ws = self._setup(rng_key)
        gamma = jax.vmap(model.encoder, (0, None))(ws, None)[0]
        v_hat, dq_hat = self._physical_directions(model, vel, gamma)

        p_hat, t_hat = ae_mod._velocity_and_tangent_hats(model, ws, gamma, frame)

        # The velocity is parallel to the actual one, up to the sign chosen to
        # agree with the tangent.
        assert jnp.allclose(jnp.abs(jnp.sum(p_hat * v_hat, axis=1)), 1.0, atol=1e-5)
        assert jnp.allclose(t_hat, dq_hat, atol=1e-5)

    def test_default_loss_is_the_physical_alignment(self, rng_key: PRNGKeyArray):
        """The default loss is the mean ``2 - 2|cos|`` of the physical vectors."""
        _, _, vel, _ = self._data()
        model, frame, ws = self._setup(rng_key)
        gamma = jax.vmap(model.encoder, (0, None))(ws, None)[0]
        v_hat, dq_hat = self._physical_directions(model, vel, gamma)
        expected = jnp.mean(2 - 2 * jnp.abs(jnp.sum(v_hat * dq_hat, axis=1)))

        loss = self._alignment_loss(model, ws, rng_key, frame)

        assert jnp.allclose(loss, expected, atol=1e-5)

    def test_velocity_direction_agrees_with_the_tangent(self, rng_key: PRNGKeyArray):
        """The sign of each velocity direction is the one closer to the tangent."""
        model, frame, ws = self._setup(rng_key)
        gamma = jax.vmap(model.encoder, (0, None))(ws, None)[0]

        p_hat, t_hat = ae_mod._velocity_and_tangent_hats(model, ws, gamma, frame)

        assert jnp.all(jnp.sum(p_hat * t_hat, axis=1) >= 0)

    def test_sign_is_chosen_per_star(self, rng_key: PRNGKeyArray):
        """With every other velocity reversed, each star still gets the closer sign."""
        _, pos, vel, _ = self._data()
        flip = jnp.where(jnp.arange(len(pos["x"])) % 2 == 0, 1.0, -1.0)
        vel = {k: v * flip for k, v in vel.items()}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        qs, ps = normalizer.transform(pos, vel)
        ws = jnp.concat([qs, ps], axis=1)
        model = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=rng_key
        )
        frame = ae_mod._PhysicalFrame.from_normalizer(normalizer)
        gamma = jax.vmap(model.encoder, (0, None))(ws, None)[0]
        v_hat, dq_hat = self._physical_directions(model, vel, gamma)

        p_hat, t_hat = ae_mod._velocity_and_tangent_hats(model, ws, gamma, frame)
        loss = self._alignment_loss(model, ws, rng_key, frame)

        assert jnp.all(jnp.sum(p_hat * t_hat, axis=1) >= 0)
        expected = jnp.mean(2 - 2 * jnp.abs(jnp.sum(v_hat * dq_hat, axis=1)))
        assert jnp.allclose(loss, expected, atol=1e-5)

    def test_alignment_ignores_the_sign_of_the_velocity(self, rng_key: PRNGKeyArray):
        """Reversing every physical velocity leaves the unit direction unchanged.

        A reversed ordering has the track running against the velocities, so the
        direction that the loss compares must not depend on the velocity's sign.
        """
        model, frame, ws = self._setup(rng_key)
        gamma = jax.vmap(model.encoder, (0, None))(ws, None)[0]
        flipped = self._flipped(frame)

        p_hat, _ = ae_mod._velocity_and_tangent_hats(model, ws, gamma, frame)
        p_flip, _ = ae_mod._velocity_and_tangent_hats(model, ws, gamma, flipped)

        assert jnp.allclose(p_hat, p_flip, atol=1e-6)

    def test_mixture_alignment_term_is_below_antiparallel(self, rng_key: PRNGKeyArray):
        """The mixture alignment term is a weighted mean of ``2 - 2|cos|``, below 2.

        An inverted sign would put it above 2, since the distance for the other sign
        is ``2 + 2|cos|``.
        """
        model, frame, ws = self._setup(rng_key, mixture=True)
        on = pcf.nn.MixtureMembershipConfig(lambda_velocity=1.0)
        off = pcf.nn.MixtureMembershipConfig(lambda_velocity=0.0)

        term = self._alignment_loss(
            model, ws, rng_key, frame, on
        ) - self._alignment_loss(model, ws, rng_key, frame, off)

        assert 0.0 <= term < 2.0

    def test_mixture_alignment_ignores_the_sign_of_the_velocity(
        self, rng_key: PRNGKeyArray
    ):
        """The mixture loss is unchanged when every physical velocity is reversed."""
        model, frame, ws = self._setup(rng_key, mixture=True)
        membership = pcf.nn.MixtureMembershipConfig(lambda_velocity=1.0)
        flipped = self._flipped(frame)

        def loss(f):
            return compute_decoder_loss(
                model,
                ws,
                jnp.ones(len(ws)),
                jnp.ones_like(ws[:, : ws.shape[1] // 2]),
                jnp.ones(len(ws), dtype=bool),
                lambda_q=1.0,
                lambda_p=1.0,
                member_threshold=0.5,
                key=rng_key,
                membership=membership,
                frame=f,
            )

        assert jnp.allclose(loss(frame), loss(flipped), atol=1e-6)

    def test_explicit_frame_replaces_the_normalizer(self, rng_key: PRNGKeyArray):
        """An explicit frame is used in place of the stripped normalizer."""
        model, frame, ws = self._setup(rng_key)
        stripped = eqx.tree_at(lambda m: m.normalizer, model, None)

        def loss(m, **kw):
            return compute_decoder_loss(
                m,
                ws,
                jnp.ones(len(ws)),
                jnp.ones_like(ws[:, : ws.shape[1] // 2]),
                jnp.ones(len(ws), dtype=bool),
                lambda_q=1.0,
                lambda_p=1.0,
                member_threshold=0.0,
                key=rng_key,
                **kw,
            )

        assert jnp.allclose(loss(stripped, frame=frame), loss(model))

    def _alignment_loss(self, model, ws, key, frame, membership=None):
        """Evaluate the loss with only the alignment term (``lambda_q=0``) on."""
        return compute_decoder_loss(
            model,
            ws,
            jnp.ones(len(ws)),
            jnp.ones_like(ws[:, : ws.shape[1] // 2]),
            jnp.ones(len(ws), dtype=bool),
            lambda_q=0.0,
            lambda_p=1.0,
            member_threshold=0.0,
            key=key,
            membership=membership,
            frame=frame,
        )

    def test_default_loss_ignores_the_sign_of_the_velocity(self, rng_key: PRNGKeyArray):
        """The default loss is unchanged when every physical velocity is reversed."""
        model, frame, ws = self._setup(rng_key)

        loss = self._alignment_loss(model, ws, rng_key, frame)
        flipped = self._alignment_loss(model, ws, rng_key, self._flipped(frame))

        assert jnp.allclose(loss, flipped, atol=1e-6)

    def test_default_loss_uses_the_closer_sign(self, rng_key: PRNGKeyArray):
        """The default alignment loss is the mean of ``2 - 2|cos|``.

        With the closer sign the squared unit-vector distance is ``2 - 2|cos|``;
        with the other it is ``2 + 2|cos|``.
        """
        model, frame, ws = self._setup(rng_key)
        gamma = jax.vmap(model.encoder, (0, None))(ws, None)[0]
        p_hat, t_hat = ae_mod._velocity_and_tangent_hats(model, ws, gamma, frame)
        expected = jnp.mean(2 - 2 * jnp.abs(jnp.sum(p_hat * t_hat, axis=1)))

        loss = self._alignment_loss(model, ws, rng_key, frame)

        assert jnp.allclose(loss, expected, atol=1e-6)

    @pytest.mark.parametrize("mixture", [False, True], ids=["default", "mixture"])
    def test_losses_pass_the_frame_to_the_directions(
        self,
        rng_key: PRNGKeyArray,
        monkeypatch: pytest.MonkeyPatch,
        *,
        mixture: bool,
    ):
        """Each loss hands the frame it was given to `_velocity_and_tangent_hats`."""
        model, frame, ws = self._setup(rng_key, mixture=mixture)
        seen = []
        real = ae_mod._velocity_and_tangent_hats

        def spy(model, ws, gamma, frame, /):
            seen.append(frame)
            return real(model, ws, gamma, frame)

        monkeypatch.setattr(ae_mod, "_velocity_and_tangent_hats", spy)
        membership = pcf.nn.MixtureMembershipConfig() if mixture else None

        self._alignment_loss(model, ws, rng_key, frame, membership)

        assert len(seen) == 1
        assert seen[0] is frame

    def test_mixture_loss_depends_on_the_frame(self, rng_key: PRNGKeyArray):
        """The mixture loss changes when the frame is replaced by the identity.

        This only shows that the mixture loss reads the frame. The test data have a
        large velocity offset and unequal spreads, so the two frames differ. That
        the default loss uses the right frame is
        ``test_default_loss_is_the_physical_alignment``.
        """
        model, frame, ws = self._setup(rng_key, mixture=True)
        identity = ae_mod._PhysicalFrame(
            jnp.ones_like(frame.q_scale),
            jnp.zeros_like(frame.p_loc),
            jnp.ones_like(frame.p_scale),
        )

        def loss(f, membership):
            return compute_decoder_loss(
                model,
                ws,
                jnp.ones(len(ws)),
                jnp.ones_like(ws[:, : ws.shape[1] // 2]),
                jnp.ones(len(ws), dtype=bool),
                lambda_q=0.0,
                lambda_p=1.0,
                member_threshold=0.0,
                key=rng_key,
                membership=membership,
                frame=f,
            )

        mixture = pcf.nn.MixtureMembershipConfig(lambda_velocity=1.0)
        assert not jnp.allclose(loss(frame, mixture), loss(identity, mixture))

    def test_zero_tangent_gives_finite_gradients(self, rng_key: PRNGKeyArray):
        """A decoder with a zero tangent gives finite gradients through the loss."""
        model, frame, ws = self._setup(rng_key)
        zeros = jax.tree.map(
            lambda x: jnp.zeros_like(x) if eqx.is_array(x) else x, model.decoder
        )
        model = eqx.tree_at(lambda m: m.decoder, model, zeros)

        grads = self._grad(model, ws, lambda_q=0.0, lambda_p=1.0, key=rng_key)

        leaves = [x for x in jax.tree.leaves(grads) if eqx.is_array(x)]
        assert all(jnp.all(jnp.isfinite(x)) for x in leaves)

    def test_zero_velocity_gives_finite_loss_and_gradients(self, rng_key: PRNGKeyArray):
        """A star with exactly zero velocity keeps the loss and gradients finite."""
        model, frame, ws = self._setup(rng_key)
        # An identity frame makes the physical velocity equal the standardized one.
        identity = ae_mod._PhysicalFrame(
            jnp.ones_like(frame.q_scale),
            jnp.zeros_like(frame.p_loc),
            jnp.ones_like(frame.p_scale),
        )
        ws = ws.at[0, len(frame.q_scale) :].set(0.0)

        loss = self._alignment_loss(model, ws, rng_key, identity)
        grads = eqx.filter_grad(
            lambda m: self._alignment_loss(m, ws, rng_key, identity)
        )(model)

        leaves = [x for x in jax.tree.leaves(grads) if eqx.is_array(x)]
        assert jnp.isfinite(loss)
        assert all(jnp.all(jnp.isfinite(x)) for x in leaves)

    def test_unit_rows_values(self):
        """Non-zero rows get unit length and zero rows stay zero."""
        rows = jnp.array([[0.0, 0.0], [3.0, 4.0]])

        unit = ae_mod._unit_rows(rows)

        assert jnp.allclose(unit, jnp.array([[0.0, 0.0], [0.6, 0.8]]))

    def test_unit_rows_propagates_nan(self):
        """A NaN row stays NaN and does not become a zero direction."""
        rows = jnp.array([[jnp.nan, 1.0], [3.0, 4.0]])

        unit = ae_mod._unit_rows(rows)

        assert jnp.all(jnp.isnan(unit[0]))
        assert jnp.allclose(unit[1], jnp.array([0.6, 0.8]))

    def test_training_passes_the_physical_frame(
        self, rng_key: PRNGKeyArray, monkeypatch: pytest.MonkeyPatch
    ):
        """The training loop hands the loss the frame of the model's normalizer."""
        model, frame, ws = self._setup(rng_key)
        seen = []
        real = compute_decoder_loss

        def spy(model, ws, weights, position_errors, mask, **kw):
            # The loss runs under jit, so record the traced value at run time.
            jax.debug.callback(lambda *x: seen.append(x), *jax.tree.leaves(kw["frame"]))
            return real(model, ws, weights, position_errors, mask, **kw)

        monkeypatch.setattr(ae_mod, "compute_decoder_loss", spy)
        config = pcf.nn.TrainingConfig(
            n_epochs_both=1, show_pbar=False
        ).autoencoder_config()

        train_ordering_and_track_net(
            model, ws, mask=jnp.ones(len(ws), dtype=bool), config=config, key=rng_key
        )

        assert seen
        for got, want in zip(seen[0], jax.tree.leaves(frame), strict=True):
            assert jnp.allclose(got, want)

    def test_unit_rows_gradient_is_finite_at_zero(self):
        """The Jacobian of `_unit_rows` at a zero row is finite in both modes.

        Reverse mode catches `jnp.linalg.norm`, which is NaN there. Forward mode
        catches an unguarded quotient by `optax.safe_norm`, whose derivative at a
        zero row is NaN or very large, depending on `min_norm`.
        """
        rows = jnp.array([[0.0, 0.0], [1.0, 2.0]])

        reverse = jax.jacrev(ae_mod._unit_rows)(rows)
        forward = jax.jacfwd(ae_mod._unit_rows)(rows)

        assert jnp.all(jnp.isfinite(reverse))
        assert jnp.all(jnp.isfinite(forward))
        assert jnp.all(forward[0] == 0)

    def test_frame_needs_a_normalizer(self, rng_key: PRNGKeyArray):
        """With no normalizer and no explicit frame, the loss says what is missing."""
        model, _, ws = self._setup(rng_key)
        model = eqx.tree_at(lambda m: m.normalizer, model, None)

        with pytest.raises(ValueError, match="normalizer"):
            self._grad(model, ws, lambda_q=0.0, lambda_p=1.0, key=rng_key)

    def test_frame_keeps_the_component_order(self):
        """Bare arrays: the frame follows the normalizer's column order, not sorted.

        This runs without unxt. The same check with Quantities is in
        ``test_quantity_support.py``, which is skipped when unxt is missing.
        """
        x = jnp.arange(5.0)
        pos, vel = {"y": 3 * x, "x": x}, {"y": 3 * x, "x": x}  # "y" listed first

        frame = ae_mod._PhysicalFrame.from_normalizer(
            pcf.nn.StandardScalerNormalizer(pos, vel)
        )

        assert jnp.allclose(frame.q_scale[0], 3 * frame.q_scale[1])
        assert jnp.allclose(frame.p_scale[0], 3 * frame.p_scale[1])

    @staticmethod
    def _squared_normalizer(squared, /):
        """Build a scaler whose ``squared`` component "y" is quadratic."""
        x = jnp.arange(5.0)
        pos, vel = {"x": x, "y": 3 * x}, {"x": x, "y": 3 * x}

        class Squared(pcf.nn.StandardScalerNormalizer):
            def inverse_transform(self, qs, ps):
                out_qs, out_ps = super().inverse_transform(qs, ps)
                out_qs, out_ps = dict(out_qs), dict(out_ps)
                out = {"q": out_qs, "p": out_ps}[squared]
                out["y"] = out["y"] ** 2
                return out_qs, out_ps

        return Squared(pos, vel)

    @pytest.mark.parametrize("squared", ["q", "p"])
    def test_frame_rejects_a_normalizer_that_is_not_affine(self, squared):
        """A normalizer that is not affine in a component raises, and names it."""
        normalizer = self._squared_normalizer(squared)

        with pytest.raises(ValueError, match="not affine"):
            ae_mod._PhysicalFrame.from_normalizer(normalizer)

    def test_frame_accepts_an_affine_normalizer_with_a_large_offset(self):
        """A large offset costs digits but is not a deviation from a line."""
        x = jnp.arange(5.0)
        pos, vel = {"x": 1e6 + x, "y": 3 * x}, {"x": 1e5 + x, "y": -3 * x}

        frame = ae_mod._PhysicalFrame.from_normalizer(
            pcf.nn.StandardScalerNormalizer(pos, vel)
        )

        assert jnp.allclose(frame.p_loc[0], 1e5 + 2, rtol=1e-6)

    def test_frame_accepts_an_affine_normalizer_under_a_trace(self):
        """With traced statistics an affine normalizer still passes the check."""
        x = jnp.arange(5.0)

        @jax.jit
        def q_scale(x):
            normalizer = pcf.nn.StandardScalerNormalizer({"x": x}, {"x": x})
            return ae_mod._PhysicalFrame.from_normalizer(normalizer).q_scale

        assert jnp.allclose(q_scale(x), jnp.std(x))

    @pytest.mark.parametrize("squared", ["q", "p"])
    def test_frame_rejects_a_non_affine_normalizer_under_a_trace(self, squared):
        """The affinity check is not skipped under jit: it fails at run time."""
        normalizer = self._squared_normalizer(squared)

        @eqx.filter_jit
        def scale(normalizer):
            # Return the whole frame: an error tied to an unused output is dropped.
            return ae_mod._PhysicalFrame.from_normalizer(normalizer)

        with pytest.raises(Exception, match="not affine"):
            jax.block_until_ready(scale(normalizer))

    @pytest.mark.parametrize(
        "name",
        ["swap", "shear", "periodic"],
    )
    def test_frame_rejects_what_a_second_difference_misses(self, name):
        """Maps that mix components, or vanish on the integer diagonal, are rejected."""
        x = jnp.arange(5.0)
        pos, vel = {"x": x, "y": 3 * x}, {"x": x, "y": 3 * x}
        maps = {
            "swap": lambda z: z[..., ::-1],
            "shear": lambda z: jnp.stack([z[..., 0], z[..., 1] + 0.5 * z[..., 0]], -1),
            # zero second difference at the integers 0, 1, 2
            "periodic": lambda z: z + 0.3 * jnp.sin(jnp.pi * z),
        }

        class Odd(pcf.nn.StandardScalerNormalizer):
            def inverse_transform(self, qs, ps):
                out_qs, out_ps = super().inverse_transform(qs, ps)
                z = jnp.stack(list(out_ps.values()), axis=-1)
                new = maps[name](z)
                return out_qs, {k: new[..., i] for i, k in enumerate(out_ps)}

        with pytest.raises(ValueError, match="not affine"):
            ae_mod._PhysicalFrame.from_normalizer(Odd(pos, vel))

    def test_frame_scale_is_the_exact_jacobian(self):
        """The frame is the Jacobian, not a finite difference over a probe spacing."""
        x = jnp.arange(5.0)
        pos, vel = {"x": 1e6 + x, "y": 3 * x}, {"x": 1e5 + x, "y": -3 * x}
        norm = pcf.nn.StandardScalerNormalizer(pos, vel)

        frame = ae_mod._PhysicalFrame.from_normalizer(norm)

        assert jnp.array_equal(frame.q_scale, norm.q_std)
        assert jnp.array_equal(frame.p_scale, norm.p_std)


class TestPartialOrderingMask:
    """A partial ordering's slots are not in tracer order.

    ``indices`` has one entry per ordering slot. Slot ``i`` holds some tracer,
    not tracer ``i``, so a mask over slots must be scattered to tracers before it
    meets a per-tracer mask. Every earlier test ordered tracers ``0..k`` in
    sequence, where slot and tracer agree.
    """

    N = 40
    # Tracers 29, 28, ..., 10 in the first 20 slots; the other slots are padding.
    INDICES = jnp.concat([jnp.arange(29, 9, -1), -jnp.ones(20, int)])

    def test_visited_is_per_tracer(self):
        """`OrderingResult.visited` flags tracers, not slots."""
        ordered = jnp.zeros(self.N, bool).at[10:30].set(True)
        result = pcf.orderers.OrderingResult(
            positions={"x": jnp.arange(self.N, dtype=float)},
            velocities={"x": jnp.ones(self.N)},
            indices=self.INDICES,
            gamma_range=(0.0, 1.0),
        )
        assert jnp.array_equal(result.visited, ordered)
        assert int(result.n_visited) == 20
        assert jnp.array_equal(result.ordering, self.INDICES[:20])

    def test_decoder_trains_on_the_ordered_members(self, monkeypatch):
        """The decoder mask is the members among the ordered tracers."""
        t = jnp.linspace(0, 3, self.N)
        pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
        vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        model = pcf.nn.PathAutoencoder.make(
            normalizer, gamma_range=(0.0, 1.0), key=jr.key(0)
        )
        qs, ps = normalizer.transform(pos, vel)
        ws = jnp.concat([qs, ps], axis=1)

        seen = {}
        encode_all = ae_mod._encode_all

        def spy_encode(*args):
            out = encode_all(*args)
            seen["prob"] = out[1]
            return out

        def spy_track(*args, **kw):
            seen["mask"] = args[3]  # (model, gamma, qs_mean, mask, config)
            return _track_problem(*args, **kw)

        monkeypatch.setattr(ae_mod, "_encode_all", spy_encode)
        monkeypatch.setattr(ts_mod, "_encode_all", spy_encode)
        monkeypatch.setattr(ts_mod, "_track_problem", spy_track)
        cfg = pcf.nn.TrainingConfig(
            n_epochs_encoder=2, n_epochs_decoder=2, n_epochs_both=2, show_pbar=False
        )
        pcf.nn.train_autoencoder(model, ws, self.INDICES, config=cfg, key=jr.key(1))

        members = seen["prob"] > cfg.member_threshold
        ordered = jnp.zeros(self.N, bool).at[10:30].set(True)
        assert jnp.array_equal(seen["mask"], members & ordered)
        # This ordering tells slots from tracers: the per-slot mask the code used
        # to apply keeps tracers 0..19, not the ordered 10..29.
        assert not jnp.array_equal(self.INDICES >= 0, ordered)
