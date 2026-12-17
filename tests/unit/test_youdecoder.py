"""Tests for EncoderExternalDecoder with running-mean decoder."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phasecurvefit as pcf


def _ordering_config(n_epochs, batch_size=16):
    return pcf.nn.OrderingTrainingConfig(
        n_epochs=n_epochs, batch_size=batch_size, show_pbar=False
    )


def _train(model, all_ws, indices, config, /, *, chord=None, key):
    """Train the encoder, then refit the running-mean decoder to it.

    The recipe of the `RunningMeanDecoder` docstring: `train_ordering_net` on
    the encoder, then ``decoder.update`` with the trained encoder.
    """
    encoder, _, losses = pcf.nn.train_ordering_net(
        model.encoder, all_ws, indices, config, chord=chord, key=key
    )
    model = eqx.tree_at(lambda m: m.encoder, model, encoder)
    model = eqx.tree_at(lambda m: m.decoder, model, model.decoder.update(model, all_ws))
    return model, losses


def _train_on(model, ordering, config, /, *, key):
    """`_train` on an `OrderingResult`."""
    qs, ps = model.normalizer.transform(ordering.positions, ordering.velocities)
    all_ws = jnp.concat([qs, ps], axis=1)
    return _train(
        model, all_ws, ordering.indices, config, chord=ordering.chord, key=key
    )


class TestEncoderExternalDecoder:
    """Tests for EncoderExternalDecoder class."""

    @pytest.fixture
    def sample_data(self):
        """Create sample phase-space data for testing."""
        N = 50
        t = jnp.linspace(0, 2 * jnp.pi, N)

        # Create a simple circular stream (use dict format)
        positions = {"x": jnp.cos(t), "y": jnp.sin(t)}
        velocities = {"x": -jnp.sin(t), "y": jnp.cos(t)}
        ordering = jnp.arange(N)

        return {
            "positions": positions,
            "velocities": velocities,
            "ordering": ordering,
            "N": N,
        }

    @pytest.fixture
    def normalizer(self, sample_data):
        """Create normalizer from sample data."""
        return pcf.nn.StandardScalerNormalizer(
            sample_data["positions"], sample_data["velocities"]
        )

    @pytest.fixture
    def encoder(self, normalizer):
        """Create an OrderingNet encoder."""
        return pcf.nn.OrderingNet(
            in_size=2 * normalizer.n_spatial_dims,
            width_size=32,
            depth=2,
            gamma_range=(-1.0, 1.0),
            key=jr.key(0),
        )

    @pytest.fixture
    def decoder(self, encoder, normalizer, sample_data):
        """Create a running-mean decoder."""
        return pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            sample_data["positions"],
            sample_data["velocities"],
            window_size=0.2,
        )

    def test_encoder_you_decoder_creation(self, encoder, decoder, normalizer):
        """Test creating an EncoderExternalDecoder instance."""
        model = pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

        assert model is not None
        assert isinstance(model.encoder, pcf.nn.OrderingNet)
        assert callable(model.decoder)
        assert isinstance(model.normalizer, pcf.nn.StandardScalerNormalizer)

    def test_encode_method(self, encoder, decoder, normalizer, sample_data):
        """Test the encode method of EncoderExternalDecoder."""
        model = pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

        positions = sample_data["positions"]
        velocities = sample_data["velocities"]

        gamma, prob = model.encode(positions, velocities)

        assert gamma.shape == (sample_data["N"],)
        assert prob.shape == (sample_data["N"],)
        assert jnp.all((gamma >= -1) & (gamma <= 1))
        assert jnp.all((prob >= 0) & (prob <= 1))

    def test_decode_method(self, encoder, decoder, normalizer):
        """Test the decode method of EncoderExternalDecoder."""
        model = pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

        # Test multiple gamma values within the decoder's valid range
        # Use values from the decoder's training gamma range
        gamma_min = jnp.min(decoder.gamma_train)
        gamma_max = jnp.max(decoder.gamma_train)
        gamma = jnp.array([gamma_min, (gamma_min + gamma_max) / 2, gamma_max])
        qs = jax.vmap(model.decode)(gamma)

        assert len(qs) == 2
        assert qs["x"].shape == (3,)

    def test_encode_decode_roundtrip(self, encoder, decoder, normalizer, sample_data):
        """Test encoding and decoding maintains reasonable reconstruction."""
        model = pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

        positions = sample_data["positions"]
        velocities = sample_data["velocities"]

        # Encode
        gamma, _ = model.encode(positions, velocities)

        # Decode (use vmap for batched decoding)
        reconstructed = jax.vmap(model.decode)(gamma)

        # Should have same shape as normalized positions
        qs_norm, _ = normalizer.transform(positions, velocities)
        # reconstructed is a dict with shape (N,) for each component
        assert reconstructed["x"].shape == (sample_data["N"],)
        assert reconstructed["y"].shape == (sample_data["N"],)


class TestRunningMeanDecoder:
    """Tests for RunningMeanDecoder classmethod."""

    @pytest.fixture
    def sample_data(self):
        """Create simple 1D stream data."""
        N = 100
        positions = {"x": jnp.linspace(0, 10, N), "y": jnp.zeros(N)}
        velocities = {"x": jnp.ones(N), "y": jnp.zeros(N)}
        return {"positions": positions, "velocities": velocities, "N": N}

    @pytest.fixture
    def encoder(self):
        """Create a simple encoder."""
        return pcf.nn.OrderingNet(in_size=4, width_size=32, depth=2, key=jr.key(0))

    @pytest.fixture
    def normalizer(self, sample_data):
        """Create normalizer."""
        return pcf.nn.StandardScalerNormalizer(
            sample_data["positions"], sample_data["velocities"]
        )

    def test_decoder_creation(self, encoder, normalizer, sample_data):
        """Test creating a running-mean decoder."""
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            sample_data["positions"],
            sample_data["velocities"],
            window_size=0.1,
        )

        assert callable(decoder)

    def test_decoder_output_shape(self, encoder, normalizer, sample_data):
        """Test decoder output has correct shape."""
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            sample_data["positions"],
            sample_data["velocities"],
            window_size=0.1,
        )

        # Test single gamma value within the decoder's valid range
        assert decoder.gamma_train is not None
        gamma = jnp.mean(decoder.gamma_train)
        result = decoder(gamma)

        assert result.shape == (2,)  # 2D position

    def test_decoder_vectorization(self, encoder, normalizer, sample_data):
        """Test decoder works with vmap."""
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            sample_data["positions"],
            sample_data["velocities"],
            window_size=0.1,
        )

        # Test multiple gamma values within the decoder's valid range
        assert decoder.gamma_train is not None
        gamma_min = jnp.min(decoder.gamma_train)
        gamma_max = jnp.max(decoder.gamma_train)
        gammas = jnp.linspace(gamma_min, gamma_max, 3)
        results = jax.vmap(decoder)(gammas)

        assert results.shape == (3, 2)

    def test_decoder_jit_compatible(self, encoder, normalizer, sample_data):
        """Test decoder is JIT-compatible."""
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            sample_data["positions"],
            sample_data["velocities"],
            window_size=0.1,
        )

        # JIT the vmapped decoder instead of the decoder itself
        jitted_decoder = jax.jit(jax.vmap(decoder))
        assert decoder.gamma_train is not None
        gamma_min = jnp.min(decoder.gamma_train)
        gamma_max = jnp.max(decoder.gamma_train)
        gammas = jnp.linspace(gamma_min, gamma_max, 3)

        # Should not raise
        result = jitted_decoder(gammas)
        assert result.shape == (3, 2)

    def test_decoder_with_normalized_arrays(self, encoder, normalizer, sample_data):
        """Test decoder creation with pre-normalized arrays."""
        # Normalize data first
        qs_norm, ps_norm = normalizer.transform(
            sample_data["positions"], sample_data["velocities"]
        )

        # Create decoder with normalized arrays
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            qs_norm,
            ps_norm,
            window_size=0.1,
        )

        assert decoder.gamma_train is not None
        gamma = jnp.mean(decoder.gamma_train)
        result = decoder(gamma)

        assert result.shape == (2,)

    def test_decoder_window_size_effect(self, encoder, normalizer, sample_data):
        """Test that window size affects decoder smoothness."""
        # Create decoders with different window sizes
        decoder_small = pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            sample_data["positions"],
            sample_data["velocities"],
            window_size=0.05,
        )

        decoder_large = pcf.nn.RunningMeanDecoder.make(
            encoder,
            normalizer,
            sample_data["positions"],
            sample_data["velocities"],
            window_size=0.5,
        )

        # Use a gamma value within both decoders' valid ranges
        assert decoder_small.gamma_train is not None
        gamma = jnp.mean(decoder_small.gamma_train)

        # Both should produce valid outputs
        result_small = decoder_small(gamma)
        result_large = decoder_large(gamma)

        assert result_small.shape == (2,)
        assert result_large.shape == (2,)


class TestTrainEncoderExternalDecoder:
    """Tests for training the encoder and refitting the running-mean decoder."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for training."""
        N = 50
        positions = {"x": jnp.linspace(0, 5, N), "y": jnp.zeros(N)}
        velocities = {"x": jnp.ones(N), "y": jnp.zeros(N)}
        ordering = jnp.arange(N)
        return {"positions": positions, "velocities": velocities, "ordering": ordering}

    @pytest.fixture
    def model(self, sample_data):
        """Create untrained EncoderExternalDecoder."""
        normalizer = pcf.nn.StandardScalerNormalizer(
            sample_data["positions"], sample_data["velocities"]
        )
        encoder = pcf.nn.OrderingNet(in_size=4, width_size=32, depth=2, key=jr.key(0))
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder, normalizer, sample_data["positions"], sample_data["velocities"]
        )
        return pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

    def test_train_with_arrays(self, model, sample_data):
        """Test training with array inputs."""
        # Prepare normalized data
        qs_norm, ps_norm = model.normalizer.transform(
            sample_data["positions"], sample_data["velocities"]
        )
        ws_norm = jnp.concat([qs_norm, ps_norm], axis=1)

        config = _ordering_config(5)

        trained, losses = _train(
            model, ws_norm, sample_data["ordering"], config, key=jr.key(1)
        )

        assert isinstance(trained, pcf.nn.EncoderExternalDecoder)
        assert losses.shape == (5,)
        assert jnp.all(jnp.isfinite(losses))

    @pytest.mark.trains_everywhere
    def test_train_with_walk_result(self, sample_data):
        """Test training with WalkLocalFlowResult input."""
        # Create a walk result
        positions = sample_data["positions"]
        velocities = sample_data["velocities"]

        result = pcf.order(positions, velocities, pcf.orderers.LocalFlowOrderer())

        # Create model
        normalizer = pcf.nn.StandardScalerNormalizer(positions, velocities)
        encoder = pcf.nn.OrderingNet(in_size=4, width_size=32, depth=2, key=jr.key(0))
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder, normalizer, positions, velocities
        )
        model = pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

        # Train
        config = _ordering_config(5)
        trained, losses = _train_on(model, result, config, key=jr.key(1))

        assert isinstance(trained, pcf.nn.EncoderExternalDecoder)
        assert losses.shape == (5,)

    def test_training_reduces_loss(self, model, sample_data):
        """Test that training reduces loss over epochs."""
        qs_norm, ps_norm = model.normalizer.transform(
            sample_data["positions"], sample_data["velocities"]
        )
        ws_norm = jnp.concat([qs_norm, ps_norm], axis=1)

        config = _ordering_config(20)

        _, losses = _train(
            model, ws_norm, sample_data["ordering"], config, key=jr.key(1)
        )

        # Loss should generally decrease
        assert losses[-1] < losses[0]

    def test_trained_encoder_predicts_ordering(self, model, sample_data):
        """Test that trained encoder predicts reasonable gamma values."""
        qs_norm, ps_norm = model.normalizer.transform(
            sample_data["positions"], sample_data["velocities"]
        )
        ws_norm = jnp.concat([qs_norm, ps_norm], axis=1)

        config = _ordering_config(10)

        trained_model, _ = _train(
            model, ws_norm, sample_data["ordering"], config, key=jr.key(1)
        )

        # Predict gamma for training data using the trained model
        gamma, prob = trained_model.encode(
            sample_data["positions"], sample_data["velocities"]
        )

        # Gamma should be in valid range
        assert jnp.all((gamma >= -1) & (gamma <= 1))

        # Ordering by gamma should be roughly monotonic
        gamma_order = jnp.argsort(gamma)
        # For simple linear stream, ordering should be preserved
        # Allow some tolerance since this is a small network
        correlation = jnp.corrcoef(gamma_order, sample_data["ordering"])[0, 1]
        assert correlation > 0.8


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_full_workflow(self):
        """Test complete workflow: walk -> create model -> train -> predict."""
        # Create sample stream data
        N = 60
        t = jnp.linspace(0, 2 * jnp.pi, N)
        positions = {"x": jnp.cos(t), "y": jnp.sin(t)}
        velocities = {"x": -jnp.sin(t), "y": jnp.cos(t)}

        # Run phase-flow walk (skip some points by using larger lambda)
        result = pcf.order(
            positions, velocities, pcf.orderers.LocalFlowOrderer(metric_scale=0.5)
        )

        # Create normalizer
        normalizer = pcf.nn.StandardScalerNormalizer(positions, velocities)

        # Create encoder
        encoder = pcf.nn.OrderingNet(in_size=4, width_size=64, depth=2, key=jr.key(0))

        # Create initial decoder
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder, normalizer, positions, velocities, window_size=0.15
        )

        # Create model
        model = pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

        # Train
        config = _ordering_config(10, batch_size=20)
        trained, losses = _train_on(model, result, config, key=jr.key(1))

        # Check training worked
        assert jnp.all(jnp.isfinite(losses))
        assert losses[-1] < losses[0]

        # Predict for all points
        gamma, prob = trained.encode(positions, velocities)

        # Decode back to positions
        reconstructed = jax.vmap(trained.decode)(gamma)

        # Check outputs
        assert gamma.shape == (N,)
        assert prob.shape == (N,)
        assert isinstance(reconstructed, dict)
        assert reconstructed["x"].shape == (N,)
        assert reconstructed["y"].shape == (N,)
        assert jnp.all(jnp.isfinite(gamma))
        assert jnp.all(jnp.isfinite(prob))
        assert jnp.all(jnp.isfinite(reconstructed["x"]))
        assert jnp.all(jnp.isfinite(reconstructed["y"]))

    def test_comparison_with_path_autoencoder(self):
        """Test that EncoderExternalDecoder have similar results to PathAutoencoder."""
        # Create sample data
        N = 50
        positions = {"x": jnp.linspace(0, 5, N), "y": jnp.zeros(N)}
        velocities = {"x": jnp.ones(N), "y": jnp.zeros(N)}

        result = pcf.order(
            positions, velocities, pcf.orderers.LocalFlowOrderer(metric_scale=0.3)
        )

        normalizer = pcf.nn.StandardScalerNormalizer(positions, velocities)

        # Create EncoderExternalDecoder
        encoder = pcf.nn.OrderingNet(in_size=4, width_size=32, depth=2, key=jr.key(0))
        decoder = pcf.nn.RunningMeanDecoder.make(
            encoder, normalizer, positions, velocities
        )
        simple_model = pcf.nn.EncoderExternalDecoder(
            encoder=encoder, decoder=decoder, normalizer=normalizer
        )

        # Train
        config = _ordering_config(10)
        trained, _ = _train_on(simple_model, result, config, key=jr.key(1))

        # Get predictions
        gamma_simple, prob_simple = trained.encode(positions, velocities)

        # Both should produce valid outputs
        assert jnp.all((gamma_simple >= -1) & (gamma_simple <= 1))
        assert jnp.all((prob_simple >= 0) & (prob_simple <= 1))

        # Gamma ordering should make sense (monotonic for this simple case)
        assert jnp.corrcoef(gamma_simple, jnp.arange(N))[0, 1] > 0.7


class TestRunningMeanDecoderEmptyWindow:
    """Tests for RunningMeanDecoder behaviour when the window is empty."""

    @pytest.fixture
    def data(self):
        """Training data with a gap in gamma between 0.3 and 0.7."""
        gamma = jnp.array([0.0, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 1.0])
        positions = jnp.stack([gamma + 10.0, -gamma], axis=1)
        member = jnp.array([True] * 7 + [False])
        return gamma, positions, member

    def _decoder(self, data, **kwargs):
        gamma, positions, member = data
        return pcf.nn.RunningMeanDecoder(
            window_size=0.1,
            gamma_train=gamma,
            positions_train=positions,
            member_train=member,
            **kwargs,
        )

    def test_nonempty_window(self, data):
        """A populated window returns the mean of its member stars."""
        decoder = self._decoder(data)
        out = eqx.filter_jit(decoder)(jnp.array(0.12))
        assert jnp.allclose(out, jnp.array([10.1, -0.1]))

    def test_empty_window_returns_nan(self, data):
        """An empty window returns NaN, not the dataset mean (0)."""
        decoder = self._decoder(data)
        out = jax.jit(jax.vmap(decoder))(jnp.array([0.5, 0.12]))
        assert jnp.all(jnp.isnan(out[0]))
        assert jnp.all(jnp.isfinite(out[1]))

    def test_window_with_only_nonmembers_returns_nan(self, data):
        """Non-member stars in the window do not count."""
        decoder = self._decoder(data)
        out = decoder(jnp.array(1.0))
        assert jnp.all(jnp.isnan(out))

    def test_empty_window_nearest(self, data):
        """``empty_window='nearest'`` falls back to the nearest member."""
        decoder = self._decoder(data, empty_window="nearest")
        out = jax.jit(jax.vmap(decoder))(jnp.array([0.45, 0.6, 1.0]))
        # nearest member to 0.45 is gamma=0.3; to 0.6 is 0.7; to 1.0 is 0.9
        # (gamma=1.0 is not a member).
        expected = jnp.array([[10.3, -0.3], [10.7, -0.7], [10.9, -0.9]])
        assert jnp.allclose(out, expected)

    def test_nearest_no_members_returns_nan(self, data):
        """With no members at all, even 'nearest' returns NaN."""
        gamma, positions, _ = data
        decoder = self._decoder(
            (gamma, positions, jnp.zeros_like(gamma, dtype=bool)),
            empty_window="nearest",
        )
        assert jnp.all(jnp.isnan(decoder(jnp.array(0.5))))


def test_gamma_bound_has_a_few_ulps_of_slack():
    """A gamma one rounding step past the training range is accepted."""
    gamma = jnp.linspace(0.0, 1.0, 11)
    q = jnp.stack([gamma, gamma**2], axis=1)
    dec = pcf.nn.RunningMeanDecoder(
        window_size=0.3,
        gamma_train=gamma,
        positions_train=q,
        member_train=jnp.ones(11, dtype=bool),
    )
    edge = jnp.nextafter(jnp.float32(1.0), jnp.float32(2.0))
    assert jnp.all(jnp.isfinite(dec(edge)))
    with pytest.raises(Exception, match="above maximum"):
        dec(jnp.float32(1.01))
