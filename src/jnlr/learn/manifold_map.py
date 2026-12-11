"""Point maps for known parameterized or implicit manifolds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from numbers import Integral

from flax import linen as nn
import jax
import jax.numpy as jnp
import optax


def _make_residual_network(
    hidden_sizes: tuple[int, ...], output_dim: int
) -> nn.Sequential:
    """Build the zero-initialized residual network shared by both map types."""
    layers = []
    for width in hidden_sizes:
        layers.extend((nn.Dense(width), nn.silu))
    layers.append(nn.Dense(output_dim, kernel_init=nn.initializers.zeros))
    return nn.Sequential(layers)


def _validated_weight(value: float, name: str) -> float:
    """Return a finite, non-negative scalar objective weight."""
    try:
        weight = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a real scalar") from error
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return weight


class ManifoldMap:
    """Learn a one-pass map into the image of a known decoder.

    ``decoder`` takes one coordinate vector of length ``intrinsic_dim`` and
    returns an ambient point of length ``input_dim``. It must be compatible
    with JAX transformations and map every network output into the manifold.
    For example, a decoder for the parabola is
    ``lambda a: jnp.stack((a[0], a[0] ** 2))``.

    If supplied, ``coordinate_guess`` maps an ambient input to an initial
    coordinate vector of length ``intrinsic_dim``. In that case the network
    learns a residual in those coordinates, initialized at zero.

    The projection fit uses the forecast itself as its squared-distance target.
    The supervised fit instead uses the matched realization. Both measure
    distance in ambient space and emit feasible points through the same decoder.
    """

    def __init__(
        self,
        decoder: Callable[[jax.Array], jax.Array],
        input_dim: int,
        intrinsic_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        key: int | jax.Array = 0,
        *,
        coordinate_guess: Callable[[jax.Array], jax.Array] | None = None,
    ):
        if any(
            not isinstance(dim, Integral) or dim <= 0
            for dim in (input_dim, intrinsic_dim)
        ):
            raise ValueError("input_dim and intrinsic_dim must be positive integers")
        hidden_sizes = tuple(hidden_sizes)
        if any(not isinstance(size, Integral) or size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")

        self.decoder = decoder
        self.coordinate_guess = coordinate_guess
        self.input_dim = input_dim
        self.intrinsic_dim = intrinsic_dim
        coordinate_shape = jax.ShapeDtypeStruct((intrinsic_dim,), jnp.float32)
        decoded = jax.eval_shape(decoder, coordinate_shape)
        if getattr(decoded, "shape", None) != (input_dim,):
            raise ValueError(f"decoder must return an array of shape ({input_dim},)")
        if coordinate_guess is not None:
            ambient_shape = jax.ShapeDtypeStruct((input_dim,), jnp.float32)
            guess = jax.eval_shape(coordinate_guess, ambient_shape)
            if getattr(guess, "shape", None) != (intrinsic_dim,):
                raise ValueError(
                    f"coordinate_guess must return an array of shape ({intrinsic_dim},)"
                )

        self._network = _make_residual_network(hidden_sizes, intrinsic_dim)
        if isinstance(key, Integral):
            key = jax.random.key(int(key))
        self.key, init_key = jax.random.split(key)
        dummy = jnp.zeros((input_dim,), dtype=jnp.float32)
        self.params = self._network.init(init_key, dummy)["params"]
        self.loss_history = jnp.empty((0,), dtype=jnp.float32)

    def _as_batch(self, values, name: str) -> jax.Array:
        batch = jnp.asarray(values, dtype=jnp.float32)
        if batch.ndim == 1:
            batch = batch[None, :]
        if batch.ndim != 2 or batch.shape[1] != self.input_dim:
            raise ValueError(
                f"{name} must have shape ({self.input_dim},) or (n, {self.input_dim})"
            )
        if batch.shape[0] == 0:
            raise ValueError(f"{name} must contain at least one point")
        return batch

    def _predict_one(self, params, point: jax.Array) -> jax.Array:
        coordinates = self._network.apply({"params": params}, point)
        if self.coordinate_guess is not None:
            coordinates = coordinates + self.coordinate_guess(point)
        return self.decoder(coordinates)

    def _source_feasibility_loss(
        self,
        params,
        source_samples: jax.Array,
        predictions: jax.Array | None = None,
    ) -> jax.Array:
        """Return source regularization used by shared training objectives."""
        del params, predictions
        return jnp.zeros((), dtype=source_samples.dtype)

    def predict(self, forecasts: jax.Array) -> jax.Array:
        """Decode a single forecast or a batch with one network evaluation each."""
        forecasts = jnp.asarray(forecasts, dtype=jnp.float32)
        batch = self._as_batch(forecasts, "forecasts")
        predictions = jax.vmap(self._predict_one, in_axes=(None, 0))(self.params, batch)
        return predictions[0] if forecasts.ndim == 1 else predictions

    def fit_projection(
        self,
        forecasts: jax.Array,
        *,
        n_steps: int = 1000,
        batch_size: int = 256,
        learning_rate: float = 2e-3,
    ) -> jax.Array:
        """Fit by minimizing squared displacement from each forecast."""
        forecasts = self._as_batch(forecasts, "forecasts")
        return self._fit_squared_error(
            forecasts, forecasts, n_steps, batch_size, learning_rate
        )

    def fit_supervised(
        self,
        forecasts: jax.Array,
        realizations: jax.Array,
        *,
        n_steps: int = 1000,
        batch_size: int = 256,
        learning_rate: float = 2e-3,
    ) -> jax.Array:
        """Fit on paired forecasts and coherent realizations using ambient MSE."""
        forecasts = self._as_batch(forecasts, "forecasts")
        realizations = self._as_batch(realizations, "realizations")
        if forecasts.shape != realizations.shape:
            raise ValueError("forecasts and realizations must have the same shape")
        return self._fit_squared_error(
            forecasts, realizations, n_steps, batch_size, learning_rate
        )

    def _fit_squared_error(self, forecasts, targets, n_steps, batch_size, learning_rate):
        def loss(params, key, size):
            sample_key, _ = jax.random.split(key)
            indices = jax.random.randint(sample_key, (size,), 0, forecasts.shape[0])
            source_samples = forecasts[indices]
            predictions = jax.vmap(self._predict_one, in_axes=(None, 0))(
                params, source_samples
            )
            squared_error = jnp.mean(
                jnp.sum((predictions - targets[indices]) ** 2, axis=-1)
            )
            return squared_error + self._source_feasibility_loss(
                params, source_samples, predictions
            )

        return self._fit(
            loss, n_steps=n_steps, batch_size=batch_size, learning_rate=learning_rate
        )

    def _fit(self, loss_fn, *, n_steps: int, batch_size: int, learning_rate: float):
        if any(
            not isinstance(count, Integral) or count <= 0
            for count in (n_steps, batch_size)
        ):
            raise ValueError("n_steps and batch_size must be positive integers")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")

        optimizer = optax.adam(learning_rate)

        @jax.jit
        def step(params, opt_state, sample_key):
            loss, grads = jax.value_and_grad(loss_fn)(params, sample_key, batch_size)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, loss

        params = self.params
        key = self.key
        opt_state = optimizer.init(params)
        losses = []
        for _ in range(n_steps):
            key, sample_key = jax.random.split(key)
            params, opt_state, loss = step(params, opt_state, sample_key)
            losses.append(loss)

        self.loss_history = jnp.stack(losses)
        self.params, self.key = params, key
        return self.loss_history


class AmbientManifoldMap(ManifoldMap):
    r"""Learn a soft-constrained ambient map from an implicit constraint.

    ``constraint`` defines the manifold ``{x: constraint(x) = 0}``.  The
    ordinary architecture is the identity residual
    ``T(x) = x + residual_theta(x)``.  With ``gated=True``, the network emits
    a matrix and the map becomes
    ``T(x) = x + A_theta(x) @ ravel(constraint(x))``.

    The gated form is the identity at feasible inputs.  Neither form guarantees
    that a general output is feasible.  Source-point training objectives add
    ``feasibility_weight * ||constraint(T(x))||^2``.  A positive
    ``second_pass_weight`` additionally adds the fully differentiable penalty
    ``second_pass_weight * ||constraint(T(T(x)))||^2``.  Prediction still
    returns only the first pass ``T(x)``.

    The same penalties are used by :meth:`fit_projection`,
    :meth:`fit_supervised`, and :func:`jnlr.learn.fit_beckmann`.
    """

    def __init__(
        self,
        constraint: Callable[[jax.Array], jax.Array],
        input_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        key: int | jax.Array = 0,
        *,
        feasibility_weight: float = 1.0,
        second_pass_weight: float = 0.0,
        gated: bool = False,
    ):
        if not callable(constraint):
            raise TypeError("constraint must be callable")
        if not isinstance(input_dim, Integral) or input_dim <= 0:
            raise ValueError("input_dim must be a positive integer")
        hidden_sizes = tuple(hidden_sizes)
        if any(not isinstance(size, Integral) or size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")
        if not isinstance(gated, bool):
            raise TypeError("gated must be a bool")

        ambient_shape = jax.ShapeDtypeStruct((input_dim,), jnp.float32)
        try:
            constraint_shape = jax.eval_shape(
                lambda point: jnp.ravel(jnp.asarray(constraint(point))),
                ambient_shape,
            )
        except Exception as error:
            raise ValueError(
                f"constraint must accept an array of shape ({input_dim},)"
            ) from error
        constraint_dim = math.prod(constraint_shape.shape)
        if constraint_dim <= 0:
            raise ValueError("constraint must return at least one value")
        if not jnp.issubdtype(constraint_shape.dtype, jnp.floating):
            raise TypeError("constraint must return floating-point values")

        self.constraint = constraint
        self.constraint_dim = constraint_dim
        self.input_dim = input_dim
        # Retained for compatibility with consumers that introspect ManifoldMap.
        self.intrinsic_dim = input_dim
        self.decoder = lambda value: value
        self.coordinate_guess = lambda point: point
        self.feasibility_weight = _validated_weight(
            feasibility_weight, "feasibility_weight"
        )
        self.second_pass_weight = _validated_weight(
            second_pass_weight, "second_pass_weight"
        )
        self.gated = gated

        output_dim = input_dim * constraint_dim if gated else input_dim
        self._network = _make_residual_network(hidden_sizes, output_dim)
        if isinstance(key, Integral):
            key = jax.random.key(int(key))
        self.key, init_key = jax.random.split(key)
        dummy = jnp.zeros((input_dim,), dtype=jnp.float32)
        self.params = self._network.init(init_key, dummy)["params"]
        self.loss_history = jnp.empty((0,), dtype=jnp.float32)

    def _constraint_vector(self, point: jax.Array) -> jax.Array:
        return jnp.reshape(
            jnp.asarray(self.constraint(point)), (self.constraint_dim,)
        )

    def _predict_one(self, params, point: jax.Array) -> jax.Array:
        residual = self._network.apply({"params": params}, point)
        if not self.gated:
            return point + residual
        matrix = jnp.reshape(residual, (self.input_dim, self.constraint_dim))
        return point + matrix @ self._constraint_vector(point)

    def _source_feasibility_loss(
        self,
        params,
        source_samples: jax.Array,
        predictions: jax.Array | None = None,
    ) -> jax.Array:
        if self.feasibility_weight == self.second_pass_weight == 0.0:
            return jnp.zeros((), dtype=source_samples.dtype)

        if predictions is None:
            predictions = jax.vmap(self._predict_one, in_axes=(None, 0))(
                params, source_samples
            )
        loss = jnp.zeros((), dtype=source_samples.dtype)
        if self.feasibility_weight > 0.0:
            violations = jax.vmap(self._constraint_vector)(predictions)
            loss = loss + self.feasibility_weight * jnp.mean(
                jnp.sum(jnp.square(violations), axis=-1)
            )
        if self.second_pass_weight > 0.0:
            second_predictions = jax.vmap(
                self._predict_one, in_axes=(None, 0)
            )(params, predictions)
            second_violations = jax.vmap(self._constraint_vector)(
                second_predictions
            )
            loss = loss + self.second_pass_weight * jnp.mean(
                jnp.sum(jnp.square(second_violations), axis=-1)
            )
        return loss


__all__ = ["AmbientManifoldMap", "ManifoldMap"]
