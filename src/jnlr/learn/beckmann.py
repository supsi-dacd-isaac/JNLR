"""Training objective for direct Beckmann terminal maps.

This module implements the stopped-target objective associated with the
conservation equation for a direct terminal map.  The map architecture and any
manifold-valued output parameterization are supplied by ``model``; this module
only owns the sampling and loss construction.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from jnlr.learn.manifold_map import ManifoldMap


def _validated_weight(value: float, name: str) -> float:
    """Return a finite, non-negative scalar loss weight."""
    try:
        weight = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a real scalar") from error
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return weight


def fit_beckmann(
    model: ManifoldMap,
    source: Any,
    target: Any,
    *,
    paired: bool = False,
    supervised_weight: float = 0.0,
    transport_weight: float = 1.0,
    boundary_weight: float = 1.0,
    n_steps: int = 1000,
    batch_size: int = 256,
    learning_rate: float = 2e-3,
) -> jnp.ndarray:
    r"""Fit ``model`` with the direct Beckmann-map stopped-target objective.

    For a linear interpolant

    $$I_s=(1-s)x_0+s x_1, \qquad \dot I_s=x_1-x_0,$$

    the transport target is

    $$\operatorname{sg}\left[
        T_\theta(I_s)+D T_\theta(I_s)\dot I_s
    \right],$$

    where ``sg`` denotes stop-gradient.  An identity boundary loss
    ``||T_theta(x1) - x1||^2`` anchors the terminal map on target samples.

    By default, source and target rows are sampled independently, as in the
    product coupling used by the standard Beckmann flow-matching construction.
    With ``paired=True``, rows must be aligned and have equal counts.  A positive
    ``supervised_weight`` then adds ``||T_theta(x0) - x1||^2`` to explicitly
    optimize paired endpoint error.  That paired, supervised variant is a hybrid
    objective.  A paired transport current retains the endpoint divergence
    identity, but the standard product-coupling transport theorem does not apply
    automatically.

    The stopped target defines a semi-gradient update. The returned scalar
    transport loss need not decrease monotonically during training.

    A model-provided source feasibility objective is added independently of
    the three coefficients above.  This lets an implicit ambient map apply its
    first- and second-pass constraint penalties to the sampled source rows.

    The population results for Beckmann maps additionally require geometric,
    regularity, and terminal-flow assumptions.  This routine does not establish
    those assumptions, uniqueness of the learned fixed point, optimization
    convergence, finite-sample exactness, or manifold membership; the model
    architecture must enforce any exact output constraint separately.

    Parameters
    ----------
    model:
        A manifold-map model providing ``_as_batch``, ``_predict_one``, and
        ``_fit``.
    source, target:
        Source and target observations with a common feature dimension.  A 1-D
        value is interpreted by the model as one row.
    paired:
        Use row-aligned source-target pairs instead of independent row samples.
    supervised_weight, transport_weight, boundary_weight:
        Finite, non-negative coefficients for the three loss components.
    n_steps, batch_size, learning_rate:
        Optimization settings forwarded to ``model._fit``.

    Returns
    -------
    jax.Array
        Per-step total loss history returned by ``model._fit``.
    """
    supervised_weight = _validated_weight(supervised_weight, "supervised_weight")
    transport_weight = _validated_weight(transport_weight, "transport_weight")
    boundary_weight = _validated_weight(boundary_weight, "boundary_weight")

    if transport_weight == boundary_weight == supervised_weight == 0.0:
        raise ValueError("at least one loss weight must be positive")
    if not paired and supervised_weight > 0.0:
        raise ValueError("supervised_weight requires paired=True")

    source_batch = model._as_batch(source, "source")
    target_batch = model._as_batch(target, "target")
    if paired and source_batch.shape[0] != target_batch.shape[0]:
        raise ValueError(
            "paired source and target must contain the same number of rows"
        )

    n_source = source_batch.shape[0]
    n_target = target_batch.shape[0]

    def loss_fn(params: Any, key: jax.Array, sample_size: int) -> jax.Array:
        source_key, aux_key = jax.random.split(key)
        target_key, time_key = jax.random.split(aux_key)
        source_idx = jax.random.randint(source_key, (sample_size,), 0, n_source)
        source_samples = source_batch[source_idx]

        if paired:
            target_samples = target_batch[source_idx]
        else:
            target_idx = jax.random.randint(
                target_key, (sample_size,), 0, n_target
            )
            target_samples = target_batch[target_idx]

        loss = jnp.zeros((), dtype=source_batch.dtype)
        source_predictions = None

        if transport_weight > 0.0:
            times = jax.random.uniform(
                time_key,
                (sample_size,),
                dtype=source_batch.dtype,
            )

            def transport_loss_one(x0: jax.Array, x1: jax.Array, time: jax.Array):
                point = (1.0 - time) * x0 + time * x1
                velocity = x1 - x0
                prediction, input_jvp = jax.jvp(
                    lambda value: model._predict_one(params, value),
                    (point,),
                    (velocity,),
                )
                stopped_target = jax.lax.stop_gradient(prediction + input_jvp)
                return jnp.sum((prediction - stopped_target) ** 2)

            transport_loss = jnp.mean(
                jax.vmap(transport_loss_one)(
                    source_samples,
                    target_samples,
                    times,
                )
            )
            loss = loss + transport_weight * transport_loss

        if boundary_weight > 0.0:
            boundary_predictions = jax.vmap(
                lambda value: model._predict_one(params, value)
            )(target_samples)
            boundary_loss = jnp.mean(
                jnp.sum((boundary_predictions - target_samples) ** 2, axis=-1)
            )
            loss = loss + boundary_weight * boundary_loss

        if supervised_weight > 0.0:
            source_predictions = jax.vmap(
                lambda value: model._predict_one(params, value)
            )(source_samples)
            supervised_loss = jnp.mean(
                jnp.sum((source_predictions - target_samples) ** 2, axis=-1)
            )
            loss = loss + supervised_weight * supervised_loss

        source_feasibility_loss = getattr(model, "_source_feasibility_loss", None)
        if source_feasibility_loss is not None:
            loss = loss + source_feasibility_loss(
                params, source_samples, source_predictions
            )

        return loss

    return model._fit(
        loss_fn,
        n_steps=n_steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )


__all__ = ["fit_beckmann"]
