"""Candidate scoring. No model fitting, labels or file I/O."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .statistics import require


def displace(actions):
    """Integrate each raw PushT action with the original ten PD substeps."""
    position = np.zeros(actions.shape[:-2] + (2,))
    velocity = np.zeros_like(position)
    for command in np.moveaxis(actions, -2, 0):
        target = position + 100 * command
        for _ in range(10):
            velocity += 0.01 * (100 * (target - position) - 20 * velocity)
            position += 0.01 * velocity
    return position


def pusher_choice(native, motion, goals):
    """One or several visual displacements per scene. Smaller cost wins."""
    native = np.asarray(native, float)
    scale = np.maximum(np.ptp(native, axis=1, keepdims=True), 1e-12)
    base = (native - native.min(1, keepdims=True)) / scale
    distance = np.linalg.norm(motion[:, :, None, :] - goals[:, None, :, :], axis=-1)
    return (base[:, :, None] + 0.1 * distance / 20).argmin(1)


def squared_terms(features, goal, axes):
    """One scene. Match four visual slots, then project the proprioceptive token."""
    costs = np.square(features[:, :4, None, :] - goal[None, None, :4, :]).mean(-1)
    order = np.array([linear_sum_assignment(c)[1] for c in costs])
    visual = np.square(features[:, :4] - goal[order]).reshape(len(features), 512) / 512
    prop = np.square((features[:, 4] - goal[4]) @ axes) / 128
    return np.concatenate((visual, prop), axis=1)


def grouped(terms, order=None):
    """512 visual terms, two position, two velocity, and 124 residual terms."""
    if order is not None:
        return np.stack(
            [group.sum(1) for group in np.split(terms[:, order], [512, 514, 516], axis=1)], axis=1
        )
    # Match the archived order of reductions: 128 coordinates per slot, then four slots.
    visual = terms[:, :512].reshape(-1, 4, 128).sum(2).sum(1)
    prop = terms[:, 512:]
    return np.stack([visual, prop[:, :2].sum(1), prop[:, 2:4].sum(1), prop[:, 4:].sum(1)], axis=1)


def choose(cost, native):
    ids = np.broadcast_to(np.arange(native.shape[-1]), native.shape)
    return np.lexsort((ids, native, cost), axis=-1)[..., 0]


def component_choices(parts, native, weights):
    """Break ties by native cost, then candidate index."""
    total = parts.sum(-1)
    np.testing.assert_allclose(total, native, atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(total.argmin(1), native.argmin(1))
    require(np.isfinite(parts).all() and np.isfinite(native).all(), "Invalid C-JEPA costs")
    scores = {"original": native, "component": parts @ weights, "visual_only": parts[:, :, 0]}
    return {key: choose(cost, native) for key, cost in scores.items()}
