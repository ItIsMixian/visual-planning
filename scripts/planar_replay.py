"""Deterministic PushT / TwoRoom reset and replay in stable-worldmodel, with native success tests."""

from __future__ import annotations

import numpy as np


def canonical_reset_seed(source_seed: int | None, *, protocol_seed: int, source_row: int) -> tuple[int, str]:
    """Return the source seed or a deterministic row-specific completion."""

    if source_seed is not None:
        return int(source_seed), "source_h5"
    generated = np.random.SeedSequence([int(protocol_seed), int(source_row)]).generate_state(1, dtype=np.uint32)
    return int(generated[0]), "derived_from_protocol_seed_and_source_row"


def pusht_state_errors(predicted, target) -> dict[str, float]:
    """Return interpretable PushT state errors without hiding angle wrap."""

    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if predicted.shape != (7,) or target.shape != (7,):
        raise ValueError("PushT state must contain seven values")
    residual = predicted - target
    residual[4] = (residual[4] + np.pi) % (2 * np.pi) - np.pi
    return {
        "state_l2": float(np.linalg.norm(residual)),
        "agent_position": float(np.linalg.norm(residual[:2])),
        "block_position": float(np.linalg.norm(residual[2:4])),
        "block_angle": float(abs(residual[4])),
        "agent_velocity": float(np.linalg.norm(residual[5:7])),
    }


def canonicalize_unrecorded_dynamics(env, recorded_state) -> dict[str, object]:
    """Complete PushT's recorded state with zero unobserved body velocities.

    The public seven-value state records agent/block pose and agent velocity,
    but not block linear or angular velocity. ``PushT._set_state`` advances
    physics once and does not clear those hidden block quantities. Reapply the
    recorded pose without another physics step and use the unique minimum-norm
    completion for every unrecorded velocity.
    """

    state = np.asarray(recorded_state, dtype=np.float64).reshape(-1)
    if state.shape != (7,):
        raise ValueError("PushT state must contain seven values")
    unwrapped = getattr(env, "unwrapped", env)
    agent = unwrapped.agent
    block = unwrapped.block

    agent.position = tuple(state[:2])
    agent.velocity = tuple(state[5:7])
    agent.angular_velocity = 0.0
    block.angle = float(state[4])
    # Pymunk rotates the origin around the body's nonzero centre of gravity
    # when changing angle. Set position LAST to restore the recorded origin.
    block.position = tuple(state[2:4])
    block.velocity = (0.0, 0.0)
    block.angular_velocity = 0.0

    reindex = getattr(unwrapped.space, "reindex_shapes_for_body", None)
    if callable(reindex):
        reindex(agent)
        reindex(block)
    return {
        "policy": "zero_minimum_norm_unrecorded_velocity",
        "agent_angular_velocity": 0.0,
        "block_linear_velocity": [0.0, 0.0],
        "block_angular_velocity": 0.0,
        "physics_steps_after_completion": 0,
    }


def physical(task, state, goal):
    if task == "pusht":
        errors = pusht_state_errors(state, goal)
        errors["joint_position"] = float(np.linalg.norm(state[:4] - goal[:4]))
        errors["success"] = errors["joint_position"] < 20 and errors["block_angle"] < np.pi / 9
        # Dimensionless maximum constraint violation; success iff < 1.
        errors["physical_cost"] = max(errors["joint_position"] / 20, errors["block_angle"] / (np.pi / 9))
        return errors
    distance = float(np.linalg.norm(state[:2] - goal[:2]))
    return dict(success=distance < 16, agent_position=distance, physical_cost=distance / 16)


class Replay:
    def __init__(self, task, data):
        import gymnasium as gym
        import stable_worldmodel  # noqa

        self.task, self.data = task, data
        self.env = gym.make("swm/PushT-v1" if task == "pusht" else "swm/TwoRoom-v1", render_mode="rgb_array")
        self.key = "state" if task == "pusht" else "proprio"

    def reset(self, row):
        f = self.data
        seed, _ = canonical_reset_seed(int(f["seed"][row]) if "seed" in f else None, protocol_seed=3072, source_row=row)
        columns = [k for k in f if k.startswith("variation.")]
        options = (
            {
                "variation": [k[10:] for k in columns],
                "variation_values": {k[10:]: np.asarray(f[k][row]).tolist() for k in columns},
            }
            if columns
            else {}
        )
        self.env.reset(seed=seed, options=options)
        u = self.env.unwrapped
        state = np.asarray(f[self.key][row]).copy()
        self.goal = np.asarray(f[self.key][row + 25]).copy()
        u._set_state(state.copy())
        if self.task == "pusht":
            canonicalize_unrecorded_dynamics(u, state)
            u.latest_action = None
        u._set_goal_state(self.goal.copy())
        return np.asarray(self.env.render()).copy()

    def state(self):
        u = self.env.unwrapped
        return np.asarray(u._get_obs() if self.task == "pusht" else u._get_info()["proprio"]).copy()

    def run(self, row, actions):
        initial = self.reset(row)
        states, pixels = [], []
        for t, action in enumerate(actions):
            self.env.step(action)
            states.append(self.state())
            if (t + 1) % 5 == 0:
                pixels.append(np.asarray(self.env.render()).copy())
        return initial, np.stack(states), np.stack(pixels)
