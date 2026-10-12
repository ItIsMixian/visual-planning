"""Pure helpers for PushT planner-landscape sidecar generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def episode_end_for_row(row, offsets, lengths):
    """Locate a frame in episode-level or repeated per-frame metadata."""
    offsets = np.asarray(offsets, dtype=np.int64).reshape(-1)
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    if offsets.size == 0 or offsets.shape != lengths.shape:
        raise ValueError("invalid episode metadata")
    starts, first = np.unique(offsets, return_index=True)
    index = np.searchsorted(starts, row, side="right") - 1
    if index < 0:
        raise ValueError("row outside episodes")
    end = int(starts[index] + lengths[first[index]])
    if row >= end:
        raise ValueError("row outside episodes")
    return end


@dataclass(frozen=True)
class PushTPlannerContexts:
    """Deterministic unique physical contexts and source-dataset clip IDs."""

    context_rows: np.ndarray
    metadata_episode_ids: np.ndarray
    physical_episode_ids: np.ndarray
    source_clip_indices: np.ndarray


def canonical_reset_seed(
    source_seed: int | None, *, protocol_seed: int, source_row: int
) -> tuple[int, str]:
    """Return the source seed or a deterministic row-specific completion."""

    if source_seed is not None:
        return int(source_seed), "source_h5"
    generated = np.random.SeedSequence(
        [int(protocol_seed), int(source_row)]
    ).generate_state(1, dtype=np.uint32)
    return int(generated[0]), "derived_from_protocol_seed_and_source_row"


def eligible_planner_contexts(
    episode_lengths,
    episode_offsets,
    *,
    history_size: int,
    frameskip: int,
    goal_offset_steps: int,
) -> PushTPlannerContexts:
    """Enumerate contexts valid for both training and the future-goal window.

    Historical datasets may repeat ``ep_len``/``ep_offset`` once per row.
    Physical contexts are deduplicated by episode offset, while
    ``source_clip_indices`` remain in the exact flattened index space used by
    stable-worldmodel's HDF5Dataset. This lets planner groups inherit the
    ordinary expert train/validation split without leakage.
    """

    lengths = np.asarray(episode_lengths, dtype=np.int64).reshape(-1)
    offsets = np.asarray(episode_offsets, dtype=np.int64).reshape(-1)
    if lengths.shape != offsets.shape or lengths.size == 0:
        raise ValueError("episode lengths and offsets must be matching vectors")
    if int(history_size) < 1 or int(frameskip) < 1:
        raise ValueError("history_size and frameskip must be positive")
    if int(goal_offset_steps) < 1:
        raise ValueError("goal_offset_steps must be positive")

    span = (int(history_size) + 1) * int(frameskip)
    history_offset = (int(history_size) - 1) * int(frameskip)
    clip_counts = np.maximum(lengths - span + 1, 0)
    clip_prefix = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(clip_counts, dtype=np.int64))
    )

    unique_offsets, first_metadata_ids = np.unique(offsets, return_index=True)
    order = np.argsort(unique_offsets, kind="stable")
    unique_offsets = unique_offsets[order]
    first_metadata_ids = first_metadata_ids[order]

    rows: list[np.ndarray] = []
    metadata_ids: list[np.ndarray] = []
    physical_ids: list[np.ndarray] = []
    source_indices: list[np.ndarray] = []
    for physical_id, (offset, metadata_id) in enumerate(
        zip(unique_offsets, first_metadata_ids)
    ):
        metadata_id = int(metadata_id)
        length = int(lengths[metadata_id])
        max_start = min(
            length - span,
            length - 1 - history_offset - int(goal_offset_steps),
        )
        if max_start < 0:
            continue
        starts = np.arange(max_start + 1, dtype=np.int64)
        rows.append(int(offset) + starts + history_offset)
        metadata_ids.append(
            np.full(starts.shape, metadata_id, dtype=np.int64)
        )
        physical_ids.append(
            np.full(starts.shape, physical_id, dtype=np.int64)
        )
        source_indices.append(clip_prefix[metadata_id] + starts)

    if not rows:
        raise ValueError("no PushT contexts satisfy the clip and goal windows")

    result = PushTPlannerContexts(
        context_rows=np.concatenate(rows),
        metadata_episode_ids=np.concatenate(metadata_ids),
        physical_episode_ids=np.concatenate(physical_ids),
        source_clip_indices=np.concatenate(source_indices),
    )
    if len(np.unique(result.context_rows)) != len(result.context_rows):
        raise RuntimeError("physical PushT context enumeration contains duplicates")
    return result


def select_unique_planner_contexts(
    episode_lengths,
    episode_offsets,
    *,
    num_states: int,
    seed: int,
    history_size: int,
    frameskip: int,
    goal_offset_steps: int,
) -> PushTPlannerContexts:
    """Select a seeded, sorted subset of unique eligible contexts."""

    eligible = eligible_planner_contexts(
        episode_lengths,
        episode_offsets,
        history_size=history_size,
        frameskip=frameskip,
        goal_offset_steps=goal_offset_steps,
    )
    count = int(num_states)
    if count < 1 or count > len(eligible.context_rows):
        raise ValueError(
            f"requested {count} states but {len(eligible.context_rows)} "
            "are eligible"
        )
    indices = np.sort(
        np.random.default_rng(int(seed)).choice(
            len(eligible.context_rows), size=count, replace=False
        )
    )
    return PushTPlannerContexts(
        context_rows=eligible.context_rows[indices],
        metadata_episode_ids=eligible.metadata_episode_ids[indices],
        physical_episode_ids=eligible.physical_episode_ids[indices],
        source_clip_indices=eligible.source_clip_indices[indices],
    )


def wrapped_angle_error(left: float, right: float) -> float:
    """Absolute circular distance in radians."""

    delta = (float(left) - float(right) + np.pi) % (2 * np.pi) - np.pi
    return float(abs(delta))


def pusht_state_errors(predicted, target) -> dict[str, float]:
    """Return interpretable PushT state errors without hiding angle wrap."""

    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if predicted.shape != (7,) or target.shape != (7,):
        raise ValueError("PushT state must contain seven values")
    residual = predicted - target
    residual[4] = (
        residual[4] + np.pi
    ) % (2 * np.pi) - np.pi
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
