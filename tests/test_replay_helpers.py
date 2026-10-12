from pathlib import Path

import numpy as np

from visual_planning.pusht_replay import (
    canonical_reset_seed,
    canonicalize_unrecorded_dynamics,
    eligible_planner_contexts,
    pusht_state_errors,
    select_unique_planner_contexts,
    wrapped_angle_error,
)


ROOT = Path(__file__).resolve().parents[1]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_push_planner_contexts_preserve_source_clip_index_space():
    contexts = eligible_planner_contexts(
        [40, 40],
        [0, 40],
        history_size=3,
        frameskip=5,
        goal_offset_steps=25,
    )
    np.testing.assert_array_equal(
        contexts.context_rows,
        np.array([10, 11, 12, 13, 14, 50, 51, 52, 53, 54]),
    )
    np.testing.assert_array_equal(
        contexts.metadata_episode_ids,
        np.array([0] * 5 + [1] * 5),
    )
    np.testing.assert_array_equal(
        contexts.source_clip_indices,
        np.array([0, 1, 2, 3, 4, 21, 22, 23, 24, 25]),
    )


def test_push_planner_contexts_deduplicate_rowwise_episode_metadata():
    lengths = np.full(80, 40)
    offsets = np.repeat([0, 40], 40)
    contexts = eligible_planner_contexts(
        lengths,
        offsets,
        history_size=3,
        frameskip=5,
        goal_offset_steps=25,
    )
    assert len(contexts.context_rows) == 10
    assert len(np.unique(contexts.context_rows)) == 10
    np.testing.assert_array_equal(
        contexts.metadata_episode_ids,
        np.array([0] * 5 + [40] * 5),
    )
    np.testing.assert_array_equal(
        contexts.source_clip_indices[-5:],
        np.arange(840, 845),
    )


def test_push_context_selection_is_seeded_unique_and_sorted():
    left = select_unique_planner_contexts(
        [80, 80],
        [0, 80],
        num_states=12,
        seed=3072,
        history_size=3,
        frameskip=5,
        goal_offset_steps=25,
    )
    right = select_unique_planner_contexts(
        [80, 80],
        [0, 80],
        num_states=12,
        seed=3072,
        history_size=3,
        frameskip=5,
        goal_offset_steps=25,
    )
    np.testing.assert_array_equal(left.context_rows, right.context_rows)
    assert np.all(np.diff(left.context_rows) > 0)


def test_push_state_errors_wrap_block_angle():
    predicted = np.array([1, 2, 3, 4, 2 * np.pi - 0.01, 5, 6])
    target = np.array([1, 2, 3, 4, 0.01, 5, 6])
    errors = pusht_state_errors(predicted, target)
    assert np.isclose(errors["block_angle"], 0.02)
    assert np.isclose(errors["state_l2"], 0.02)
    assert np.isclose(
        wrapped_angle_error(2 * np.pi - 0.01, 0.01), 0.02
    )


def test_push_hidden_state_completion_reapplies_pose_and_zeros_velocity():
    class Body:
        position = (99.0, 99.0)
        velocity = (8.0, 9.0)
        angle = 5.0
        angular_velocity = 7.0

    class Space:
        def __init__(self):
            self.reindexed = []

        def reindex_shapes_for_body(self, body):
            self.reindexed.append(body)

    class Env:
        def __init__(self):
            self.agent = Body()
            self.block = Body()
            self.space = Space()

    env = Env()
    audit = canonicalize_unrecorded_dynamics(
        env, [1, 2, 3, 4, 0.5, 6, 7]
    )
    assert env.agent.position == (1.0, 2.0)
    assert env.agent.velocity == (6.0, 7.0)
    assert env.agent.angular_velocity == 0.0
    assert env.block.position == (3.0, 4.0)
    assert env.block.angle == 0.5
    assert env.block.velocity == (0.0, 0.0)
    assert env.block.angular_velocity == 0.0
    assert env.space.reindexed == [env.agent, env.block]
    assert audit["physics_steps_after_completion"] == 0


def test_push_missing_source_seed_gets_stable_row_specific_completion():
    left = canonical_reset_seed(None, protocol_seed=3072, source_row=100)
    right = canonical_reset_seed(None, protocol_seed=3072, source_row=100)
    other = canonical_reset_seed(None, protocol_seed=3072, source_row=101)
    assert left == right
    assert left != other
    assert left[1] == "derived_from_protocol_seed_and_source_row"
    assert canonical_reset_seed(
        42, protocol_seed=3072, source_row=100
    ) == (42, "source_h5")


def test_push_pose_restore_with_real_offset_center_of_gravity():
    import pytest
    from types import SimpleNamespace
    pymunk = pytest.importorskip('pymunk')
    agent = pymunk.Body(1, 10)
    block = pymunk.Body(1, 10)
    block.center_of_gravity = (0, 10)
    block.position = (99, 99)
    block.angle = 2.0
    space = pymunk.Space()
    space.add(agent, block)
    env = SimpleNamespace(agent=agent, block=block, space=space)
    canonicalize_unrecorded_dynamics(env, [1, 2, 3, 4, .5, 6, 7])
    np.testing.assert_allclose(tuple(block.position), (3, 4), rtol=0, atol=1e-12)
    assert block.angle == .5


