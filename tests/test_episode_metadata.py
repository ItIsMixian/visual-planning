import numpy as np
from visual_planning.pusht_replay import episode_end_for_row


def test_episode_and_frame_metadata_agree():
    for row, end in [(0, 40), (39, 40), (40, 100), (99, 100)]:
        assert episode_end_for_row(row, [0, 40], [40, 60]) == end
        assert episode_end_for_row(row, np.repeat([0, 40], [40, 60]),
                                   np.repeat([40, 60], [40, 60])) == end


def test_outside_episode_is_rejected():
    for row in [-1, 100]:
        try:
            episode_end_for_row(row, [0, 40], [40, 60])
        except ValueError:
            continue
        raise AssertionError("invalid row accepted")
