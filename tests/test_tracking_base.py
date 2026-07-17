import numpy as np
from velocv.tracking.base import FakeTracker


def test_fake_tracker_returns_given_masks():
    masks = [np.zeros((10, 10), bool) for _ in range(3)]
    masks[1][4:6, 4:6] = True
    out = FakeTracker(masks).track([np.zeros((10, 10, 3), np.uint8)] * 3,
                                   box=(4, 4, 2, 2), prompt_frame_idx=0)
    assert len(out) == 3 and out[1].sum() == 4
