"""Tests for action_space and state_space utilities."""

import numpy as np
import pytest

from dvfs_rl.utils.action_space import ActionSpace, DCVSAction
from dvfs_rl.utils.state_space import StateSpace, STATE_COLUMNS, GPU_FREQ_STEPS_HZ


class TestActionSpace:
    def test_load_default(self):
        space = ActionSpace()
        assert len(space) == 192

    def test_getitem(self):
        space = ActionSpace()
        action = space[0]
        assert isinstance(action, DCVSAction)
        assert action.action_id == 0

    def test_find_returns_matching_action(self):
        space = ActionSpace()
        action = space[5]
        found = space.find(
            action.first_step_down,
            action.penalty_down,
            action.penalty_up,
            action.strict_frame,
        )
        assert len(found) == 1
        assert found[0].action_id == 5

    def test_find_returns_empty_for_missing(self):
        space = ActionSpace()
        assert space.find(999, 999, 999, 999) == []

    def test_params_to_id_roundtrip(self):
        space = ActionSpace()
        for i in range(0, 192, 20):
            a = space[i]
            assert space.params_to_id(a.first_step_down, a.penalty_down, a.penalty_up, a.strict_frame) == i

    def test_as_vector(self):
        space = ActionSpace()
        vec = space[0].as_vector()
        assert len(vec) == 4


class TestStateSpace:
    def test_dim(self):
        ss = StateSpace()
        assert ss.dim == len(STATE_COLUMNS)
        assert ss.dim == 18

    def test_extract(self):
        ss = StateSpace()
        row = {col: "1.0" for col in STATE_COLUMNS}
        obs = ss.extract(row)
        assert obs.shape == (18,)
        assert obs.dtype == np.float32

    def test_normalize_minmax(self):
        ss = StateSpace()
        obs = np.array([525_000_000, 50, 1_200_000, 1_800_000,
                        33.3, 0, 2500, 1500, 12, 5,
                        20, 30, 40, 50, 60, 70, 80, 90], dtype=np.float32)
        normed = ss.normalize_minmax(obs)
        assert normed.shape == (18,)
        assert normed.min() >= 0.0
        assert normed.max() <= 1.0

    def test_snap_gpu_freq(self):
        snapped = StateSpace.snap_gpu_freq_hz(500_000_000)
        assert snapped in GPU_FREQ_STEPS_HZ

    def test_fps_from_duration(self):
        fps = StateSpace.fps_from_duration_ms(33.33)
        assert abs(fps - 30.0) < 0.1
