from types import SimpleNamespace

import numpy as np
import pytest

from sim.replay import EpisodeBuffer
from sim.runner import SimConfig


def make_buffer(length, interval, agents=2):
    cfg = SimConfig(gpu=False, n_agents=agents, replay_interval=interval, replay_length=length)
    calls = []
    brain = SimpleNamespace(spk=np.zeros((agents, 1), np.int32),
                            replay=lambda frames, dopamine: calls.append((frames.copy(), dopamine.copy())))
    return EpisodeBuffer(SimpleNamespace(cfg=cfg, brain=brain, xp=np)), brain, calls


def record(buffer, brain, step, event, death=False):
    brain.spk[:, 0] = np.arange(len(brain.spk)) * 100 + step
    info = {"food": np.array([event, False]), "poison": np.array([False, event]),
            "died": np.array([death, death])}
    buffer.record(brain, info, np.array([80, -127]))


def test_replay_crosses_windows_and_pairs_the_correct_outcomes():
    buffer, brain, calls = make_buffer(4, 3)
    for step in range(1, 7):
        record(buffer, brain, step, step == 5)
    assert len(calls) == buffer.batches == 1
    frames, dopamine = calls[0]
    for agent, reward in enumerate(dopamine):
        offset = 0 if reward == 80 else 100
        np.testing.assert_array_equal(frames[:, agent, 0], np.arange(2, 6) + offset)
    assert sorted(dopamine) == [-127, 80]


def test_replay_excludes_short_lives_and_does_not_include_new_life():
    buffer, brain, calls = make_buffer(3, 4)
    for step in range(1, 9):
        record(buffer, brain, step, step in (1, 4, 5, 6), death=step == 4)
    assert len(calls) == 1
    assert np.all(calls[0][0][-1, :, 0] % 100 == 4)


def test_replay_resamples_a_single_event():
    buffer, brain, calls = make_buffer(2, 2)
    record(buffer, brain, 1, False)
    buffer.record(brain, {"food": np.array([1, 0]), "poison": np.zeros(2), "died": np.zeros(2)},
                  np.array([55, 10]))
    assert buffer.replayed == 2
    assert np.all(calls[0][1] == 55)


def test_invalid_episode_length_is_rejected():
    with pytest.raises(ValueError):
        make_buffer(1, 3)
