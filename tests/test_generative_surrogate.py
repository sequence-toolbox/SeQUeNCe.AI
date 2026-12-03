"""Data conversion checks that do not initialize Julia."""
import h5py
import numpy as np
import pytest

from sequenceai.generative_surrogate import read_data, evaluate_samples


def write_log(path, times, state):
    with h5py.File(path, 'w') as file:
        file.create_dataset('qnet/simulation_log/time', data=times)
        file.create_dataset('qnet/simulation_log/state', data=state)


def test_sequence_data_retains_pairs_and_units(tmp_path):
    path = tmp_path / 'sequence.h5'
    write_log(path, [10, 20, 30], [0.8, 0.9, 0.95])
    np.testing.assert_allclose(read_data([path], 'sequence'), [[10, 20, 30], [0.8, 0.9, 0.95]])


def test_qsavory_interarrival_times_are_differenced_per_file(tmp_path):
    for i in range(2):
        write_log(tmp_path / f'{i}.h5', [1, 3, 6], [[0.1, 0.7], [0.2, 0.8], [0.3, 0.9]])
    np.testing.assert_allclose(read_data([tmp_path], 'qsavory'), [[2, 3, 2, 3], [0.8, 0.9, 0.8, 0.9]])


def test_invalid_fidelity_rejected(tmp_path):
    path = tmp_path / 'invalid.h5'
    write_log(path, [1, 2], [0.9, 1.5])
    with pytest.raises(ValueError, match='fidelity'):
        read_data([path], 'sequence')


def test_identical_samples_have_zero_distance():
    data = np.array([[1, 2, 3], [0.8, 0.9, 0.95]])
    assert evaluate_samples(data, data) == {
        'time': {'ks': 0.0, 'wasserstein': 0.0},
        'observable': {'ks': 0.0, 'wasserstein': 0.0},
    }
