"""Tests for mathematical utilities."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from electricpy import math as epmath


def test_gaussian_at_zero():
    """Validate gaussian at zero behavior."""
    expected = 1 / np.sqrt(2 * np.pi)
    assert_allclose(epmath.gaussian(0, mu=0, sigma=1), expected)


def test_gausdist_midpoint():
    """Validate gausdist midpoint behavior."""
    assert_allclose(epmath.gausdist(0, mu=0, sigma=1), 0.5, atol=1e-6)


def test_step_function():
    """Validate step function behavior."""
    data = np.array([-1.0, 0.0, 1.0])
    assert_allclose(epmath.step(data), np.array([0.0, 1.0, 1.0]))


def test_gaussian_sigma_zero():
    """Validate gaussian sigma zero behavior."""
    with pytest.raises(ValueError):
        epmath.gaussian(0, sigma=0)


def test_funcrms_validation():
    """Validate error handling for funcrms validation."""
    with pytest.raises(ValueError):
        epmath.funcrms(lambda x: x, T=0)


def test_rfft_default_resample_keeps_one_hertz_bins():
    """Validate that the default resampling returns bins 1 Hz apart."""
    dt = 0.001
    time = np.arange(0, 2, dt)
    signal = np.sin(2 * np.pi * 5 * time)
    result = epmath.rfft(signal, dt=dt)
    assert len(result) == 501
    assert np.argmax(result) == 5
    assert_allclose(result[5], len(time) / 2)


def test_rfft_integer_resample():
    """Validate that an integer keeps every n-th bin."""
    signal = np.random.default_rng(0).normal(size=100)
    full = epmath.rfft(signal, resample=False)
    assert_allclose(full, np.abs(np.fft.rfft(signal)))
    assert_allclose(epmath.rfft(signal, resample=1), full)
    assert_allclose(epmath.rfft(signal, resample=5), full[::5])


def test_rfft_signal_shorter_than_one_second():
    """Validate that a short signal keeps every bin."""
    signal = np.ones(50)
    assert_allclose(epmath.rfft(signal, dt=0.01), epmath.rfft(signal, resample=False))


def test_rfft_invalid_resample():
    """Validate error handling for a resampling rate below one."""
    with pytest.raises(ValueError):
        epmath.rfft(np.ones(10), resample=-2)
