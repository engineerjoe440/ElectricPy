"""Tests for passive electrical components."""

import pytest

from electricpy import passive


def test_vcap_charge_discharge_initial():
    """Validate vcap charge discharge initial behavior."""
    vs = 5
    assert passive.vcapcharge(0, vs, 1, 1) == 0
    assert passive.vcapdischarge(0, vs, 1, 1) == vs


def test_capbacktoback_vln():
    """Validate capbacktoback vln behavior."""
    imax, ifreq = passive.capbacktoback(1e-6, 1e-6, 1e-3, VLN=120)
    assert imax > 0
    assert ifreq > 0


def test_captransfer_validation():
    """Validate error handling for captransfer validation."""
    with pytest.raises(ValueError):
        passive.captransfer(1, 1, 1, 0, 0)


def test_captransfer_negative_time_raises():
    """Validate error handling for captransfer negative time raises."""
    with pytest.raises(ValueError):
        passive.captransfer(-1, 1, 1, 1, 1)


def test_capbacktoback_requires_voltage_input():
    """Validate error handling for capbacktoback requires voltage input."""
    with pytest.raises(ValueError):
        passive.capbacktoback(1e-6, 1e-6, 1e-3)


def test_farads_matches_formula():
    """Validate farads matches formula behavior."""
    var = 1000
    voltage = 120
    freq = 60
    capacitance = passive.farads(var, voltage, freq=freq)
    assert capacitance > 0


def test_vcapcharge_negative_time():
    """Validate vcapcharge negative time behavior."""
    with pytest.raises(ValueError):
        passive.vcapcharge(-1, 1, 1, 1)


def test_capenergy_matches_formula() -> None:
    """Capacitor energy should follow 1/2*C*V^2."""
    c_val = 2.0e-6
    voltage = 400.0
    expected = 0.5 * c_val * voltage * voltage
    assert passive.capenergy(c_val, voltage) == pytest.approx(expected, rel=1e-12)


def test_inductorenergy_matches_formula() -> None:
    """Inductor energy should follow 1/2*L*I^2."""
    inductance = 5.0e-3
    current = 12.0
    expected = 0.5 * inductance * current * current
    assert passive.inductorenergy(inductance, current) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("rms, energy", [(False, 0.0005), (True, 0.001)])
@pytest.mark.parametrize("return_energy", [False, True])
def test_timedischarge_initial_voltage_below_limit(
    rms: bool, energy: float, return_energy: bool
) -> None:
    """A capacitor already below the limit needs no discharge time."""
    result = passive.timedischarge(
        1.0, 2.0, 1e-3, 1.0, RMS=rms, Eremain=return_energy
    )
    expected = (0.0, energy) if return_energy else 0.0
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "initial, minimum, rms, time, energy",
    [(5.0, 5.0, False, 0.0, 12.5),
     (5.0, 3.0, False, 8.0, 4.5),
     (2.0, 2.5, True, 0.75, 3.25)],
)
def test_timedischarge_threshold_and_normal_discharge(
    initial: float, minimum: float, rms: bool, time: float, energy: float
) -> None:
    """Preserve the threshold and constant-power energy balance."""
    result = passive.timedischarge(
        initial, minimum, 1.0, 1.0, dt=0.25, RMS=rms, Eremain=True
    )
    assert result == pytest.approx((time, energy))
