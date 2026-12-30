"""Tests of the voltage drop calculation (IEC 60364-5-52)."""

import math

import pytest

from electricpy.voltage_drop import (
    OHM_M_TO_OHM_MM2_PER_M,
    SERVICE_TEMPERATURE_FACTOR,
    CurrentType,
    VoltageDrop,
)

COPPER = 1.7241e-8
ALUMINIUM = 2.8264e-8

# resistivity of copper at service temperature [ohm.mm^2/m]: about 0.021552
RHO_CU = COPPER * OHM_M_TO_OHM_MM2_PER_M * SERVICE_TEMPERATURE_FACTOR

def test_three_phase_copper_unity_power_factor():
    """Check three-phase copper voltage drop at unity power factor."""
    # rho = 1.25 / 58 = 0.021552 ; R = rho * 50 / 2.5 = 0.43103 ohm
    # dU = sqrt(3) * 20 * 0.43103 = 14.931 V
    vd = VoltageDrop(current=20, length=50, section=2.5, voltage=400)
    assert vd.voltage_drop == pytest.approx(14.931, rel=1e-3)
    assert vd.voltage_drop_percent == pytest.approx(3.733, rel=1e-3)


def test_single_phase_with_reactance():
    """Include reactance in single-phase voltage drop."""
    # R = 0.021552 * 20 / 2.5 = 0.172414 ohm, X = 0.0016 ohm
    # cos = 0.8, sin = 0.6 : dU = 2 * 16 * (0.172414 * 0.8 + 0.0016 * 0.6)
    vd = VoltageDrop(
        current=16,
        length=20,
        section=2.5,
        voltage=230,
        current_type=CurrentType.AC_MONO_PHASE,
        power_factor=0.8,
    )
    expected = 2 * 16 * (RHO_CU * 20 / 2.5 * 0.8 + 0.08e-3 * 20 * 0.6)
    assert vd.voltage_drop == pytest.approx(expected, rel=1e-9)
    assert vd.voltage_drop == pytest.approx(4.4445, rel=1e-3)


def test_dc_ignores_power_factor_and_reactance():
    """Exclude power factor and reactance from DC voltage drop."""
    # dU = 2 * (1.25 / 58) * 30 * 10 / 1.5 = 8.621 V
    vd = VoltageDrop(
        10, 30, 1.5, 24, current_type=CurrentType.DC, power_factor=0.5
    )
    assert vd.voltage_drop == pytest.approx(8.621, rel=1e-3)
    assert vd.voltage_at_load == pytest.approx(24 - 8.621, rel=1e-3)


def test_aluminium_is_worse_than_copper():
    """Compare aluminium and copper voltage drops."""
    cu = VoltageDrop(20, 50, 2.5, 400, material_resistivity=COPPER)
    al = VoltageDrop(20, 50, 2.5, 400, material_resistivity=ALUMINIUM)
    assert al.voltage_drop == pytest.approx(cu.voltage_drop * ALUMINIUM / COPPER)


def test_three_phase_is_sqrt3_over_2_of_single_phase():
    """Compare three-phase and single-phase voltage drops."""
    three = VoltageDrop(20, 50, 2.5, 400)
    single = VoltageDrop(
        20, 50, 2.5, 400, current_type=CurrentType.AC_MONO_PHASE
    )
    assert three.voltage_drop == pytest.approx(
        single.voltage_drop * math.sqrt(3) / 2
    )


def test_max_length_gives_exactly_the_limit():
    """Check the maximum length at a given voltage-drop limit."""
    vd = VoltageDrop(current=20, length=10, section=2.5, voltage=400)
    longest = vd.max_length(5.0)
    check = VoltageDrop(current=20, length=longest, section=2.5, voltage=400)
    assert check.voltage_drop_percent == pytest.approx(5.0)


def test_min_section_gives_exactly_the_limit():
    """Check the minimum section at a given voltage-drop limit."""
    vd = VoltageDrop(
        current=32, length=80, section=6, voltage=230,
        current_type=CurrentType.AC_MONO_PHASE, power_factor=0.85,
    )
    needed = vd.min_section(5.0)
    check = VoltageDrop(
        current=32, length=80, section=needed, voltage=230,
        current_type=CurrentType.AC_MONO_PHASE, power_factor=0.85,
    )
    assert check.voltage_drop_percent == pytest.approx(5.0)


def test_recommended_section_is_a_standard_section():
    """Check that the recommended section is a standard size."""
    vd = VoltageDrop(current=20, length=50, section=1.5, voltage=400)
    assert vd.recommended_section(5.0) == 2.5


def test_recommended_section_too_large_raises():
    """Reject requirements exceeding the largest standard section."""
    vd = VoltageDrop(current=1000, length=2000, section=1.5, voltage=400)
    with pytest.raises(ValueError):
        vd.recommended_section(5.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"current": 0},
        {"length": -1},
        {"section": 0},
        {"voltage": 0},
        {"power_factor": 0},
        {"power_factor": 1.2},
        {"material_resistivity": 0},
        {"resistivity": -0.01},
        {"reactance": -1e-4},
    ],
)
def test_invalid_parameters_raise(kwargs):
    """Reject invalid voltage-drop parameters."""
    params = {"current": 10, "length": 10, "section": 2.5, "voltage": 230}
    params.update(kwargs)
    with pytest.raises(ValueError):
        VoltageDrop(**params)


def test_bi_phase_is_calculated_like_mono_phase():
    """Compare bi-phase and single-phase voltage drops."""
    # Two phase conductors, 400 V between them: dU = 2 * 16 * 0.172414 = 5.517 V
    bi = VoltageDrop(
        16, 20, 2.5, 400, current_type=CurrentType.AC_BI_PHASE
    )
    mono = VoltageDrop(
        16, 20, 2.5, 400, current_type=CurrentType.AC_MONO_PHASE
    )
    assert bi.voltage_drop == pytest.approx(5.517, rel=1e-3)
    assert bi.voltage_drop == pytest.approx(mono.voltage_drop)
    assert bi.voltage_drop_percent == pytest.approx(1.379, rel=1e-3)


def test_user_resistivity_is_used_as_given():
    """Use supplied resistivity without a temperature adjustment."""
    # a user-supplied resistivity is not multiplied by the 1.25 factor
    vd = VoltageDrop(20, 50, 2.5, 400, resistivity=0.0225)
    assert vd.voltage_drop == pytest.approx(15.588, rel=1e-3)


def test_service_resistivity_is_1_25_times_the_20_degree_one():
    """Check the service-temperature resistivity factor."""
    vd = VoltageDrop(20, 50, 2.5, 400)
    assert vd._rho == pytest.approx(vd._rho_20 * 1.25)
