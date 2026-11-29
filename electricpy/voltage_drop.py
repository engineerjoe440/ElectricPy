"""Voltage drop conductor (IEC 60364-5-52, Annex G).

The same standard is published in Europe as HD 60364-5-52 and in France as
part of NF C 15-100.

The calculation depends on the type of current:

* DC:                    dU = 2 * rho * L * I / S
* AC mono- / bi-phase:   dU = 2 * I * L * (rho / S * cos(phi) + lambda * sin(phi))
* AC three-phase:        dU = sqrt(3) * I * L * (rho / S * cos(phi) + lambda * sin(phi))

with ``rho`` the resistivity at normal service temperature, ``lambda`` the
reactance per unit length, ``L`` the one-way length and ``S`` the section.

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from electricpy import STANDARD_SECTIONS, DEFAULT_REACTANCE

# Maximum voltage drop [%] between the origin of the installation and any
# load point (IEC 60364-5-52, table G.52.1).
MAX_DROP_PERCENT = {
    "public_lighting": 3.0,
    "public_other": 5.0,
    "private_lighting": 6.0,
    "private_other": 8.0,
}

# 1 ohm.m = 1 ohm.m^2/m = 1e6 ohm.mm^2/m
OHM_M_TO_OHM_MM2_PER_M = 1e6

# Ratio between the resistivity at normal service temperature and the
# resistivity at 20 degrees C (IEC 60364-5-52, Annex G).
SERVICE_TEMPERATURE_FACTOR = 1.25


class CurrentType(Enum):
    """Type of current of the circuit."""

    DC = "dc"
    AC_MONO_PHASE = "ac_mono_phase"
    AC_BI_PHASE = "ac_bi_phase"
    AC_THREE_PHASE = "ac_three_phase"

@dataclass(frozen=True)
class VoltageDrop:
    """Voltage drop of one circuit according to IEC 60364-5-52.

    Parameters
    ----------
    current : float
        Design current I_B [A].
    length : float
        One-way length of the cable [m].
    section : float
        Conductor cross-section [mm^2].
    voltage : float
        Nominal voltage of the circuit [V]: the voltage between the two
        conductors for DC, mono-phase (phase-neutral, e.g. 230 V) and bi-phase
        (phase-phase, e.g. 400 V) circuits, and the phase-to-phase voltage
        (e.g. 400 V) for a three-phase circuit.
    current_type : CurrentType
        DC, AC mono-phase, AC bi-phase or AC three-phase (default).
    material_resistivity : float
        Resistivity of the conductor material at 20 degrees C [ohm.m].
        Copper by default (1.7241e-8), aluminium is 2.8264e-8. The calculation
        converts it to ohm.mm^2/m and multiplies it by 1.25 to get the value
        at normal service temperature.
    power_factor : float
        cos(phi) of the load, between 0 (excluded) and 1. Ignored for DC.
    resistivity : float, optional
        Resistivity [ohm.mm^2/m] replacing the one computed from
        ``material_resistivity``. It is used as given, that is already at the
        service temperature: neither the unit conversion nor the 1.25 factor
        is applied to it.
    reactance : float, optional
        Reactance of the cable [ohm/m]. When omitted, 0.08 mohm/m
        (0.08e-3 ohm/m) is used for AC circuits, as the standard recommends.
        Always 0 for DC.

    Notes
    -----
    A bi-phase circuit (two phase conductors, no neutral) is calculated like a
    mono-phase one: the current flows through two conductors.
    A three-phase circuit where only one phase is loaded must be calculated
    as a mono-phase circuit. The load is assumed inductive (current lagging).
    This only checks the voltage drop criterion: the current-carrying capacity
    and the short-circuit withstand of the cable have to be verified
    separately.

    Examples
    --------
    Three-phase motor, 400 V, 32 A, cos(phi) = 0.85, 45 m of 6 mm^2 copper:

    >>> motor = VoltageDrop(
    ...     current=32, length=45, section=6, voltage=400, power_factor=0.85
    ... )
    >>> round(motor.voltage_drop, 2)  # V
    7.72
    >>> round(motor.voltage_drop_percent, 2)  # % of 400 V
    1.93
    >>> motor.is_within(5.0)  # limit for "other uses", public LV supply
    True

    How long can the cable be, and what section does the 5 % limit require?

    >>> round(motor.max_length(5.0), 1)  # m
    116.6
    >>> motor.recommended_section(5.0)  # mm^2, next standard section
    2.5

    Mono-phase lighting circuit, 230 V, 10 A, 30 m of 1.5 mm^2, 3 % limit:

    >>> lamp = VoltageDrop(
    ...     current=10, length=30, section=1.5, voltage=230,
    ...     current_type=CurrentType.AC_MONO_PHASE,
    ... )
    >>> round(lamp.voltage_drop_percent, 2)
    3.75
    >>> lamp.is_within(3.0)
    False
    >>> lamp.recommended_section(3.0)
    2.5

    DC circuit (24 V, 1.5 mm^2, 30 m, 10 A):

    >>> dc = VoltageDrop(10, 30, 1.5, 24, current_type=CurrentType.DC)
    >>> round(dc.voltage_drop, 3)
    8.62
    >>> dc.is_within(5.0)
    False
    """

    current: float
    length: float
    section: float
    voltage: float
    current_type: CurrentType = CurrentType.AC_THREE_PHASE
    material_resistivity: float = 1.7241e-8 # rho_20 [ohm.m]
    power_factor: float = 1.0
    resistivity: Optional[float] = None  # rho [ohm.mm^2/m]
    reactance: Optional[float] = None  # lambda [ohm/m]

    def __post_init__(self):
        """Check that the parameters are physically meaningful."""
        for name in ("current", "length", "section", "voltage"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be strictly positive")

        if self.material_resistivity <= 0:
            raise ValueError("material_resistivity must be strictly positive")

        if not 0 < self.power_factor <= 1:
            raise ValueError("power_factor must be in ]0, 1]")

        if self.resistivity is not None and self.resistivity <= 0:
            raise ValueError("resistivity must be strictly positive")

        if self.reactance is not None and self.reactance < 0:
            raise ValueError("reactance cannot be negative")

    @property
    def _factor(self) -> float:
        """Return the multiplier of the formula (2 or sqrt(3))."""
        if self.current_type is CurrentType.AC_THREE_PHASE:
            return math.sqrt(3)

        # DC, mono-phase and bi-phase: outward and return conductors.
        return 2.0

    @property
    def _cos_phi(self) -> float:
        """Return cos(phi), always 1 for DC."""
        if self.current_type is CurrentType.DC:
            return 1.0
        return self.power_factor

    @property
    def _sin_phi(self) -> float:
        """Return sin(phi), always 0 for DC."""
        if self.current_type is CurrentType.DC:
            return 0.0
        return math.sqrt(1 - self.power_factor ** 2)

    @property
    def _rho_20(self):
        """Return the resistivity of the material at 20 degrees C [ohm.mm^2/m]."""
        return self.material_resistivity * OHM_M_TO_OHM_MM2_PER_M  # × 1e6

    @property
    def _rho(self):
        """Return the resistivity used, at service temperature [ohm.mm^2/m]."""
        if self.resistivity is not None:
            return self.resistivity
        return self._rho_20 * SERVICE_TEMPERATURE_FACTOR  # × 1.25

    @property
    def _lambda(self) -> float:
        """Return the reactance per metre used [ohm/m]."""
        if self.current_type is CurrentType.DC:
            return 0.0
        if self.reactance is not None:
            return self.reactance
        return DEFAULT_REACTANCE

    def _cable_resistance(
        self, length: Optional[float] = None, section: Optional[float] = None
    ) -> float:
        """Return the resistance of ONE conductor [ohm]: R = rho * L / S.

        ``length`` and ``section`` default to those of the circuit.
        """
        length = self.length if length is None else length
        section = self.section if section is None else section
        return self._rho * (length / section)

    def _cable_reactance(self, length: Optional[float] = None) -> float:
        """Return the reactance of ONE conductor [ohm]: X = lambda * L.

        ``length`` defaults to the length of the circuit.
        """
        length = self.length if length is None else length
        return self._lambda * length

    def _equivalent_resistance(self) -> float:
        """Return k * (R * cos(phi) + X * sin(phi)) [ohm].

        k is 2 (DC, mono-phase, bi-phase) or sqrt(3) (three-phase).
        """
        return self._factor * (
            self._cable_resistance() * self._cos_phi
            + self._cable_reactance() * self._sin_phi
        )

    @property
    def voltage_drop(self) -> float:
        """Return the voltage drop in volts."""
        return self.current * self._equivalent_resistance()

    @property
    def voltage_drop_percent(self) -> float:
        """Return the voltage drop in percent of the nominal voltage."""
        return 100 * self.voltage_drop / self.voltage

    @property
    def voltage_at_load(self) -> float:
        """Return the voltage left at the end of the cable [V]."""
        return self.voltage - self.voltage_drop

    def is_within(self, max_percent: float) -> bool:
        """Return True if the voltage drop does not exceed ``max_percent``."""
        return self.voltage_drop_percent <= max_percent

    def max_length(self, max_percent: float) -> float:
        """Return the longest cable [m] keeping the drop under ``max_percent``.

        Examples
        --------
        >>> vd = VoltageDrop(current=20, length=10, section=2.5, voltage=400)
        >>> int(vd.max_length(5.0))
        66
        """
        max_volts = max_percent / 100 * self.voltage
        per_metre = (
            self._cable_resistance(length=1) * self._cos_phi
            + self._cable_reactance(length=1) * self._sin_phi
        )
        return max_volts / (self._factor * self.current * per_metre)

    def min_section(self, max_percent: float) -> float:
        """Return the smallest section [mm^2] keeping the drop under the limit.

        The section stored in the object is ignored. The result is not rounded
        to a commercial section, see :meth:`recommended_section`.

        Examples
        --------
        >>> vd = VoltageDrop(current=20, length=50, section=1.5, voltage=400)
        >>> round(vd.min_section(5.0), 2)
        1.87
        """
        max_volts = max_percent / 100 * self.voltage
        reactive = (
            self._factor * self.current * self._cable_reactance() * self._sin_phi
        )
        available = max_volts - reactive
        if available <= 0:
            raise ValueError(
                "the reactance alone exceeds the limit, no section can fit"
            )
        # R * S does not depend on the section: it is R computed for S = 1 mm^2.
        resistive = (
            self._factor * self.current * self._cos_phi
            * self._cable_resistance(section=1)
        )
        return resistive / available

    def recommended_section(self, max_percent: float) -> float:
        """Return the smallest standard section [mm^2] meeting the drop limit.

        Examples
        --------
        >>> vd = VoltageDrop(current=20, length=50, section=1.5, voltage=400)
        >>> vd.recommended_section(5.0)
        2.5
        """
        needed = self.min_section(max_percent)
        for section in STANDARD_SECTIONS:
            if section >= needed:
                return section
        raise ValueError(f"no standard section is large enough ({needed:.0f} mm^2)")