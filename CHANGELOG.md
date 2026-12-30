# Changelog

This changelog summarizes the changes recorded in the Git history. Early
versions were not tagged consistently, so their dates and contents are based
on version updates and release commits. The history has no separate entries
for `0.1.0` or `0.1.3`.

The first version heading must match `VERSION` in `electricpy/version.py` for
the release workflow to proceed.

## [0.4.0] - 2026-12-29

### Added

- Added op-amp calculators for non-inverting, inverting, differential, and
  inverting-summing circuits.
- Added a voltage-drop calculator with support for different current types.
- Added inverse air-core inductor calculations.

### Fixed

- Corrected capacitor-discharge timing when the initial voltage is already
  below the requested limit; the calculated discharge time is zero.
- Fixed 555 astable frequency calculations and handling of an omitted low-time
  value in monostable calculations.
- Corrected the RMS branch of short-circuit current calculations and the return
  order for suspension-insulator calculations.
- Fixed phasor-plot legend iteration and line-width issues, and improved Bode
  plotting.

### Changed

- Improved geometry input validation, type handling, and documentation.
- Expanded tests across core calculation, plotting, and geometry modules.
- Updated the CI test matrix to Python 3.10–3.14. This changes the tested
  versions; the package metadata still declares `requires-python = ">=3.7"`.

## [0.3.0] - 2023-05-12

### Added

- Added voltage conversions among dBW, dBm, and watts.
- Added Zener-diode calculations and LM317 output-voltage calculations,
  including returning all possible values for the regulator formulas.
- Added computation and machine-related modules, examples, and expanded
  Newton–Raphson and cycle-time tests.
- Added Python 3.11 to the development/test configuration.

### Fixed

- Corrected cycle-time calculations and handling of invalid inputs.
- Fixed callable detection and several calculation, documentation, and test
  issues.

### Changed

- Moved simulation utilities into `sim` and thermal utilities into `thermal`;
  moved the power-triangle visualization into `visu`.
- Reorganized documentation and tests, and migrated the documentation build
  to MyST and Sphinx.

### Breaking changes

- Functions moved during module reorganization may need updated imports. In
  particular, check imports of simulation, thermal, and power-triangle
  visualization functions.

## [0.2.2] - 2022-05-06

### Added

- Added geometry helpers for points, lines, circles, and triangles, plus
  power-circle calculations.
- Added air-core inductor, parallel-plate-capacitance, and solenoid-inductance
  calculations.
- Added unit-test and coverage support for the expanded module set.
- Added Python 3.10 to the development/test configuration.

### Changed

- Split functionality into more focused modules and improved package imports.
- Improved plotting examples, documentation rendering, and cross-tool path
  handling.

## [0.2.1] - 2021-07-03

### Added

- Added suspension-insulator and LED-resistor calculations.
- Added wire-resistance calculations and a material-resistivity lookup table.
- Added installation and test support for the Python package.

### Fixed

- Corrected tap-changing-transformer and power-impedance calculations, along
  with several package initialization and documentation issues.

## [0.2.0] - 2021-01-28

### Added

- Added suspension-insulator calculations and additional electrical
  calculations requested in the project TODO list.
- Added package installation, pytest tests, and contribution guidance.

### Changed

- Refined package initialization and reorganized module imports.
- Expanded and cleaned up the project documentation and examples.

## [0.1.8] - 2020-09-30

### Added

- Added vector-array utilities and a voltage-alpha calculator.
- Added deprecation warnings for selected legacy behavior.

### Changed

- Updated `phaseline` defaults and refined `cprint` and phasor behavior.
- Reworked module loading and documentation structure.

### Breaking changes

- Submodules are no longer imported automatically from the package root.
  Import the required submodule explicitly.

## [0.1.7] - 2019-12-19

### Added

- Added synchronous-machine and additional induction-machine calculations.

### Fixed

- Corrected induction-machine and power-related calculations.

## [0.1.6] - 2019-12-11

### Added

- Added synchronous-machine calculations and additional induction-machine
  voltage-divider and slip functions.

### Fixed

- Corrected induction-machine slip calculations and related documentation.

## [0.1.5] - 2019-12-04

### Added

- Added field-oriented-control induction-machine calculations.

### Fixed

- Fixed complex composition behavior.

## [0.1.4] - 2019-12-02

### Fixed

- Corrected phasor-plot and FFT-plot behavior.

### Changed

- Updated documentation output and added a sitemap.

## [0.1.2] - 2019-12-02

### Added

- Added peak/RMS calculations, induction-machine torque and power functions,
  grounding-wire impedance, and transposition/GMD calculations.
- Expanded sequence-impedance calculations.

### Changed

- Updated the documentation site and its navigation.

## [0.1.1] - 2019-11-07

### Added

- Added power-flow validation, slack-bus refactoring, and least-squares
  fallback.
- Added transformer phase-shift and MVA calculations, frequency conversions,
  complex composition, and induction-machine equivalent-circuit calculations.

### Fixed

- Corrected power-flow equations and MVA scaling, and fixed phasor plotting.

## [0.0.6] - 2019-10-29

### Added

- Added Clarke and `abc`/`dq0` transformations, pole-open calculations, and
  thermal-time calculations.
- Added multi-bus power-flow calculations and examples.

### Fixed

- Corrected constants and two-phase open calculations.

## [0.0.5] - 2019-10-05

### Added

- Added simulation and thermal utilities, fault-calculation options, and
  sequence-conversion helpers.
- Added LaTeX formatting helpers and expanded engineering constants.

## [0.0.4] - 2019-09-16

### Added

- Added characteristic-impedance and power-impedance calculations.
- Added phase-reference and sequence-impedance options, plus additional
  phasor-formatting helpers.

### Fixed

- Corrected sequence conversions, phasor-line formatting, and power-impedance
  behavior.

## [0.0.3] - 2019-09-09

### Added

- Added characteristic-impedance and related transmission-line calculations.

## [0.0.2] - 2019-09-05

### Added

- Published the initial package with electrical calculators, constants,
  phasor and sequence conversions, fault calculations, FFT/harmonic analysis,
  Bode utilities, and transformer-protection calculations.

## [0.0.1] - 2019-08-06

### Added

- Established the initial ElectricPy package and electrical-calculation
  foundation.
