################################################################################
"""
Functions for Operational Amplifiers (OpAmps).

>>> from electricpy import opamp
"""

################################################################################
# Potential enhancement: add gain equations.


def non_inverting(Vin=None, Vout=None, Rg=None, Rf=None):
    r"""
    Non-Inverting Op-Amp Solver.

    This function will accept three variables for the non-inverting operational
    amplifier (op-amp) circuit output voltage formula and will solve for the
    fourth value. All inputs default to `None`, to solve for any value, do not
    declare it as an argument and set all other inputs.

    .. math:: V_{out} = \\frac{V_{in}(R_g+R_f)}{Rg}

    .. image:: https://www.basictables.com/media/non-inverting-opamp-circuit.png

    Examples
    --------
    >>> from electricpy.opamp import non_inverting
    >>> non_inverting(Vin=5, Rg=15, Rf=10) # Solve for Vout
    8.333333333333334
    >>> non_inverting(Vin=5, Vout=8.333, Rg=15) # Solve for Rf
    9.999000000000002

    Parameters
    ----------
    Vin:    [int, float]
            Input voltage, in volts. Default is None.
    Vout:   [int, float]
            Output voltage, in volts. Default is None.
    Rg:     [int, float]
            Ground resistor value, in ohms. Default is None.
    Rf:     [int, float]
            Feedback resistor value, in ohms. Default is None.

    Returns
    -------
    float:  This function will return the unknown variable from the previously described set of variables.
    """
    # Check if exactly one input is None
    if [Vin, Vout, Rg, Rf].count(None) != 1:
        raise ValueError("Exactly one input should be None")

    if Rg is not None and Rg < 0:
        raise ValueError("Rg must be positive")

    if Rf is not None and Rf < 0:
        raise ValueError("Rf must be positive")

    if Vin is None:
        try:
            Vin = (Vout * Rg) / (Rg + Rf)
        except ZeroDivisionError as exc:
            raise ValueError("Rg+Rf should be non-zero") from exc
        return Vin

    if Vout is None:
        try:
            Vout = Vin * (Rg + Rf) / Rg
        except ZeroDivisionError as exc:
            raise ValueError("Rg should be non-zero") from exc
        return Vout

    if Rg is None:
        try:
            Rg = (Vin * Rf) / (Vout - Vin)
        except ZeroDivisionError as exc:
            raise ValueError("Vout should not equal Vin") from exc
        return Rg

    if Rf is None:
        try:
            Rf = ((Vout * Rg) / Vin) - Rg
        except ZeroDivisionError as exc:
            raise ValueError("Vin should be non-zero") from exc
        return Rf

    raise ValueError("Exactly one input should be None")


def inverting(Vin=None, Vout=None, Rin=None, Rf=None):
    r"""
    Inverting Op-Amp Solver.

    This function will accept three variables for the inverting operational
    amplifier (op-amp) circuit output voltage formula and will solve for the
    fourth value. All inputs default to `None`, to solve for any value, do not
    declare it as an argument and set all other inputs.

    .. math:: V_{out} = -\\frac{V_{in}\\cdot R_f}{R_{in}}

    .. image:: https://www.basictables.com/media/inverting-opamp-circuit.png

    Examples
    --------
    >>> from electricpy.opamp import inverting
    >>> inverting(Vin=5, Rin=10, Rf=15) # Solve for Vout
    -7.5
    >>> inverting(Vin=5, Vout=-7.5, Rin=10) # Solve for Rf
    15.0

    Parameters
    ----------
    Vin:    [int, float]
            Input voltage, in volts. Default is None.
    Vout:   [int, float]
            Output voltage, in volts. Default is None.
    Rin:    [int, float]
            Input resistor value, in ohms. Default is None.
    Rf:     [int, float]
            Feedback resistor value, in ohms. Default is None.

    Returns
    -------
    float:  This function will return the unknown variable from the previously described set of variables.
    """
    # Check if exactly one input is None
    if [Vin, Vout, Rin, Rf].count(None) != 1:
        raise ValueError("Exactly one input should be None")

    if Rin is not None and Rin < 0:
        raise ValueError("Rin must be positive")

    if Rf is not None and Rf < 0:
        raise ValueError("Rf must be positive")

    if Vin is None:
        try:
            Vin = -(Vout * Rin) / Rf
        except ZeroDivisionError as exc:
            raise ValueError("Rf should be non-zero") from exc
        return Vin

    if Vout is None:
        try:
            Vout = -(Vin * Rf) / Rin
        except ZeroDivisionError as exc:
            raise ValueError("Rin should be non-zero") from exc
        return Vout

    if Rin is None:
        try:
            Rin = -(Vin * Rf) / Vout
        except ZeroDivisionError as exc:
            raise ValueError("Vout should be non-zero") from exc
        return Rin

    if Rf is None:
        try:
            Rf = -(Vout * Rin) / Vin
        except ZeroDivisionError as exc:
            raise ValueError("Vin should be non-zero") from exc
        return Rf

    raise ValueError("Exactly one input should be None")


def differential(
    V1=None,
    V2=None,
    Vout=None,
    R1=None,
    R2=None,
    Rf=None,
    Rg=None,
):
    r"""
    Differential Op-Amp Solver.

    This function will accept six variables for the differential operational
    amplifier (op-amp) circuit output voltage formula and will solve for the
    seventh value. All inputs default to `None`, to solve for any value, do not
    declare it as an argument and set all other inputs.

    .. math:: V_{out} =-V_1 \\frac{R_f}{R_1}+V_2\\frac{R_g}{R_2+R_g}\\cdot \\frac{R_1+R_f}{R_1}

    .. image:: https://www.basictables.com/media/differential-opamp-circuit.png

    Examples
    --------
    >>> from electricpy.opamp import differential
    >>> differential(V1=10, V2=15, R1=10, R2=10, Rf=20 , Rg=3) # Solve for Vout
    -9.615384615384615
    >>> differential(V1=10, V2=15, Vout=-9.615, R1=10, R2=10, Rg=3) # Solve for Rf
    19.999411764705883

    Parameters
    ----------
    V1:     [int, float]
            Input voltage 1, in volts. Default is None.
    V2:     [int, float]
            Input voltage 2, in volts. Default is None.
    Vout:   [int, float]
            Output voltage, in volts. Default is None.
    R1:     [int, float]
            V1 Input resistor value, in ohms. Default is None.
    R2:     [int, float]
            V2 input resistor value, in ohms. Default is None.
    Rf:     [int, float]
            Feedback resistor value, in ohms. Default is None.
    Rg:     [int, float]
            Ground resistor value, in ohms. Default is None.

    Returns
    -------
    float:  This function will return the unknown variable from the previously described set of variables.
    """
    # Check if exactly one input is None
    if [V1, V2, Vout, R1, R2, Rf, Rg].count(None) != 1:
        raise ValueError("Exactly one input should be None")

    if R1 is not None and R1 < 0:
        raise ValueError("R1 must be positive")

    if R2 is not None and R2 < 0:
        raise ValueError("R2 must be positive")

    if Rf is not None and Rf < 0:
        raise ValueError("Rf must be positive")

    if Rg is not None and Rg < 0:
        raise ValueError("Rg must be positive")

    if V1 is None:
        try:
            V1 = -Vout * (R1 / Rf) + V2 * (Rg / (R2 + Rg)) * ((R1 + Rf) / Rf)
        except ZeroDivisionError as exc:
            raise ValueError("R2, Rf, Rg should be non-zero") from exc
        return V1

    if V2 is None:
        try:
            V2 = (Vout + V1 * (Rf / R1)) * (((R2 + Rg) / Rg) * (R1 / (R1 + Rf)))
        except ZeroDivisionError as exc:
            raise ValueError("Rf should be non-zero") from exc
        return V2

    if Vout is None:
        try:
            Vout = -V1 * (Rf / R1) + V2 * (Rg / (R2 + Rg)) * ((R1 + Rf) / R1)
        except ZeroDivisionError as exc:
            raise ValueError("R1, Rf, Rg should be non-zero") from exc
        return Vout

    if R1 is None:
        try:
            R1 = (Rf * ((V2 * Rg) / (R2 + Rg) - V1)) / (Vout - (V2 * Rg) / (R2 + Rg))
        except ZeroDivisionError as exc:
            raise ValueError("Invalid arguments, results in division by zero error") from exc
        return R1

    if R2 is None:
        try:
            R2 = (V2 * Rg * (R1 + Rf)) / (R1 * (Vout + V1 * (Rf / R1))) - Rg
        except ZeroDivisionError as exc:
            raise ValueError("Invalid arguments, results in division by zero error") from exc
        return R2

    if Rf is None:
        try:
            Rf = (R1 * (Vout - (Rg * V2) / (R2 + Rg))) / ((Rg * V2) / (R2 + Rg) - V1)
        except ZeroDivisionError as exc:
            raise ValueError("Invalid arguments, results in division by zero error") from exc
        return Rf

    if Rg is None:
        try:
            Rg = (R2 * (R1 * Vout + V1 * Rf)) / (V2 * (R1 + Rf) - Vout * R1 - V1 * Rf)
        except ZeroDivisionError as exc:
            raise ValueError("Invalid arguments, results in division by zero error") from exc
        return Rg

    raise ValueError("Exactly one input should be None")


def inverting_summing(*inputs, Vout=None, Rf=None):
    r"""
    Inverting Summing Op-Amp Solver.

    This function will accept any even number of variables for the differential operational
    amplifier (op-amp) circuit output voltage formula and will solve for the
    'None' value. Vout and Rf default to `None`, to solve for either value, do not
    declare it as an argument and set all other inputs. To solve for any input
    voltage or resistance, explicitly set it to 'None'. Input voltages and
    resistance arguments are positional.

    .. math:: V_{out}=-R_f(\\frac{V_1}{R_1}+\\frac{V_2}{R_2}\\ldots \\frac{V_n}{R_n})

    .. image:: https://www.basictables.com/media/inverting-summing-opamp-circuit.png

    Examples
    --------
    >>> from electricpy.opamp import inverting_summing
    >>> inverting_summing(10, 6.3, 12, 33, 20, 63, Rf=10) # Solve for Vout
    -22.683982683982684
    >>> inverting_summing(10, 6.3, 12, None , 20, 63, Vout=-22.683982683982684, Rf=10) # Solve for R2
    33.00000000000001
    >>> inverting_summing(10, 6.3, None, 33, 20, 63, Vout=-22.683982683982684, Rf=10) #Solve for V2
    11.999999999999996

    Parameters
    ----------
    Vout:    [int, float]
            Output voltage, in volts. Default is None.
    Rf:     [int, float]
            Feedback resistor value, in ohms. Default is None.
    *inputs [int, float]
            Input voltages and resistances, given as pairs of unnamed arguments, V1, R1, V2, R2, ..., Vn, Rn. Voltage in volts, resistance in ohms.

    Returns
    -------
    float:  This function will return the unknown variable from the previously described set of variables.
    """
    if len(inputs) < 2:
        raise ValueError(
            "At least one input voltage and one input resistance must be provided"
        )
    input_list = list(inputs)

    # Check if exactly one input is None
    if ([Vout, Rf, *input_list]).count(None) != 1:
        raise ValueError("Exactly one input should be None")

    # Check that each input has 2 values
    if len(inputs) % 2 != 0:
        raise ValueError("Each input must have a voltage and a resistance")

    if Rf is not None and Rf < 0:
        raise ValueError("Rf must be positive")

    # Gets all odd *inputs (resistances) with list(inputs[0::2]), removes any None values with list comprehension, then checks for negatives with any() function.
    if any(x < 0 for x in [x for x in list(inputs[0::2]) if x is not None]):
        raise ValueError("Input resistances must be positive")

    if Vout is None:
        try:
            Vn_over_Rn = 0
            for i in range(0, len(input_list), 2):
                Vn_over_Rn += inputs[i] / inputs[i + 1]
            Vout = Vn_over_Rn * -Rf
        except ZeroDivisionError as exc:
            raise ValueError("Input resistances should be non-zero") from exc
        return Vout

    if Rf is None:
        try:
            Vn_over_Rn = 0
            for i in range(0, len(input_list), 2):
                Vn_over_Rn += inputs[i] / inputs[i + 1]
            Rf = -Vout / Vn_over_Rn
        except ZeroDivisionError as exc:
            raise ValueError("Invalid arguments, results in division by zero error") from exc
        return Rf

    none_index = input_list.index(None)

    if none_index % 2 == 0:
        # R1 is the corresponding resistance of the missing voltage
        R1 = inputs[none_index + 1]
        try:
            # Vn_over_Rn refers to all Vn/Rn except the pair that has a None value
            Vn_over_Rn = 0
            for i in range(0, len(input_list), 2):
                if i not in (none_index, none_index + 1):
                    Vn_over_Rn += input_list[i] / input_list[i + 1]
            V1 = R1 * (-(Vout / Rf) - Vn_over_Rn)
        except ZeroDivisionError as exc:
            raise ValueError("Invalid arguments, results in division by zero error") from exc
        return V1

    # V1 is the corresponding voltage of the missing resistance
    V1 = inputs[none_index - 1]
    try:
        # Vn_over_Rn refers to all Vn/Rn except the pair that has a None value
        Vn_over_Rn = 0
        for i in range(0, len(input_list), 2):
            if i not in (none_index, none_index - 1):
                Vn_over_Rn += input_list[i] / input_list[i + 1]
        R1 = V1 / ((-Vout / Rf) - Vn_over_Rn)
    except ZeroDivisionError as exc:
        raise ValueError("Invalid arguments, results in division by zero error") from exc
    return R1
