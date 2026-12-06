import numpy as np


def datacorrection_complex_leaking(Vout_data, Vin_data, complex_leaking):
    """
    Corrects measured lock-in data using complex leaking values.

    Parameters
    ----------
    Vout_data : np.ndarray
        Out-of-phase lock-in voltage.
    Vin_data : np.ndarray
        In-phase lock-in voltage.
    complex_leaking : np.ndarray
        Complex leaking instrumental calibration transfer factor.

    Returns
    -------
    Vcorrected_in, Vcorrected_out, Vcorrected_ratio : np.ndarray
        Instrument-corrected in-phase, out-of-phase voltages and ratio -Vin/Vout.
    """
    Vcomplex_data = Vin_data + 1j * Vout_data
    Vcorrected_complex = Vcomplex_data / complex_leaking
    Vcorrected_in = np.real(Vcorrected_complex)
    Vcorrected_out = np.imag(Vcorrected_complex)
    Vcorrected_ratio = -Vcorrected_in / Vcorrected_out

    return Vcorrected_in, Vcorrected_out, Vcorrected_ratio
