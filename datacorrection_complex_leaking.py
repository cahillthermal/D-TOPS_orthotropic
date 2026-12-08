import numpy as np


def compute_complex_leaking(f):
    """
    Computes the instrumental complex leaking transfer factor using the
    Au mirror calibration coefficients from Main.m.
    """
    f = np.asarray(f, dtype=float)
    Amplitude_corrected_3 = 8.0611e-09
    Amplitude_corrected_2 = -5.4705e-06
    Amplitude_corrected_1 = 8.9266e-04
    Amplitude_corrected_0 = 1.0167e+00

    delay_2 = 1.6345e-11
    delay_1 = -1.1568e-05
    delay_0 = 7.0603e-03

    amp = (
        Amplitude_corrected_0
        + Amplitude_corrected_1 * np.sqrt(f)
        + Amplitude_corrected_2 * (np.sqrt(f) ** 2)
        + Amplitude_corrected_3 * (np.sqrt(f) ** 3)
    )
    phase = delay_0 + delay_1 * f + delay_2 * (f ** 2)
    return amp * np.exp(1j * phase)


def datacorrection_complex_leaking(Vout_data, Vin_data, complex_leaking=None, f=None):
    """
    Corrects measured lock-in data using complex leaking values.
    If complex_leaking is None, computes it directly from frequency array f.
    """
    if complex_leaking is None:
        if f is None:
            raise ValueError("Either complex_leaking or f must be provided.")
        complex_leaking = compute_complex_leaking(f)

    Vcomplex_data = np.asarray(Vin_data, dtype=float) + 1j * np.asarray(Vout_data, dtype=float)
    Vcorrected_complex = Vcomplex_data / complex_leaking
    Vcorrected_in = np.real(Vcorrected_complex)
    Vcorrected_out = np.imag(Vcorrected_complex)
    Vcorrected_ratio = -Vcorrected_in / Vcorrected_out

    return Vcorrected_in, Vcorrected_out, Vcorrected_ratio