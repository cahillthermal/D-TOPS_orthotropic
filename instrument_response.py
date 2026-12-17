"""
Instrument frequency response and transfer function correction for D-TOPS pump-probe measurements.

This module models the frequency-dependent response of the experimental setup,
including the acousto-optic modulator (AOM), photodiode transimpedance amplifier (TIA),
sum/difference amplifier, coaxial cabling, and lock-in amplifier input stage.

Provides both:
1. Physics-based 5-stage complex transfer function model (default, recommended).
2. Legacy empirical polynomial transfer function model (for backwards compatibility).
"""

from typing import Dict, Optional, Tuple, Union
import numpy as np

# Default physical hardware parameters
DEFAULT_PHYSICS_PARAMS: Dict[str, float] = {
    "f_0": 1.130e06,      # Hz, TIA natural frequency (1130.1 kHz)
    "Q": 1.024,          # TIA quality factor
    "f_diff": 5.17e05,   # Hz, sum/diff amplifier cutoff frequency (516.6 kHz)
    "tau_0": 2.850e-07,   # s, AOM acoustic transit delay (0.285 us)
    "tau_shift": 35e-9,   # s, additional delay adjustment to fit Ni with 5x lens (35 ns)
    "tau_hp": 1.0,        # s, lock-in amplifier AC coupling time constant (f_hp = 0.159 Hz)
    "R_out": 1000.0,      # ohm, photodiode amplifier output impedance (1 kohm)
    "C_cable": 100e-12,   # F, 1m coaxial cable capacitance (~100 pF)
    "C_lockin": 25e-12,   # F, lock-in amplifier input capacitance (25 pF)
}

# Legacy empirical polynomial parameters
DEFAULT_EMPIRICAL_PARAMS: Dict[str, float] = {
    "amp_0": 1.0,
    "amp_1": -7.0848e-05,
    "amp_2": 2.3877e-06,
    "amp_3": -7.7176e-09,
    "delay_0": 3.3137e-03,
    "delay_1": -1.0728e-05,
    "delay_2": 5.8742e-12,
}


def physics_transfer_function(
    f: Union[float, np.ndarray],
    params: Optional[Dict[str, float]] = None
) -> Union[complex, np.ndarray]:
    """
    Computes the 5-stage physics-based complex transfer function H(f).

    Physical Stages:
        1) Lock-in Input AC Coupling High-Pass Filter:
           H_hp(f) = (1j * 2*pi*f * tau_hp) / (1 + 1j * 2*pi*f * tau_hp)
        2) Photodiode Transimpedance Amplifier (2nd-order complex conjugate response):
           H_tia(f) = 1 / (1 + 1j * (f / (Q * f_0)) - (f / f_0)**2)
        3) Sum and Difference Amplifier (1st-order low-pass pole):
           H_diff(f) = 1 / (1 + 1j * (f / f_diff))
        4) Coaxial Cable + Lock-in Input RC pole:
           H_cable(f) = 1 / (1 + 1j * (f / f_cable))
           where f_cable = 1 / (2 * pi * R_out * (C_cable + C_lockin))
        5) AOM Acoustic Transit Delay:
           H_delay(f) = exp(-2*pi*1j * f * (tau_0 + tau_shift))

    Combined normalized complex transfer function:
        H(f) = H_hp * H_tia * H_diff * H_cable * H_delay

    Parameters
    ----------
    f : float or np.ndarray
        Modulation frequency in Hz.
    params : dict, optional
        Dictionary of physical parameters overriding DEFAULT_PHYSICS_PARAMS.

    Returns
    -------
    complex or np.ndarray
        Complex transfer factor H(f).
    """
    p = {**DEFAULT_PHYSICS_PARAMS, **(params or {})}
    f_arr = np.asarray(f, dtype=float)

    # 1) Lock-in AC coupling high-pass filter (1 s time constant)
    w_tau = 2.0 * np.pi * f_arr * p["tau_hp"]
    h_hp = (1j * w_tau) / (1.0 + 1j * w_tau)

    # 2) Photodiode TIA 2nd-order response
    h_tia = 1.0 / (1.0 + 1j * (f_arr / (p["Q"] * p["f_0"])) - (f_arr / p["f_0"]) ** 2)

    # 3) Sum and difference amplifier 1st-order pole
    h_diff = 1.0 / (1.0 + 1j * (f_arr / p["f_diff"]))

    # 4) 1m Coaxial cable + lock-in input RC pole
    f_cable = 1.0 / (2.0 * np.pi * p["R_out"] * (p["C_cable"] + p["C_lockin"]))
    h_cable = 1.0 / (1.0 + 1j * (f_arr / f_cable))

    # 5) Pure acoustic transit delay through the AOM
    h_delay = np.exp(-2.0 * np.pi * 1j * f_arr * (p["tau_0"] + p["tau_shift"]))

    return h_hp * h_tia * h_diff * h_cable * h_delay


def empirical_transfer_function(
    f: Union[float, np.ndarray],
    params: Optional[Dict[str, float]] = None
) -> Union[complex, np.ndarray]:
    """
    Computes the legacy empirical polynomial complex transfer function.

    Amplitude roll-off:
        amp = amp_0 + amp_1 * sqrt(f) + amp_2 * f + amp_3 * f**1.5
    Phase delay:
        phase = delay_0 + delay_1 * f + delay_2 * f**2
    H(f) = amp * exp(1j * phase)

    Parameters
    ----------
    f : float or np.ndarray
        Modulation frequency in Hz.
    params : dict, optional
        Dictionary of polynomial coefficients overriding DEFAULT_EMPIRICAL_PARAMS.

    Returns
    -------
    complex or np.ndarray
        Complex transfer factor H(f).
    """
    p = {**DEFAULT_EMPIRICAL_PARAMS, **(params or {})}
    f_arr = np.asarray(f, dtype=float)

    amp = (
        p["amp_0"]
        + p["amp_1"] * np.sqrt(f_arr)
        + p["amp_2"] * f_arr
        + p["amp_3"] * (f_arr ** 1.5)
    )
    delay = p["delay_0"] + p["delay_1"] * f_arr + p["delay_2"] * (f_arr ** 2)

    return amp * np.exp(1j * delay)


def compute_transfer_function(
    f: Union[float, np.ndarray],
    method: str = "physics",
    params: Optional[Dict[str, float]] = None
) -> Union[complex, np.ndarray]:
    """
    Computes the instrument complex transfer function using the specified method.

    Parameters
    ----------
    f : float or np.ndarray
        Modulation frequency in Hz.
    method : str, optional
        'physics' (default) or 'empirical'.
    params : dict, optional
        Custom parameters for the chosen method.

    Returns
    -------
    complex or np.ndarray
        Complex transfer factor H(f).
    """
    method_lower = method.strip().lower()
    if method_lower == "physics":
        return physics_transfer_function(f, params=params)
    elif method_lower == "empirical":
        return empirical_transfer_function(f, params=params)
    else:
        raise ValueError(
            f"Unknown transfer function method '{method}'. Allowed methods: 'physics', 'empirical'."
        )


def correct_instrument_response(
    v_out_data: np.ndarray,
    v_in_data: np.ndarray,
    f: np.ndarray,
    method: str = "physics",
    params: Optional[Dict[str, float]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Applies instrument transfer function deconvolution to raw lock-in voltage data.

    Parameters
    ----------
    v_out_data : np.ndarray
        Raw out-of-phase lock-in voltage signal.
    v_in_data : np.ndarray
        Raw in-phase lock-in voltage signal.
    f : np.ndarray
        Modulation frequency in Hz.
    method : str, optional
        Correction method: 'physics' (default) or 'empirical'.
    params : dict, optional
        Custom parameters for the chosen method.

    Returns
    -------
    v_corr_in : np.ndarray
        Corrected in-phase voltage signal.
    v_corr_out : np.ndarray
        Corrected out-of-phase voltage signal.
    v_corr_ratio : np.ndarray
        Ratio signal: -v_corr_in / v_corr_out.
    """
    complex_leaking = compute_transfer_function(f, method=method, params=params)
    v_complex_data = np.asarray(v_in_data, dtype=float) + 1j * np.asarray(v_out_data, dtype=float)
    v_corrected_complex = v_complex_data / complex_leaking

    v_corr_in = np.real(v_corrected_complex)
    v_corr_out = np.imag(v_corrected_complex)
    v_corr_ratio = -v_corr_in / v_corr_out

    return v_corr_in, v_corr_out, v_corr_ratio
