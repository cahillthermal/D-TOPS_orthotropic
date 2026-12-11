import inspect
import numpy as np
import scipy.optimize

from calculate_theta_orthotropic import calculate_theta_orthotropic
from datacorrection_complex_leaking import datacorrection_complex_leaking
from GetData_out_in_ratio_f_VSUM import GetData_out_in_ratio_f_VSUM


DEFAULT_DATA_FILENAME = '5_PE_N1_0p6GPa_radius_vertical_30k-30Hz_0p25pump_0p25probe_44mV_5X.txt'


# Default parameter values and bounds for common fitting candidates (oriented polyethylene)
DEFAULT_PARAM_CONFIG = {
    'sigma_x_2': {'default': 2.0, 'bounds': (0.5, 200.0)},
    'sigma_y_2': {'default': 0.40, 'bounds': (0.01, 10.0)},
    'sigma_z_2': {'default': 0.40, 'bounds': (0.01, 10.0)},
    'capac_2': {'default': 1.80e6, 'bounds': (5e5, 5e6)},
    'alpha_T_2_x': {'default': 30e-6, 'bounds': (-50e-6, 500e-6)},
    'alpha_T_2_y': {'default': 150e-6, 'bounds': (10e-6, 500e-6)},
    'alpha_T_2_z': {'default': 150e-6, 'bounds': (10e-6, 500e-6)},
    'C11_2': {'default': 80e9, 'bounds': (10e9, 300e9)},
    'C22_2': {'default': 4.0e9, 'bounds': (0.5e9, 20e9)},
    'C33_2': {'default': 4.0e9, 'bounds': (0.5e9, 20e9)},
    'C44_2': {'default': 1.0e9, 'bounds': (0.1e9, 10e9)},
    'C55_2': {'default': 1.5e9, 'bounds': (0.1e9, 10e9)},
    'C66_2': {'default': 1.5e9, 'bounds': (0.1e9, 10e9)},
    'sigma_1': {'default': 20.0, 'bounds': (1.0, 500.0)},
    'h_1': {'default': 80e-9, 'bounds': (10e-9, 500e-9)},
}


def fit_orthotropic(
    FileNames_data=DEFAULT_DATA_FILENAME,
    param_to_fit='sigma_x_2',
    initial_val=None,
    bounds=None,
    fit_freq_range=None,
    fit_target='ratio',
    apply_leaking_correction=True,
    max_fit_points=None,
    **model_kwargs,
):
    """
    Fits one unknown parameter in the orthotropic D-TOPS model to create agreement
    between the model and experimental data.

    Parameters
    ----------
    FileNames_data : str
        Name or path of experimental data file (e.g. 'a1', 'pmma_35c.txt').
    param_to_fit : str
        Name of the unknown parameter to optimize. Default is 'sigma_x_2'.
        Any parameter accepted by calculate_theta_orthotropic can be specified.
    initial_val : float or None
        Initial guess for the parameter. If None, uses default from model.
    bounds : tuple of (float, float) or None
        (lower_bound, upper_bound) for the fitted parameter. If None, uses default bounds.
    fit_freq_range : tuple of (float, float) or None
        (f_min, f_max) frequency range for fitting (Hz). If None, uses all experimental frequencies.
    fit_target : {'ratio', 'voltage'}
        - 'ratio': fits ratio -Vin/Vout (independent of pump power / detector responsivity).
        - 'voltage': fits complex lock-in voltages Vin and Vout simultaneously.
        Default is 'ratio'.
    apply_leaking_correction : bool
        If True, applies instrumental leaking correction to experimental data. Default: True.
    **model_kwargs : dict
        Additional fixed model parameters passed to calculate_theta_orthotropic.

    Returns
    -------
    dict
        Dictionary containing:
          - 'param_to_fit': name of fitted parameter
          - 'fitted_value': optimal parameter value
          - 'initial_value': initial guess
          - 'bounds': parameter bounds
          - 'success': boolean optimization success flag
          - 'message': optimizer termination message
          - 'res_obj': raw OptimizeResult object
          - 'fd_fit': frequencies used in fitting
          - 'sim_theta_fit': simulated complex theta at fitted frequencies
          - 'sim_ratio_fit': simulated ratio at fitted frequencies
          - 'sim_in_fit': simulated in-phase voltage (if det_factor/V_SUM available)
          - 'sim_out_fit': simulated out-of-phase voltage
          - 'exp_ratio_fit': experimental ratio at fitted frequencies
          - 'exp_in_fit': experimental corrected in-phase voltage
          - 'exp_out_fit': experimental corrected out-of-phase voltage
    """
    # 1. Parameter validation
    if param_to_fit == 'G_12':
        raise ValueError(
            "G_12 (interface thermal conductance) cannot be used as a fitting parameter in D-TOPS analysis "
            "(frequencies < 5 MHz lack sensitivity to G_12). Set G_12 as a fixed modeling parameter via G_12=<value> instead."
        )

    sig = inspect.signature(calculate_theta_orthotropic)
    if param_to_fit not in sig.parameters:
        raise ValueError(
            f"Unknown parameter '{param_to_fit}'. Must be a valid argument of calculate_theta_orthotropic."
        )

    # 2. Read experimental data
    if FileNames_data is None or not str(FileNames_data).strip():
        FileNames_data = DEFAULT_DATA_FILENAME

    V_out_data, V_in_data, V_ratio_data, V_SUM_data, fd = (
        GetData_out_in_ratio_f_VSUM(FileNames_data)
    )
    V_SUM = float(np.mean(V_SUM_data) * 4.0)

    # 3. Leaking instrumental correction
    if apply_leaking_correction:
        Amplitude_corrected_3 = -6.08e-09
        Amplitude_corrected_2 = 1.18e-06
        Amplitude_corrected_1 = 1.50e-04
        Amplitude_corrected_0 = 1.0

        delay_2 = 7.33e-12
        delay_1 = -1.10e-05
        delay_0 = 5.08e-03

        complex_leaking = (
            Amplitude_corrected_0
            + Amplitude_corrected_1 * np.sqrt(fd)
            + Amplitude_corrected_2 * np.sqrt(fd)**2
            + Amplitude_corrected_3 * np.sqrt(fd)**3
        ) * np.exp(1j * (delay_0 + delay_1 * fd + delay_2 * fd**2))

        Vcorrected_in, Vcorrected_out, Vcorrected_ratio = (
            datacorrection_complex_leaking(V_out_data, V_in_data, complex_leaking)
        )
    else:
        Vcorrected_in = np.asarray(V_in_data, dtype=float)
        Vcorrected_out = np.asarray(V_out_data, dtype=float)
        Vcorrected_ratio = -Vcorrected_in / Vcorrected_out

    # 4. Frequency mask
    fd = np.asarray(fd, dtype=float)
    mask = np.ones(len(fd), dtype=bool)

    if fit_freq_range is not None:
        if isinstance(fit_freq_range, (tuple, list, np.ndarray)) and len(fit_freq_range) == 2:
            f_min, f_max = fit_freq_range
            if f_min is not None:
                mask &= (fd >= f_min)
            if f_max is not None:
                mask &= (fd <= f_max)
        else:
            raise ValueError("fit_freq_range must be a tuple or list of format (f_min, f_max)")

    fd_fit = fd[mask]
    Vcorrected_in_fit = Vcorrected_in[mask]
    Vcorrected_out_fit = Vcorrected_out[mask]
    ratio_exp_fit = Vcorrected_ratio[mask]

    if len(fd_fit) == 0:
        raise ValueError(f"No experimental frequency points found in range {fit_freq_range}")

    # 5. Resolve parameter initial guess and bounds

    config = DEFAULT_PARAM_CONFIG.get(param_to_fit, {})
    if initial_val is None:
        if param_to_fit in model_kwargs and model_kwargs[param_to_fit] is not None:
            initial_val = float(model_kwargs[param_to_fit])
        elif 'default' in config:
            initial_val = float(config['default'])
        else:
            default_sig = sig.parameters[param_to_fit].default
            if default_sig is not inspect.Parameter.empty:
                initial_val = float(default_sig)
            else:
                raise ValueError(f"No default value found for parameter '{param_to_fit}'. Please supply initial_val.")

    if bounds is None:
        if 'bounds' in config:
            bounds = config['bounds']
        else:
            bounds = (max(1e-12, initial_val * 1e-3), initial_val * 1e3)

    lower_b, upper_b = bounds
    if not (lower_b <= initial_val <= upper_b):
        initial_val = np.clip(initial_val, lower_b, upper_b)

    # 5. Frequency subsampling for optimization iterations (optional)
    if max_fit_points is not None and len(fd_fit) > max_fit_points:
        sub_idx = np.round(np.linspace(0, len(fd_fit) - 1, max_fit_points)).astype(int)
        fd_opt = fd_fit[sub_idx]
        V_in_opt = Vcorrected_in_fit[sub_idx]
        V_out_opt = Vcorrected_out_fit[sub_idx]
        ratio_exp_opt = ratio_exp_fit[sub_idx]
    else:
        fd_opt = fd_fit
        V_in_opt = Vcorrected_in_fit
        V_out_opt = Vcorrected_out_fit
        ratio_exp_opt = ratio_exp_fit

    # 6. Residual function
    # Parameter priority: DEFAULT_PARAM_CONFIG defaults overridden by model_kwargs
    call_kwargs = {
        k: v['default']
        for k, v in DEFAULT_PARAM_CONFIG.items()
        if 'default' in v and k in sig.parameters
    }
    call_kwargs.update({k: v for k, v in model_kwargs.items() if k in sig.parameters and v is not None})

    def residuals(param_arr):
        val = float(param_arr[0])
        call_kwargs[param_to_fit] = val
        theta, _, _, det_factor = calculate_theta_orthotropic(fd_opt, **call_kwargs)

        if fit_target.lower() == 'voltage':
            V_signal = det_factor * theta * V_SUM / np.sqrt(2.0)
            V_sim_in = np.real(V_signal)
            V_sim_out = np.imag(V_signal)
            res_in = (V_sim_in - V_in_opt) / np.maximum(np.abs(V_in_opt), 1e-7)
            res_out = (V_sim_out - V_out_opt) / np.maximum(np.abs(V_out_opt), 1e-7)
            return np.concatenate([res_in, res_out])
        else:
            # Fit ratio -Vin/Vout = -real(theta)/imag(theta)
            sim_ratio = -np.real(theta) / np.imag(theta)
            # Relative residual for ratio
            res_ratio = (sim_ratio - ratio_exp_opt) / np.maximum(np.abs(ratio_exp_opt), 1e-2)
            return res_ratio

    # 7. Run non-linear least squares optimization
    res = scipy.optimize.least_squares(
        residuals,
        [initial_val],
        bounds=([lower_b], [upper_b]),
        x_scale=[abs(initial_val) if abs(initial_val) > 0 else 1.0],
        method='trf',
    )

    fitted_value = float(res.x[0])

    # 7. Evaluate model at fitted value
    call_kwargs[param_to_fit] = fitted_value
    sim_theta_fit, _, _, det_factor_fit = calculate_theta_orthotropic(fd_fit, **call_kwargs)
    sim_ratio_fit = -np.real(sim_theta_fit) / np.imag(sim_theta_fit)
    V_signal_fit = det_factor_fit * sim_theta_fit * V_SUM / np.sqrt(2.0)
    sim_in_fit = np.real(V_signal_fit)
    sim_out_fit = np.imag(V_signal_fit)

    return {
        'param_to_fit': param_to_fit,
        'fitted_value': fitted_value,
        'initial_value': initial_val,
        'bounds': bounds,
        'success': bool(res.success),
        'message': str(res.message),
        'res_obj': res,
        'fd_fit': fd_fit,
        'sim_theta_fit': sim_theta_fit,
        'sim_ratio_fit': sim_ratio_fit,
        'sim_in_fit': sim_in_fit,
        'sim_out_fit': sim_out_fit,
        'exp_ratio_fit': ratio_exp_fit,
        'exp_in_fit': Vcorrected_in_fit,
        'exp_out_fit': Vcorrected_out_fit,
        'fit_freq_range': fit_freq_range,
        'fit_target': fit_target,
        'active_parameters': dict(call_kwargs),
    }
