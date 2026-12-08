import inspect
import numpy as np
import scipy.optimize

from calculate_theta_orthotropic import calculate_theta_orthotropic
from datacorrection_complex_leaking import datacorrection_complex_leaking
from GetData_out_in_ratio_f_VSUM import GetData_out_in_ratio_f_VSUM


DEFAULT_PARAM_CONFIG = {
    'sigma_x_2': {'default': 15.0, 'bounds': (0.05, 200.0)},
    'sigma_y_2': {'default': 0.20, 'bounds': (0.01, 20.0)},
    'sigma_z_2': {'default': 0.20, 'bounds': (0.01, 20.0)},
    'capac_2': {'default': 1.66e6, 'bounds': (5e5, 5e6)},
    'alpha_T_2_x': {'default': -10e-6, 'bounds': (-50e-6, 50e-6)},
    'alpha_T_2_y': {'default': 150e-6, 'bounds': (10e-6, 500e-6)},
    'alpha_T_2_z': {'default': 150e-6, 'bounds': (10e-6, 500e-6)},
    'alpha_T_scale': {'default': 1.0, 'bounds': (0.05, 10.0)},
    'C11_2': {'default': 80e9, 'bounds': (10e9, 300e9)},
    'C22_2': {'default': 4.0e9, 'bounds': (0.5e9, 20e9)},
    'C33_2': {'default': 4.0e9, 'bounds': (0.5e9, 20e9)},
    'C44_2': {'default': 1.0e9, 'bounds': (0.1e9, 10e9)},
    'C55_2': {'default': 1.5e9, 'bounds': (0.1e9, 10e9)},
    'C66_2': {'default': 1.5e9, 'bounds': (0.1e9, 10e9)},
    'sigma_1': {'default': 20.0, 'bounds': (1.0, 500.0)},
    'h_1': {'default': 70e-9, 'bounds': (10e-9, 500e-9)},
}


def fit_orthotropic(
    FileNames_data='PE_N1_0p6GPa_Spot3_horizontal_30k_30Hz_0p15pump_0p1probe_22mV_5X.txt',
    param_to_fit='sigma_x_2',
    fit_alpha_T=True,
    initial_val=None,
    bounds=None,
    alpha_T_initial_scale=1.0,
    alpha_T_scale_bounds=(0.05, 10.0),
    fit_freq_range=(30.0, 30000.0),
    auto_fc_window=False,
    fit_target='voltage',
    apply_leaking_correction=True,
    max_fit_points=None,
    **model_kwargs,
):
    """
    Fits thermal conductivity (e.g. 'sigma_x_2') and optionally scales the bulk CTE
    tensor ('alpha_T_2_x', 'alpha_T_2_y', 'alpha_T_2_z') simultaneously so both the
    ratio and the in-phase / out-of-phase signal amplitudes align with experiment.
    """
    # 1. Read experimental data
    V_out_data, V_in_data, V_ratio_data, V_SUM_data, fd = (
        GetData_out_in_ratio_f_VSUM(FileNames_data)
    )
    V_SUM = float(np.mean(V_SUM_data) * 4.0)
    fd = np.asarray(fd, dtype=float)

    # 2. Leaking instrumental correction
    if apply_leaking_correction:
        Vcorrected_in, Vcorrected_out, Vcorrected_ratio = (
            datacorrection_complex_leaking(V_out_data, V_in_data, f=fd)
        )
    else:
        Vcorrected_in = np.asarray(V_in_data, dtype=float)
        Vcorrected_out = np.asarray(V_out_data, dtype=float)
        Vcorrected_ratio = -Vcorrected_in / Vcorrected_out

    # 3. Frequency mask
    mask = np.ones(len(fd), dtype=bool)
    fc = float(fd[np.argmax(np.abs(Vcorrected_out))])

    if auto_fc_window:
        mask &= (fd >= fc / 10.0) & (fd <= fc * 10.0)
    elif fit_freq_range is not None:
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

    # 4. Resolve parameter initial guess and bounds
    if param_to_fit == 'G_12':
        raise ValueError(
            "G_12 cannot be used as a fitting parameter in D-TOPS analysis "
            "(frequencies < 5 MHz lack sensitivity to G_12)."
        )

    sig = inspect.signature(calculate_theta_orthotropic)
    if param_to_fit not in sig.parameters:
        raise ValueError(
            f"Unknown parameter '{param_to_fit}'. Must be a valid argument of calculate_theta_orthotropic."
        )

    config = DEFAULT_PARAM_CONFIG.get(param_to_fit, {})
    if initial_val is None:
        if param_to_fit in model_kwargs:
            initial_val = float(model_kwargs[param_to_fit])
        elif 'default' in config:
            initial_val = float(config['default'])
        else:
            default_sig = sig.parameters[param_to_fit].default
            if default_sig is not inspect.Parameter.empty:
                initial_val = float(default_sig)
            else:
                raise ValueError(f"No default value found for '{param_to_fit}'. Supply initial_val.")

    if bounds is None:
        bounds = config.get('bounds', (max(1e-12, initial_val * 1e-3), initial_val * 1e3))

    lower_b, upper_b = bounds
    if not (lower_b <= initial_val <= upper_b):
        initial_val = float(np.clip(initial_val, lower_b, upper_b))

    # Base alpha_T values for optional joint CTE amplitude scaling
    base_ax = float(model_kwargs.get('alpha_T_2_x', sig.parameters['alpha_T_2_x'].default))
    base_ay = float(model_kwargs.get('alpha_T_2_y', sig.parameters['alpha_T_2_y'].default))
    base_az = float(model_kwargs.get('alpha_T_2_z', sig.parameters['alpha_T_2_z'].default))

    # 5. Optional frequency subsampling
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
    call_kwargs = dict(model_kwargs)
    max_v_in = max(float(np.max(np.abs(V_in_opt))), 1e-7)

    if fit_alpha_T:
        x0 = [initial_val, float(alpha_T_initial_scale)]
        lb = [lower_b, float(alpha_T_scale_bounds[0])]
        ub = [upper_b, float(alpha_T_scale_bounds[1])]
        x_scale = [abs(initial_val) if abs(initial_val) > 0 else 1.0, 1.0]
    else:
        x0 = [initial_val]
        lb = [lower_b]
        ub = [upper_b]
        x_scale = [abs(initial_val) if abs(initial_val) > 0 else 1.0]

    def residuals(param_arr):
        val = float(param_arr[0])
        call_kwargs[param_to_fit] = val

        if fit_alpha_T:
            scale = float(param_arr[1])
            call_kwargs['alpha_T_2_x'] = base_ax * scale
            call_kwargs['alpha_T_2_y'] = base_ay * scale
            call_kwargs['alpha_T_2_z'] = base_az * scale

        theta, _, _, det_factor = calculate_theta_orthotropic(fd_opt, **call_kwargs)

        if fit_alpha_T or fit_target.lower() == 'voltage':
            # Matches Main.m weighting: out-of-phase weighted 3x more than in-phase
            V_signal = det_factor * theta * V_SUM / np.sqrt(2.0)
            V_sim_in = np.real(V_signal)
            V_sim_out = np.imag(V_signal)
            res_in = (V_sim_in - V_in_opt) / (3.0 * max_v_in)
            res_out = (V_sim_out - V_out_opt) / max_v_in
            return np.concatenate([res_in, res_out])
        else:
            sim_ratio = -np.real(theta) / np.imag(theta)
            return (sim_ratio - ratio_exp_opt) / np.maximum(np.abs(ratio_exp_opt), 1e-2)

    # 7. Non-linear least squares optimization
    res = scipy.optimize.least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        x_scale=x_scale,
        method='trf',
    )

    fitted_value = float(res.x[0])
    call_kwargs[param_to_fit] = fitted_value

    fitted_alpha_scale = None
    fitted_alpha_T = None
    if fit_alpha_T:
        fitted_alpha_scale = float(res.x[1])
        call_kwargs['alpha_T_2_x'] = base_ax * fitted_alpha_scale
        call_kwargs['alpha_T_2_y'] = base_ay * fitted_alpha_scale
        call_kwargs['alpha_T_2_z'] = base_az * fitted_alpha_scale
        fitted_alpha_T = {
            'scale': fitted_alpha_scale,
            'alpha_T_2_x': call_kwargs['alpha_T_2_x'],
            'alpha_T_2_y': call_kwargs['alpha_T_2_y'],
            'alpha_T_2_z': call_kwargs['alpha_T_2_z'],
        }

    # 8. Evaluate model at fitted values
    sim_theta_fit, _, _, det_factor_fit = calculate_theta_orthotropic(fd_fit, **call_kwargs)
    sim_ratio_fit = -np.real(sim_theta_fit) / np.imag(sim_theta_fit)
    V_signal_fit = det_factor_fit * sim_theta_fit * V_SUM / np.sqrt(2.0)
    sim_in_fit = np.real(V_signal_fit)
    sim_out_fit = np.imag(V_signal_fit)

    return {
        'param_to_fit': param_to_fit,
        'fitted_value': fitted_value,
        'fit_alpha_T': fit_alpha_T,
        'fitted_alpha_T': fitted_alpha_T,
        'initial_value': initial_val,
        'bounds': bounds,
        'fc': fc,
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
        'fit_freq_range': (float(np.min(fd_fit)), float(np.max(fd_fit))),
        'fit_target': 'voltage' if fit_alpha_T else fit_target,
    }