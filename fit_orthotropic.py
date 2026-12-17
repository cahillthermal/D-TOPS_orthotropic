import inspect
import numpy as np
import scipy.optimize

from calculate_theta_orthotropic import calculate_theta_orthotropic
from datacorrection_complex_leaking import datacorrection_complex_leaking
from GetData_out_in_ratio_f_VSUM import GetData_out_in_ratio_f_VSUM
from instrument_response import correct_instrument_response


DEFAULT_DATA_FILENAME = r"C:\Users\david\OneDrive\Data\TOPS_data\dec1526\asic_25c_2.txt"


# The 9 independent elastic constants for orthotropic symmetry (Layer 2)
ORTHOTROPIC_ELASTIC_CONSTANTS = (
    'C11_2', 'C22_2', 'C33_2', 'C12_2', 'C13_2', 'C23_2', 'C44_2', 'C55_2', 'C66_2'
)

# Fixed user parameters that can never be fitting parameters
NON_FITTABLE_PARAMS = set(ORTHOTROPIC_ELASTIC_CONSTANTS) | {'sigma_1', 'h_1', 'G_12'}


# Default parameter values and bounds for common fitting candidates (oriented polyethylene)
# Note: Elastic constants, sigma_1, and h_1 are fixed parameters entered by the user
# and are never fitting parameters (they do not have bounds).
#   following paramters are for drawn polyethylene (PE) with orientation along x-axis (draw direction):
# DEFAULT_PARAM_CONFIG = {
#     # Fitting candidates (bulk thermal properties)
#     'sigma_x_2': {'default': 2.0, 'bounds': (0.5, 200.0)},
#     'sigma_y_2': {'default': 0.40, 'bounds': (0.01, 10.0)},
#     'sigma_z_2': {'default': 0.40, 'bounds': (0.01, 10.0)},
#     'capac_2': {'default': 1.80e6, 'bounds': (5e5, 5e6)},
#     'alpha_T_2_x': {'default': 30e-6, 'bounds': (-50e-6, 500e-6)},
#     'alpha_T_2_y': {'default': 150e-6, 'bounds': (10e-6, 500e-6)},
#     'alpha_T_2_z': {'default': 150e-6, 'bounds': (10e-6, 500e-6)},
#     # Fixed parameters: 9 independent elastic constants for orthotropic symmetry (Layer 2)
#     'C11_2': {'default': 80e9},
#     'C22_2': {'default': 4.0e9},
#     'C33_2': {'default': 4.0e9},
#     'C12_2': {'default': 2.5e9},
#     'C13_2': {'default': 2.5e9},
#     'C23_2': {'default': 2.0e9},
#     'C44_2': {'default': 1.0e9},
#     'C55_2': {'default': 1.5e9},
#     'C66_2': {'default': 1.5e9},
#     # Fixed parameters: metal coating (Layer 1)
#     'sigma_1': {'default': 20.0},
#     'h_1': {'default': 50e-9},
# }

# # following is for (0001) SiC
# DEFAULT_PARAM_CONFIG = {
#     # Fitting candidates (bulk thermal properties)
#     'sigma_x_2': {'default': 430, 'bounds': (200, 800.0)},
#     'sigma_y_2': {'default': 430, 'bounds': (200, 800.0)},
#     'sigma_z_2': {'default': 360, 'bounds': (200, 800.0)},
#     'capac_2': {'default': 2.21e6, 'bounds': (1e6, 4e6)},
#     'alpha_T_2_x': {'default': 2.3e-6, 'bounds': (1e-6, 10e-6)},
#     'alpha_T_2_y': {'default': 2.3e-6, 'bounds': (1e-6, 10e-6)},
#     'alpha_T_2_z': {'default': 2.3e-6, 'bounds': (1e-6, 10e-6)},
#     # Fixed parameters: 9 independent elastic constants for orthotropic symmetry (Layer 2)
#     'C11_2': {'default': 500e9},
#     'C22_2': {'default': 500e9},  #c11=c22 for hexagonal symmetry
#     'C33_2': {'default': 550e9},
#     'C12_2': {'default': 110e9},
#     'C13_2': {'default': 50e9},   #c13=c23 for hexagonal symmetry
#     'C23_2': {'default': 50e9},
#     'C44_2': {'default': 160e9},  #c44=c55 for hexagonal symmetry
#     'C55_2': {'default': 160e9},
#     'C66_2': {'default': 195e9},  # c66=(c11-c12)/2 for hexagonal symmetry
#     # Fixed parameters: metal coating (Layer 1)
#     'sigma_1': {'default': 20.0},
#     'h_1': {'default': 50e-9},
# }

# following is for a-lane (112-bar0) SiC
DEFAULT_PARAM_CONFIG = {
    # Fitting candidates (bulk thermal properties)
    'sigma_x_2': {'default': 350, 'bounds': (200, 800.0)},
    'sigma_y_2': {'default': 430, 'bounds': (200, 800.0)},
    'sigma_z_2': {'default': 430, 'bounds': (200, 800.0)},
    'capac_2': {'default': 2.21e6, 'bounds': (1e6, 4e6)},
    'alpha_T_2_x': {'default': 2.5e-6, 'bounds': (1e-6, 10e-6)},
    'alpha_T_2_y': {'default': 2.5e-6, 'bounds': (1e-6, 10e-6)},
    'alpha_T_2_z': {'default': 2.5e-6, 'bounds': (1e-6, 10e-6)},
    # Fixed parameters: 9 independent elastic constants for orthotropic symmetry (Layer 2)
    'C11_2': {'default': 550e9},
    'C22_2': {'default': 500e9},  #c11=c22 for hexagonal symmetry
    'C33_2': {'default': 500e9},
    'C12_2': {'default': 50e9},
    'C13_2': {'default': 50e9},   #c13=c23 for hexagonal symmetry
    'C23_2': {'default': 110e9},
    'C44_2': {'default': 195e9},  #c44=c55 for hexagonal symmetry
    'C55_2': {'default': 160e9},
    'C66_2': {'default': 160e9},  # c66=(c11-c12)/2 for hexagonal symmetry
    # Fixed parameters: metal coating (Layer 1)
    'sigma_1': {'default': 20.0},
    'h_1': {'default': 50e-9},
}
# Alias for convenience
default_param_config = DEFAULT_PARAM_CONFIG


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
        Candidates are bulk thermal parameters such as 'sigma_x_2', 'sigma_y_2',
        'sigma_z_2', 'capac_2', 'alpha_T_2_x', 'alpha_T_2_y', 'alpha_T_2_z'.
        Note: The 9 independent elastic constants (C11_2, C22_2, C33_2, C12_2,
        C13_2, C23_2, C44_2, C55_2, C66_2), metal coating properties (sigma_1,
        h_1), and interface conductance (G_12) are fixed parameters entered by the
        user and can never be used as fitting parameters.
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
    if isinstance(param_to_fit, str):
        if ',' in param_to_fit:
            params = [p.strip() for p in param_to_fit.split(',') if p.strip()]
        else:
            params = [param_to_fit.strip()]
    elif isinstance(param_to_fit, (list, tuple)):
        params = list(param_to_fit)
    else:
        params = [str(param_to_fit).strip()]

    elastic_map = {ec.upper(): ec for ec in ORTHOTROPIC_ELASTIC_CONSTANTS}
    sig = inspect.signature(calculate_theta_orthotropic)

    for p in params:
        p_str = str(p).strip()
        p_upper = p_str.upper()
        if p_upper in elastic_map:
            canon_ec = elastic_map[p_upper]
            raise ValueError(
                f"'{canon_ec}' is an elastic constant and cannot be used as a fitting parameter. "
                f"An orthotropic symmetry material has 9 independent elastic constants "
                f"({', '.join(ORTHOTROPIC_ELASTIC_CONSTANTS)}), which are fixed parameters entered by the user."
            )
        if p_str.lower() in ('sigma_1', 'h_1'):
            canon_name = 'sigma_1' if p_str.lower() == 'sigma_1' else 'h_1'
            raise ValueError(
                f"'{canon_name}' cannot be used as a fitting parameter. "
                f"sigma_1 and h_1 are fixed parameters entered by the user."
            )
        if p_str == 'G_12' or p_upper == 'G_12':
            raise ValueError(
                "G_12 (interface thermal conductance) cannot be used as a fitting parameter in D-TOPS analysis "
                "(frequencies < 5 MHz lack sensitivity to G_12). Set G_12 as a fixed modeling parameter via G_12=<value> instead."
            )
        if p not in sig.parameters:
            raise ValueError(
                f"Unknown parameter '{p}'. Must be a valid argument of calculate_theta_orthotropic."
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
        Vcorrected_in, Vcorrected_out, Vcorrected_ratio = correct_instrument_response(V_out_data, V_in_data, fd, method="physics")
    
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
    if initial_val is None:
        user_inits = [None] * len(params)
    elif isinstance(initial_val, (int, float)):
        user_inits = [float(initial_val)]
    elif isinstance(initial_val, dict):
        user_inits = [initial_val.get(p) for p in params]
    else:
        user_inits = list(initial_val)

    user_bounds = []
    if bounds is not None:
        if isinstance(bounds, dict):
            user_bounds = [bounds.get(p) for p in params]
        elif len(params) == 1 and len(bounds) == 2 and isinstance(bounds[0], (int, float)):
            user_bounds = [bounds]
        elif len(params) == 2 and len(bounds) == 4 and isinstance(bounds[0], (int, float)):
            user_bounds = [(bounds[0], bounds[1]), (bounds[2], bounds[3])]
        elif isinstance(bounds[0], (tuple, list)):
            user_bounds = list(bounds)
        elif len(params) == 2 and len(bounds) == 2 and isinstance(bounds[0], (int, float)):
            user_bounds = [bounds, bounds]

    init_list = []
    lb_list = []
    ub_list = []

    for i, p in enumerate(params):
        cfg = DEFAULT_PARAM_CONFIG.get(p, {})
        u_init = user_inits[i] if i < len(user_inits) else None
        if u_init is None:
            if p in model_kwargs and model_kwargs[p] is not None:
                u_init = float(model_kwargs[p])
            elif 'default' in cfg:
                u_init = float(cfg['default'])
            else:
                default_sig = sig.parameters[p].default
                if default_sig is not inspect.Parameter.empty:
                    u_init = float(default_sig)
                else:
                    raise ValueError(f"No default value found for parameter '{p}'. Please supply initial_val.")
        u_init = float(u_init)

        u_bound = user_bounds[i] if i < len(user_bounds) and user_bounds[i] is not None else None
        if u_bound is None:
            if 'bounds' in cfg:
                u_bound = cfg['bounds']
            else:
                u_bound = (max(1e-12, u_init * 1e-3), u_init * 1e3)

        lb, ub = float(u_bound[0]), float(u_bound[1])
        if not (lb <= u_init <= ub):
            u_init = float(np.clip(u_init, lb, ub))

        init_list.append(u_init)
        lb_list.append(lb)
        ub_list.append(ub)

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
    # Update with model_kwargs, normalizing any elastic constants (e.g. c12_2 -> C12_2)
    for k, v in model_kwargs.items():
        if v is not None:
            k_upper = k.upper()
            if k_upper in elastic_map:
                call_kwargs[elastic_map[k_upper]] = float(v)
            elif k in sig.parameters:
                call_kwargs[k] = v

    def residuals(param_arr):
        for p, val in zip(params, param_arr):
            call_kwargs[p] = float(val)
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
    x_scale = [abs(v) if abs(v) > 0 else 1.0 for v in init_list]
    res = scipy.optimize.least_squares(
        residuals,
        init_list,
        bounds=(lb_list, ub_list),
        x_scale=x_scale,
        method='trf',
    )

    fitted_values = [float(x) for x in res.x]
    for p, f_val in zip(params, fitted_values):
        call_kwargs[p] = f_val

    # Evaluate model at fitted value
    sim_theta_fit, _, _, det_factor_fit = calculate_theta_orthotropic(fd_fit, **call_kwargs)
    sim_ratio_fit = -np.real(sim_theta_fit) / np.imag(sim_theta_fit)
    V_signal_fit = det_factor_fit * sim_theta_fit * V_SUM / np.sqrt(2.0)
    sim_in_fit = np.real(V_signal_fit)
    sim_out_fit = np.imag(V_signal_fit)

    is_single = len(params) == 1
    return {
        'param_to_fit': params[0] if is_single else params,
        'fitted_value': fitted_values[0] if is_single else dict(zip(params, fitted_values)),
        'initial_value': init_list[0] if is_single else dict(zip(params, init_list)),
        'bounds': (lb_list[0], ub_list[0]) if is_single else list(zip(lb_list, ub_list)),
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
