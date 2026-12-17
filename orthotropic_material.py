import argparse
import inspect
import matplotlib.pyplot as plt
import numpy as np

from calculate_theta_orthotropic import calculate_theta_orthotropic
from datacorrection_complex_leaking import datacorrection_complex_leaking
from fit_orthotropic import fit_orthotropic, DEFAULT_DATA_FILENAME, DEFAULT_PARAM_CONFIG
from GetData_out_in_ratio_f_VSUM import GetData_out_in_ratio_f_VSUM
from instrument_response import correct_instrument_response


def run_simulation(
    FileNames_data=DEFAULT_DATA_FILENAME,
    fit_parameter=True,
    #  typically sigma_x_2 the in-plane thermal conductivity along x and alpha_T_2_z the linear CTE along z (cross-plane)
    #  enter as comma-separated list of strings 'sigma_y_2, alpha_T_2_z'  
    #  enter only one parameter to fit as a single string, e.g.,  'sigma_y_2' or 'alpha_T_2_z'
    param_to_fit='sigma_y_2, alpha_T_2_z',     
    initial_val=None,
    param_bounds=None,
    fit_freq_range=(4e3, 200e3),
    fit_target='voltage',
    G_12=None,
    sigma_1=None,
    h_1=None,
    C11_2=None,
    C22_2=None,
    C33_2=None,
    C12_2=None,
    C13_2=None,
    C23_2=None,
    C44_2=None,
    C55_2=None,
    C66_2=None,
    max_fit_points=None,
    plot_results=True,
    sim_freq_range=(4e3, 400e3),
    sim_num_freq=30,
    apply_leaking_correction=True,
    **model_kwargs,
):
    """
    Runs D-TOPS simulation for a semi-infinite orthotropic material and optionally
    fits one unknown parameter to create agreement with experimental data.

    Parameters
    ----------
    FileNames_data : str or None
        Name of experimental data file (without extension or with .txt).
        Searched in current directory, then D-TOPS_thinfilm folder.
    fit_parameter : bool
        If True, optimizes param_to_fit to best match experimental data.
    param_to_fit : str
        Name of parameter to fit (e.g. 'sigma_x_2', 'sigma_y_2', 'sigma_z_2', 'capac_2', 'alpha_T_2_x', etc.).
        Note: The 9 independent elastic constants (C11_2, C22_2, C33_2, C12_2, C13_2, C23_2, C44_2, C55_2, C66_2),
        coating parameters (sigma_1, h_1), and interface conductance (G_12) are fixed parameters
        entered by the user and cannot be used as fitting parameters.
    initial_val : float or None
        Initial guess for the fitted parameter.
    param_bounds : tuple of (float, float) or None
        Bounds (min, max) for fitted parameter.
    fit_freq_range : tuple of (float, float) or None
        (f_min, f_max) frequency range for parameter fitting (Hz).
    fit_target : {'ratio', 'voltage'}
        Objective to optimize: 'ratio' (-Vin/Vout) or 'voltage' (Vin and Vout).
    G_12 : float or None
        Thermal boundary conductance at coating/bulk interface (W/m^2-K). Fixed user parameter.
    sigma_1 : float or None
        Metal coating thermal conductivity (W/m-K). Fixed user parameter.
    h_1 : float or None
        Metal coating thickness (m). Fixed user parameter.
    C11_2, C22_2, C33_2, C12_2, C13_2, C23_2, C44_2, C55_2, C66_2 : float or None
        The 9 independent elastic stiffness constants of the orthotropic bulk material (Pa).
        Fixed parameters entered by the user.
    plot_results : bool
        If True, generates comparison plots.
    sim_freq_range : tuple of (float, float)
        Frequency range (f_start, f_stop) for model simulation curves.
    sim_num_freq : int
        Number of logarithmic frequency points for simulation.
    apply_leaking_correction : bool
        Whether to apply complex leaking instrumental correction.
    **model_kwargs : dict
        Additional parameter overrides passed to calculate_theta_orthotropic.

    Returns
    -------
    dict
        Dictionary containing frequencies, model outputs, experimental data,
        and fitted parameter information.
    """
    fit_info = None
    # Parameter cascading priority:
    # 1. Base defaults from DEFAULT_PARAM_CONFIG in fit_orthotropic.py
    # 2. Overridden by explicit keyword arguments and model_kwargs
    active_kwargs = {
        k: v['default']
        for k, v in DEFAULT_PARAM_CONFIG.items()
        if 'default' in v
    }
    # Update from model_kwargs
    active_kwargs.update({k: v for k, v in model_kwargs.items() if v is not None})

    # Fixed user parameters explicitly passed take precedence
    user_fixed = {
        'G_12': G_12,
        'sigma_1': sigma_1,
        'h_1': h_1,
        'C11_2': C11_2,
        'C22_2': C22_2,
        'C33_2': C33_2,
        'C12_2': C12_2,
        'C13_2': C13_2,
        'C23_2': C23_2,
        'C44_2': C44_2,
        'C55_2': C55_2,
        'C66_2': C66_2,
    }
    active_kwargs.update({k: v for k, v in user_fixed.items() if v is not None})

    # Normalize any elastic constant aliases passed in model_kwargs (e.g. c12_2 -> C12_2)
    elastic_map = {
        'C11_2': 'C11_2', 'C22_2': 'C22_2', 'C33_2': 'C33_2',
        'C12_2': 'C12_2', 'C13_2': 'C13_2', 'C23_2': 'C23_2',
        'C44_2': 'C44_2', 'C55_2': 'C55_2', 'C66_2': 'C66_2',
    }
    for k, v in list(active_kwargs.items()):
        ku = k.upper()
        if ku in elastic_map and k != elastic_map[ku]:
            active_kwargs[elastic_map[ku]] = v

    # 1. Experimental data loading (if requested or available)
    exp_loaded = False
    fd = None
    Vcorrected_in = None
    Vcorrected_out = None
    Vcorrected_ratio = None
    V_SUM = None

    if FileNames_data and str(FileNames_data).strip():
        try:
            V_out_data, V_in_data, V_ratio_data, V_SUM_data, fd = (
                GetData_out_in_ratio_f_VSUM(FileNames_data)
            )
            V_out_data = V_out_data-0.40e-6*fd/5e5       # correction for coherent pickup for 2 V amplitude drive used Dec 15, 2026
            V_in_data = V_in_data-0.27e-6*fd/5e5
            V_SUM = float(np.mean(V_SUM_data) * 4.0)

            if apply_leaking_correction:
                Vcorrected_in, Vcorrected_out, Vcorrected_ratio = correct_instrument_response(V_out_data, V_in_data, fd, method="physics")


            else:
                Vcorrected_in = np.asarray(V_in_data, dtype=float)
                Vcorrected_out = np.asarray(V_out_data, dtype=float)
                Vcorrected_ratio = -Vcorrected_in / Vcorrected_out

            exp_loaded = True
        except FileNotFoundError as err:
            if fit_parameter:
                raise err
            print(f"Notice: Experimental data file '{FileNames_data}' not found. Running forward simulation only.")

    # 2. Parameter optimization
    if fit_parameter:
        if not exp_loaded:
            raise ValueError("Fitting requires a valid experimental data file.")

        print("=" * 65)
        print(f"   D-TOPS ORTHOTROPIC PARAMETER FITTING ({FileNames_data})")
        print("=" * 65)
        print(f"Target Parameter    : {param_to_fit}")
        print(f"Fit Target Objective: {fit_target}")
        if fit_freq_range is not None:
            print(f"Fit Frequency Range : {fit_freq_range[0]:.2e} Hz to {fit_freq_range[1]:.2e} Hz")
        else:
            print("Fit Frequency Range : All experimental frequencies")

        fit_info = fit_orthotropic(
            FileNames_data=FileNames_data,
            param_to_fit=param_to_fit,
            initial_val=initial_val,
            bounds=param_bounds,
            fit_freq_range=fit_freq_range,
            fit_target=fit_target,
            apply_leaking_correction=apply_leaking_correction,
            max_fit_points=max_fit_points,
            **active_kwargs,
        )

        fitted_val = fit_info['fitted_value']
        if 'active_parameters' in fit_info:
            active_kwargs.update(fit_info['active_parameters'])
        elif isinstance(param_to_fit, str):
            active_kwargs[param_to_fit] = fitted_val

        if isinstance(fit_info['fitted_value'], dict):
            for p, v in fit_info['fitted_value'].items():
                init_v = fit_info['initial_value'].get(p, 0.0)
                print(f"Parameter '{p}': Initial = {init_v:.6e}, Optimal = {v:.6e}")
        else:
            print(f"Initial Value       : {fit_info['initial_value']:.6e}")
            print(f"Optimal Value       : {fitted_val:.6e}")
        print(f"Optimization Status : {fit_info['message']}")
        print("=" * 65)

    # 3. Model forward simulation across dense frequency grid
    f_sim = np.logspace(np.log10(sim_freq_range[0]), np.log10(sim_freq_range[1]), sim_num_freq)
    calc_sig = inspect.signature(calculate_theta_orthotropic)
    forward_kwargs = {k: v for k, v in active_kwargs.items() if k in calc_sig.parameters}
    theta, theta_def, theta_air, det_factor = calculate_theta_orthotropic(f_sim, **forward_kwargs)

    if V_SUM is None:
        V_SUM = 1.0
    V_signal = det_factor * theta * V_SUM / np.sqrt(2.0)
    sim_ratio = -np.real(theta) / np.imag(theta)

    # 4. Plotting
    if plot_results:
        # Plot 1: Deflection angle theta
        fig1 = plt.figure(1, figsize=(11, 4.8))
        fig1.canvas.manager.set_window_title('D-TOPS Orthotropic Model - Deflection Angle') if hasattr(fig1.canvas, 'manager') and fig1.canvas.manager else None

        plt.subplot(1, 2, 1)
        plt.semilogx(f_sim, 1e6 * np.real(theta), 'k-', linewidth=1.8, label=r'In-phase $\theta_{in}$')
        plt.semilogx(f_sim, 1e6 * np.imag(theta), 'k--', linewidth=1.8, label=r'Out-of-phase $\theta_{out}$')
        plt.xlabel('Frequency $f$ (Hz)', fontsize=12)
        plt.ylabel(r'Deflection Angle ($\mu$rad)', fontsize=12)
        plt.title(r'Probe Beam Deflection Angle $\theta$', fontsize=12, fontweight='bold')
        plt.grid(True, which='both', linestyle=':', alpha=0.6)
        plt.legend(fontsize=11)

        plt.subplot(1, 2, 2)
        plt.loglog(f_sim, sim_ratio, 'k-', linewidth=1.8, label=r'Model Ratio $-\theta_{in}/\theta_{out}$')
        plt.xlabel('Frequency $f$ (Hz)', fontsize=12)
        plt.ylabel('Ratio', fontsize=12)
        plt.title(r'Ratio $-\mathrm{Re}(\theta)/\mathrm{Im}(\theta)$', fontsize=12, fontweight='bold')
        plt.grid(True, which='both', linestyle=':', alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()

        # Plot 2: Model vs Experiment
        if exp_loaded:
            fig2 = plt.figure(2, figsize=(11, 5.0))
            fig2.canvas.manager.set_window_title('D-TOPS Orthotropic Model vs Experiment') if hasattr(fig2.canvas, 'manager') and fig2.canvas.manager else None

            title_str = f"Orthotropic Model Simulation vs Experiment ({FileNames_data})"
            if fit_parameter and fit_info:
                if isinstance(fit_info['fitted_value'], dict):
                    fit_str = ", ".join(f"{p} = {v:.4e}" for p, v in fit_info['fitted_value'].items())
                else:
                    fit_str = f"{param_to_fit} = {active_kwargs.get(param_to_fit, fitted_val):.4e}"
                title_str = (
                    f"D-TOPS Orthotropic Fit ({FileNames_data}): {fit_str}\n"
                    f"Fit Range: {f'{fit_freq_range[0]:.1e} to {fit_freq_range[1]:.1e} Hz' if fit_freq_range else 'All'}"
                )
            fig2.suptitle(title_str, fontsize=12, fontweight='bold')

            plt.subplot(1, 2, 1)
            plt.semilogx(f_sim, 1e6 * np.real(V_signal), 'k-', linewidth=1.8, label='Sim In-phase')
            plt.semilogx(f_sim, 1e6 * np.imag(V_signal), 'k--', linewidth=1.8, label='Sim Out-of-phase')
            plt.semilogx(fd, 1e6 * Vcorrected_in, 'bo', markersize=4, label='Exp In-phase')
            plt.semilogx(fd, 1e6 * Vcorrected_out, 'rs', markersize=4, label='Exp Out-of-phase')
            plt.xlabel('Frequency $f$ (Hz)', fontsize=12)
            plt.ylabel(r'Lock-in Signal ($\mu$V)', fontsize=12)
            plt.title('Signal Voltages', fontsize=11)
            plt.grid(True, which='both', linestyle=':', alpha=0.6)
            plt.legend(fontsize=10)

            plt.subplot(1, 2, 2)
            label_sim = f"Sim Ratio ({'Fitted' if fit_parameter else 'Model'})"
            plt.loglog(f_sim, sim_ratio, 'k-', linewidth=2.0, label=label_sim)
            plt.loglog(fd, Vcorrected_ratio, 'b^', markersize=5, label='Exp Ratio $-V_{in}/V_{out}$')

            if fit_freq_range is not None:
                f_min, f_max = fit_freq_range
                if f_min is not None:
                    plt.axvline(f_min, color='crimson', linestyle=':', linewidth=1.5, label='Fit min $f$')
                if f_max is not None:
                    plt.axvline(f_max, color='crimson', linestyle='--', linewidth=1.5, label='Fit max $f$')

            plt.xlabel('Frequency $f$ (Hz)', fontsize=12)
            plt.ylabel('Ratio', fontsize=12)
            plt.title('Ratio Comparison', fontsize=11)
            plt.grid(True, which='both', linestyle=':', alpha=0.6)
            plt.legend(fontsize=10)
            plt.tight_layout()

    return {
        'f': f_sim,
        'theta': theta,
        'theta_deformation': theta_def,
        'theta_dndT_air': theta_air,
        'V_signal': V_signal,
        'det_factor': det_factor,
        'sim_ratio': sim_ratio,
        'fd': fd,
        'Vcorrected_in': Vcorrected_in,
        'Vcorrected_out': Vcorrected_out,
        'Vcorrected_ratio': Vcorrected_ratio,
        'fit_info': fit_info,
        'active_parameters': active_kwargs,
    }


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='D-TOPS Semi-Infinite Orthotropic Material Simulation & Parameter Fitting'
    )

    # 1. Fitting parameters
    fit_group = parser.add_argument_group('Fitting parameters')
    fit_group.add_argument(
        '--data',
        type=str,
        default=None,
        help=f'Data file name (default in run_simulation: {DEFAULT_DATA_FILENAME})',
    )
    fit_group.add_argument(
        '--fit',
        type=str2bool,
        nargs='?',
        const=True,
        default=None,
        help='Fit unknown parameter (e.g. --fit True or --fit False)',
    )
    fit_group.add_argument(
        '--param',
        nargs='+',
        default=None,
        help='Parameter(s) to fit (default: sigma_x_2; e.g. --param sigma_x_2 or --param sigma_x_2 alpha_T_2_z)',
    )
    fit_group.add_argument(
        '--init',
        type=float,
        nargs='+',
        default=None,
        help='Initial value(s) for fitted parameter(s)',
    )
    fit_group.add_argument(
        '--bounds',
        type=float,
        nargs='+',
        default=None,
        help='Search bounds for fitted parameter(s): min max (1 param) or min1 max1 min2 max2 (2 params)',
    )
    fit_group.add_argument('--fmin', type=float, default=None, help='Minimum frequency for fitting (Hz)')
    fit_group.add_argument('--fmax', type=float, default=None, help='Maximum frequency for fitting (Hz)')
    fit_group.add_argument(
        '--target',
        type=str,
        default=None,
        choices=['ratio', 'voltage'],
        help='Fitting objective target (ratio or voltage)',
    )
    fit_group.add_argument(
        '--leaking',
        type=str2bool,
        default=None,
        help='Apply instrumental leaking correction (--leaking True / --leaking False)',
    )
    fit_group.add_argument(
        '--max_fit_points',
        type=int,
        default=None,
        help='Subsample frequency iterations for fast convergence (e.g. 12)',
    )

    # 2. Material properties
    mat_group = parser.add_argument_group('Material properties')
    mat_group.add_argument('--sigma_x_2', type=float, default=None, help='In-plane thermal conductivity along x / draw direction (W/m-K)')
    mat_group.add_argument('--sigma_y_2', type=float, default=None, help='Transverse in-plane thermal conductivity along y (W/m-K)')
    mat_group.add_argument('--sigma_z_2', type=float, default=None, help='Transverse cross-plane thermal conductivity along z (W/m-K)')
    mat_group.add_argument('--capac_2', type=float, default=None, help='Volumetric heat capacity of bulk material (J/m^3-K)')
    mat_group.add_argument('--rho_2', type=float, default=None, help='Mass density of bulk material (kg/m^3)')
    mat_group.add_argument('--alpha_T_2_x', type=float, default=None, help='Linear CTE along x (1/K)')
    mat_group.add_argument('--alpha_T_2_y', type=float, default=None, help='Linear CTE along y (1/K)')
    mat_group.add_argument('--alpha_T_2_z', type=float, default=None, help='Linear CTE along z (1/K)')
    mat_group.add_argument('--C11_2', '--c11_2', dest='C11_2', type=float, default=None, help='Elastic stiffness constant C11_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C22_2', '--c22_2', dest='C22_2', type=float, default=None, help='Elastic stiffness constant C22_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C33_2', '--c33_2', dest='C33_2', type=float, default=None, help='Elastic stiffness constant C33_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C12_2', '--c12_2', dest='C12_2', type=float, default=None, help='Elastic stiffness constant C12_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C13_2', '--c13_2', dest='C13_2', type=float, default=None, help='Elastic stiffness constant C13_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C23_2', '--c23_2', dest='C23_2', type=float, default=None, help='Elastic stiffness constant C23_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C44_2', '--c44_2', dest='C44_2', type=float, default=None, help='Elastic stiffness constant C44_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C55_2', '--c55_2', dest='C55_2', type=float, default=None, help='Elastic stiffness constant C55_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--C66_2', '--c66_2', dest='C66_2', type=float, default=None, help='Elastic stiffness constant C66_2 (Pa; fixed user parameter)')
    mat_group.add_argument('--G_12', type=float, default=None, help='Thermal boundary conductance at coating/bulk interface (W/m^2-K; fixed user parameter)')
    mat_group.add_argument('--h_1', type=float, default=None, help='Metal coating thickness (m; fixed user parameter)')
    mat_group.add_argument('--sigma_1', type=float, default=None, help='Metal coating thermal conductivity (W/m-K; fixed user parameter)')
    mat_group.add_argument('--capac_1', type=float, default=None, help='Metal coating volumetric heat capacity (J/m^3-K)')
    mat_group.add_argument('--alpha_T_1', type=float, default=None, help='Metal coating linear CTE (1/K)')
    mat_group.add_argument('--rho_1', type=float, default=None, help='Metal coating mass density (kg/m^3)')

    # 3. Experimental parameters
    exp_group = parser.add_argument_group('Experimental parameters')
    exp_group.add_argument('--w_rms', type=float, default=None, help='RMS laser beam 1/e^2 radius (m)')
    exp_group.add_argument('--r_0', type=float, default=None, help='Pump-probe beam offset (m)')
    exp_group.add_argument('--phi', type=float, default=None, help='Beam offset angle relative to x-axis (rad)')
    exp_group.add_argument('--A_0', type=float, default=None, help='Absorbed pump laser power amplitude (W)')
    exp_group.add_argument('--incident_pump', type=float, default=None, help='Incident pump power (W)')
    exp_group.add_argument('--sample_absorbance', type=float, default=None, help='Sample optical absorbance')
    exp_group.add_argument('--lens_magnification', type=float, default=None, help='Objective lens magnification')
    exp_group.add_argument('--lens_transmittance', type=float, default=None, help='Objective lens transmittance')
    exp_group.add_argument('--w_1_d', type=float, default=None, help='Probe beam radius at detector (m)')
    exp_group.add_argument('--det_factor', type=float, default=None, help='Detection conversion factor')

    # 4. Simulation curve options
    sim_group = parser.add_argument_group('Simulation options')
    sim_group.add_argument('--sim_fmin', type=float, default=None, help='Simulation frequency curve min (Hz)')
    sim_group.add_argument('--sim_fmax', type=float, default=None, help='Simulation frequency curve max (Hz)')
    sim_group.add_argument('--sim_num_freq', type=int, default=None, help='Number of simulation frequency points')
    sim_group.add_argument('--plot', type=str2bool, default=None, help='Plot results (--plot True / --plot False)')

    args = parser.parse_args()

    # Build run_kwargs with only the options explicitly supplied on the command line
    run_kwargs = {}
    if args.data is not None:
        run_kwargs['FileNames_data'] = args.data
    if args.fit is not None:
        run_kwargs['fit_parameter'] = args.fit
    if args.param is not None:
        run_kwargs['param_to_fit'] = args.param[0] if len(args.param) == 1 else args.param
    if args.init is not None:
        run_kwargs['initial_val'] = args.init[0] if len(args.init) == 1 else args.init
    if args.bounds is not None:
        if len(args.bounds) == 2:
            run_kwargs['param_bounds'] = (args.bounds[0], args.bounds[1])
        elif len(args.bounds) == 4:
            run_kwargs['param_bounds'] = ((args.bounds[0], args.bounds[1]), (args.bounds[2], args.bounds[3]))
        else:
            run_kwargs['param_bounds'] = tuple(args.bounds)
    if args.fmin is not None or args.fmax is not None:
        run_kwargs['fit_freq_range'] = (args.fmin, args.fmax)
    if args.target is not None:
        run_kwargs['fit_target'] = args.target
    if args.leaking is not None:
        run_kwargs['apply_leaking_correction'] = args.leaking
    if args.plot is not None:
        run_kwargs['plot_results'] = args.plot
    if args.sim_fmin is not None or args.sim_fmax is not None:
        s_min = args.sim_fmin if args.sim_fmin is not None else 30.0
        s_max = args.sim_fmax if args.sim_fmax is not None else 30e3
        run_kwargs['sim_freq_range'] = (s_min, s_max)
    if args.sim_num_freq is not None:
        run_kwargs['sim_num_freq'] = args.sim_num_freq

    # Direct model and experiment parameter overrides forwarded via **model_kwargs
    model_param_names = [
        'sigma_x_2', 'sigma_y_2', 'sigma_z_2', 'capac_2', 'rho_2',
        'alpha_T_2_x', 'alpha_T_2_y', 'alpha_T_2_z',
        'C11_2', 'C22_2', 'C33_2', 'C12_2', 'C13_2', 'C23_2', 'C44_2', 'C55_2', 'C66_2',
        'G_12', 'h_1', 'sigma_1', 'capac_1', 'alpha_T_1', 'rho_1',
        'w_rms', 'r_0', 'phi', 'A_0', 'incident_pump', 'sample_absorbance',
        'lens_magnification', 'lens_transmittance', 'w_1_d', 'det_factor',
        'max_fit_points',
    ]
    for key in model_param_names:
        val = getattr(args, key, None)
        if val is not None:
            run_kwargs[key] = val

    results = run_simulation(**run_kwargs)
    plt.show()
