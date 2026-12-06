import argparse
import inspect
import matplotlib.pyplot as plt
import numpy as np

from calculate_theta_orthotropic import calculate_theta_orthotropic
from datacorrection_complex_leaking import datacorrection_complex_leaking
from fit_orthotropic import fit_orthotropic
from GetData_out_in_ratio_f_VSUM import GetData_out_in_ratio_f_VSUM


def run_simulation(
    FileNames_data='a1',
    fit_parameter=False,
    param_to_fit='sigma_x_2',
    initial_val=None,
    param_bounds=None,
    fit_freq_range=(3e4, 2e5),
    fit_target='ratio',
    G_12=100e6,
    plot_results=True,
    sim_freq_range=(1e2, 1e6),
    sim_num_freq=40,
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
        Name of parameter to fit (e.g. 'sigma_x_2', 'sigma_y_2', 'sigma_z_2', 'G_12', etc.).
    initial_val : float or None
        Initial guess for the fitted parameter.
    param_bounds : tuple of (float, float) or None
        Bounds (min, max) for fitted parameter.
    fit_freq_range : tuple of (float, float) or None
        (f_min, f_max) frequency range for parameter fitting (Hz).
    fit_target : {'ratio', 'voltage'}
        Objective to optimize: 'ratio' (-Vin/Vout) or 'voltage' (Vin and Vout).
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
    active_kwargs = dict(model_kwargs)
    if G_12 is not None:
        active_kwargs['G_12'] = G_12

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
            V_SUM = float(np.mean(V_SUM_data) * 4.0)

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
            **active_kwargs,
        )

        fitted_val = fit_info['fitted_value']
        active_kwargs[param_to_fit] = fitted_val

        print(f"Initial Value       : {fit_info['initial_value']:.6e}")
        print(f"Optimal Value       : {fitted_val:.6e}")
        print(f"Optimization Status : {fit_info['message']}")
        print("=" * 65)

    # 3. Model forward simulation across dense frequency grid
    f_sim = np.logspace(np.log10(sim_freq_range[0]), np.log10(sim_freq_range[1]), sim_num_freq)
    theta, theta_def, theta_air, det_factor = calculate_theta_orthotropic(f_sim, **active_kwargs)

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
                title_str = (
                    f"D-TOPS Orthotropic Fit ({FileNames_data}): {param_to_fit} = {active_kwargs[param_to_fit]:.4e}\n"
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
    parser.add_argument('--data', type=str, default='a1', help='Data file name (default: a1)')
    parser.add_argument(
        '--fit',
        type=str2bool,
        nargs='?',
        const=True,
        default=False,
        help='Fit unknown parameter (e.g. --fit True or --fit False)',
    )
    parser.add_argument(
        '--param',
        type=str,
        default='sigma_x_2',
        help='Parameter to fit (default: sigma_x_2; e.g. sigma_y_2, sigma_z_2, capac_2)',
    )
    parser.add_argument('--init', type=float, default=None, help='Initial value for fitted parameter')
    parser.add_argument('--fmin', type=float, default=3e4, help='Minimum frequency for fitting (Hz)')
    parser.add_argument('--fmax', type=float, default=2e5, help='Maximum frequency for fitting (Hz)')
    parser.add_argument(
        '--target',
        type=str,
        default='ratio',
        choices=['ratio', 'voltage'],
        help='Fitting objective target (ratio or voltage, default: ratio)',
    )
    parser.add_argument('--sigma_x_2', type=float, default=None, help='In-plane thermal conductivity along polymer draw direction x (W/m-K; default: 15.0)')
    parser.add_argument('--sigma_y_2', type=float, default=None, help='Transverse in-plane thermal conductivity along y (W/m-K; default: 0.20)')
    parser.add_argument('--sigma_z_2', type=float, default=None, help='Transverse cross-plane thermal conductivity along z (W/m-K; default: 0.20)')
    parser.add_argument('--G_12', type=float, default=None, help='Thermal boundary conductance for modeling (W/m^2-K; default: 100e6)')
    parser.add_argument('--phi', type=float, default=None, help='Beam offset angle relative to x-axis (rad; default: 0.0 aligned with high-k draw axis)')

    args = parser.parse_args()

    run_kwargs = {
        'FileNames_data': args.data,
        'fit_parameter': args.fit,
        'param_to_fit': args.param,
        'initial_val': args.init,
        'fit_freq_range': (args.fmin, args.fmax),
        'fit_target': args.target,
    }

    if args.sigma_x_2 is not None:
        run_kwargs['sigma_x_2'] = args.sigma_x_2
    if args.sigma_y_2 is not None:
        run_kwargs['sigma_y_2'] = args.sigma_y_2
    if args.sigma_z_2 is not None:
        run_kwargs['sigma_z_2'] = args.sigma_z_2
    if args.G_12 is not None:
        run_kwargs['G_12'] = args.G_12
    if args.phi is not None:
        run_kwargs['phi'] = args.phi

    results = run_simulation(**run_kwargs)
    plt.show()
