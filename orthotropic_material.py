import argparse
import os
import matplotlib.pyplot as plt
import numpy as np

from calculate_theta_orthotropic import calculate_theta_orthotropic
from datacorrection_complex_leaking import datacorrection_complex_leaking
from fit_orthotropic import fit_orthotropic
from GetData_out_in_ratio_f_VSUM import GetData_out_in_ratio_f_VSUM


def run_simulation(
    FileNames_data='PE_N1_0p6GPa_Spot3_horizontal_30k_30Hz_0p15pump_0p1probe_22mV_5X.txt',
    fit_parameter=True,
    param_to_fit='sigma_x_2',
    fit_alpha_T=True,
    initial_val=None,
    param_bounds=None,
    alpha_T_initial_scale=1.0,
    alpha_T_scale_bounds=(0.05, 10.0),
    fit_freq_range=(30.0, 30000.0),
    auto_fc_window=False,
    fit_target='voltage',
    G_12=100e6,
    plot_results=True,
    sim_freq_range=(30.0, 30000.0),
    sim_num_freq=60,
    apply_leaking_correction=True,
    **model_kwargs,
):
    """
    Runs D-TOPS simulation and parameter fitting for a semi-infinite orthotropic
    material over the 30 Hz - 30 kHz experimental frequency range.
    """
    fit_info = None
    active_kwargs = dict(model_kwargs)
    if G_12 is not None:
        active_kwargs['G_12'] = G_12

    # 1. Load experimental data
    exp_loaded = False
    fd = None
    Vcorrected_in = None
    Vcorrected_out = None
    Vcorrected_ratio = None
    V_SUM = None
    short_name = os.path.basename(str(FileNames_data)) if FileNames_data else "Simulation"

    if FileNames_data and str(FileNames_data).strip():
        try:
            V_out_data, V_in_data, V_ratio_data, V_SUM_data, fd = (
                GetData_out_in_ratio_f_VSUM(FileNames_data)
            )
            fd = np.asarray(fd, dtype=float)
            V_SUM = float(np.mean(V_SUM_data) * 4.0)

            if apply_leaking_correction:
                Vcorrected_in, Vcorrected_out, Vcorrected_ratio = (
                    datacorrection_complex_leaking(V_out_data, V_in_data, f=fd)
                )
            else:
                Vcorrected_in = np.asarray(V_in_data, dtype=float)
                Vcorrected_out = np.asarray(V_out_data, dtype=float)
                Vcorrected_ratio = -Vcorrected_in / Vcorrected_out

            exp_loaded = True
            if sim_freq_range is None:
                sim_freq_range = (float(np.min(fd)), float(np.max(fd)))

        except FileNotFoundError as err:
            if fit_parameter:
                raise err
            print(f"Notice: Experimental data file '{FileNames_data}' not found. Running forward simulation only.")

    if sim_freq_range is None:
        sim_freq_range = (30.0, 30000.0)

    # 2. Parameter optimization
    if fit_parameter:
        if not exp_loaded:
            raise ValueError("Fitting requires a valid experimental data file.")

        print("=" * 72)
        print(f"   D-TOPS ORTHOTROPIC PARAMETER FITTING: {short_name}")
        print("=" * 72)
        print(f"Target Parameter    : {param_to_fit}" + (" + alpha_T (CTE)" if fit_alpha_T else ""))
        print(f"Fit Target Objective: {'voltage (in-phase & out-of-phase)' if fit_alpha_T else fit_target}")
        if auto_fc_window:
            print("Fit Frequency Range : Auto window [fc/10, 10*fc]")
        elif fit_freq_range is not None:
            print(f"Fit Frequency Range : {fit_freq_range[0]:.1f} Hz to {fit_freq_range[1]:.1f} Hz")
        else:
            print("Fit Frequency Range : All experimental frequencies")

        fit_info = fit_orthotropic(
            FileNames_data=FileNames_data,
            param_to_fit=param_to_fit,
            fit_alpha_T=fit_alpha_T,
            initial_val=initial_val,
            bounds=param_bounds,
            alpha_T_initial_scale=alpha_T_initial_scale,
            alpha_T_scale_bounds=alpha_T_scale_bounds,
            fit_freq_range=fit_freq_range,
            auto_fc_window=auto_fc_window,
            fit_target=fit_target,
            apply_leaking_correction=apply_leaking_correction,
            **active_kwargs,
        )

        fitted_val = fit_info['fitted_value']
        active_kwargs[param_to_fit] = fitted_val

        print(f"Peak Out-of-Phase fc: {fit_info['fc']:.2f} Hz")
        print(f"Initial {param_to_fit} : {fit_info['initial_value']:.6g}")
        print(f"Optimal {param_to_fit} : {fitted_val:.6g}")

        if fit_info['fitted_alpha_T'] is not None:
            fa = fit_info['fitted_alpha_T']
            active_kwargs['alpha_T_2_x'] = fa['alpha_T_2_x']
            active_kwargs['alpha_T_2_y'] = fa['alpha_T_2_y']
            active_kwargs['alpha_T_2_z'] = fa['alpha_T_2_z']
            print(f"Fitted alpha_T scale: {fa['scale']:.4f}x")
            print(
                f"Fitted alpha_T (x,y,z): ({fa['alpha_T_2_x']:.3e}, "
                f"{fa['alpha_T_2_y']:.3e}, {fa['alpha_T_2_z']:.3e}) K^-1"
            )

        print(f"Optimization Status : {fit_info['message']}")
        print("=" * 72)

    # 3. Forward simulation across 30 Hz - 30 kHz grid
    f_sim = np.logspace(np.log10(sim_freq_range[0]), np.log10(sim_freq_range[1]), sim_num_freq)
    theta, theta_def, theta_air, det_factor = calculate_theta_orthotropic(f_sim, **active_kwargs)

    if V_SUM is None:
        V_SUM = 1.0
    V_signal = det_factor * theta * V_SUM / np.sqrt(2.0)
    sim_ratio = -np.real(theta) / np.imag(theta)

    # 4. Plotting
    if plot_results:
        fig1 = plt.figure(1, figsize=(11, 4.8))
        if hasattr(fig1.canvas, 'manager') and fig1.canvas.manager:
            fig1.canvas.manager.set_window_title('D-TOPS Orthotropic Model - Deflection Angle')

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

        if exp_loaded:
            fig2 = plt.figure(2, figsize=(11.5, 5.2))
            if hasattr(fig2.canvas, 'manager') and fig2.canvas.manager:
                fig2.canvas.manager.set_window_title('D-TOPS Orthotropic Fit vs Experiment')

            if fit_parameter and fit_info:
                used_range = fit_info['fit_freq_range']
                cte_str = ""
                if fit_info['fitted_alpha_T'] is not None:
                    az = fit_info['fitted_alpha_T']['alpha_T_2_z']
                    cte_str = f" | alpha_T_z = {az:.2e} K$^{{-1}}$"
                title_str = (
                    f"D-TOPS Orthotropic Fit ({short_name})\n"
                    f"Fitted {param_to_fit} = {active_kwargs[param_to_fit]:.4g} W/(m·K){cte_str} | "
                    f"Range: {used_range[0]:.1f}–{used_range[1]:.1f} Hz"
                )
            else:
                title_str = f"Orthotropic Model Simulation vs Experiment ({short_name})"
            fig2.suptitle(title_str, fontsize=11, fontweight='bold')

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

            if fit_parameter and fit_info:
                f_min, f_max = fit_info['fit_freq_range']
                plt.axvline(f_min, color='crimson', linestyle=':', linewidth=1.5, label='Fit min $f$')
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
        description='D-TOPS Semi-Infinite Orthotropic Material Simulation & Parameter Fitting (30 Hz - 30 kHz)'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='PE_N1_0p6GPa_Spot3_horizontal_30k_30Hz_0p15pump_0p1probe_22mV_5X.txt',
        help='Data file name or path',
    )
    parser.add_argument('--fit', type=str2bool, nargs='?', const=True, default=True, help='Fit parameter (True/False)')
    parser.add_argument('--param', type=str, default='sigma_x_2', help='Parameter to fit (default: sigma_x_2)')
    parser.add_argument('--fit_alpha_T', type=str2bool, nargs='?', const=True, default=True, help='Also fit bulk CTE alpha_T')
    parser.add_argument('--init', type=float, default=None, help='Initial value for fitted parameter')
    parser.add_argument('--fmin', type=float, default=30.0, help='Minimum frequency for fitting (Hz, default: 30)')
    parser.add_argument('--fmax', type=float, default=30000.0, help='Maximum frequency for fitting (Hz, default: 30000)')
    parser.add_argument('--auto_fc', type=str2bool, nargs='?', const=True, default=False, help='Use [fc/10, 10*fc] window')
    parser.add_argument('--target', type=str, default='voltage', choices=['ratio', 'voltage'], help='Fit target')
    parser.add_argument('--G_12', type=float, default=100e6, help='Interface thermal conductance (W/m^2-K)')
    parser.add_argument('--phi', type=float, default=0.0, help='Beam offset angle relative to x-axis (rad)')

    args = parser.parse_args()

    results = run_simulation(
        FileNames_data=args.data,
        fit_parameter=args.fit,
        param_to_fit=args.param,
        fit_alpha_T=args.fit_alpha_T,
        initial_val=args.init,
        fit_freq_range=(args.fmin, args.fmax),
        auto_fc_window=args.auto_fc,
        fit_target=args.target,
        G_12=args.G_12,
        phi=args.phi,
    )
    plt.show()