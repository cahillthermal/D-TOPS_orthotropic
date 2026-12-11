import numpy as np
from calculate_theta_orthotropic import calculate_theta_orthotropic
from fit_orthotropic import fit_orthotropic
from simpson_inte import simpson_inte


def test_simpson_inte_basic():
    # Integrate sin(x) from 0 to pi: exact is 2.0
    x = np.linspace(0, np.pi, 101)
    dx = x[1] - x[0]
    y = np.sin(x)
    val = simpson_inte(y, dx)
    assert np.isclose(val, 2.0, rtol=1e-5)


def test_calculate_theta_orthotropic_forward():
    # 1. Verification against original PBD_orthotropic.m legacy benchmark values
    ff = np.logspace(np.log10(1e6), np.log10(1e2), 5)
    matlab_kwargs = dict(
        sigma_x_2=0.2, sigma_y_2=0.3, sigma_z_2=0.4,
        capac_2=1.72e6, rho_2=980.0,
        alpha_T_2_x=20e-6, alpha_T_2_y=15e-6, alpha_T_2_z=30e-6,
        C11_2=210e9, C22_2=230e9, C33_2=200e9,
        C12_2=100e9, C13_2=50e9, C23_2=70e9,
        C44_2=50e9, C55_2=40e9, C66_2=80e9,
        phi=np.pi / 2, G_12=100e6,
    )
    theta_dyn, _, _, det_factor = calculate_theta_orthotropic(ff, quasi_static=False, **matlab_kwargs)
    assert len(theta_dyn) == 5
    assert det_factor > 0
    ratios_dyn = -np.real(theta_dyn) / np.imag(theta_dyn)
    ref_ratios = np.array([0.11014319, 0.42341518, 0.86342871, 1.89451937, 5.37447123])
    np.testing.assert_allclose(ratios_dyn, ref_ratios, rtol=1e-5)

    # 2. Forward calculation with new default oriented polyethylene parameters
    theta_pe, theta_def_pe, _, _ = calculate_theta_orthotropic(ff)
    assert len(theta_pe) == 5
    ratios_pe = -np.real(theta_pe) / np.imag(theta_pe)
    assert np.all(ratios_pe > 0)
    # Ratios increase monotonically as frequency decreases from 1 MHz to 100 Hz
    assert np.all(np.diff(ratios_pe) > 0)


def test_fit_orthotropic_disallows_G12():
    # Verify that G_12 cannot be used as a fitting parameter
    try:
        fit_orthotropic('a1', param_to_fit='G_12')
        assert False, "Expected ValueError when attempting to fit G_12"
    except ValueError as e:
        assert "cannot be used as a fitting parameter" in str(e)


def test_fit_orthotropic_with_custom_G12():
    # Synthesize data with a custom fixed G_12 = 75e6 and known sigma_x_2 = 22.0 W/m-K
    fd = np.logspace(3, 5, 8)
    true_sigmax = 22.0
    custom_g12 = 75e6
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, sigma_x_2=true_sigmax, G_12=custom_g12)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_custom_g12.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='sigma_x_2',
            initial_val=15.0,
            fit_target='ratio',
            apply_leaking_correction=False,
            G_12=custom_g12,
        )
        assert res['success'] is True
        np.testing.assert_allclose(res['fitted_value'], true_sigmax, rtol=1e-3)
    finally:
        import os
        if os.path.exists(syn_file):
            os.remove(syn_file)


def test_fit_orthotropic_recovery():
    # Synthesize data with known transverse sigma_z_2 = 0.35 W/m-K
    fd = np.logspace(3, 5, 8)
    true_val = 0.35
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, sigma_z_2=true_val)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_ortho.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='sigma_z_2',
            initial_val=0.20,
            fit_target='ratio',
            apply_leaking_correction=False,
        )
        assert res['success'] is True
        np.testing.assert_allclose(res['fitted_value'], true_val, rtol=1e-3)
    finally:
        import os
        if os.path.exists(syn_file):
            os.remove(syn_file)


def test_fit_orthotropic_sigmax_recovery():
    # Synthesize data with known in-plane draw conductivity sigma_x_2 = 18.5 W/m-K
    fd = np.logspace(3, 5, 8)
    true_sigmax = 18.5
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, sigma_x_2=true_sigmax)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_sigmax.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='sigma_x_2',
            initial_val=15.0,
            fit_target='ratio',
            apply_leaking_correction=False,
        )
        assert res['success'] is True
        np.testing.assert_allclose(res['fitted_value'], true_sigmax, rtol=1e-3)
    finally:
        import os
        if os.path.exists(syn_file):
            os.remove(syn_file)


def test_parameter_cascading_and_run_simulation():
    from orthotropic_material import run_simulation
    # Test that run_simulation executes with defaults (using max_fit_points for fast testing)
    res = run_simulation(fit_parameter=True, plot_results=False, max_fit_points=6)
    assert res is not None
    assert 'fit_info' in res
    assert res['fit_info']['param_to_fit'] == 'sigma_x_2'
    assert res['fit_info']['initial_value'] == 15.0  # From DEFAULT_PARAM_CONFIG

    # Test that higher level overrides propagate to active_parameters and simulation
    res_override = run_simulation(
        fit_parameter=False,
        plot_results=False,
        sigma_x_2=25.0,
        G_12=80e6,
        w_rms=12e-6,
    )
    assert res_override['active_parameters']['sigma_x_2'] == 25.0
    assert res_override['active_parameters']['G_12'] == 80e6
    assert res_override['active_parameters']['w_rms'] == 12e-6


if __name__ == '__main__':
    print("Running test_simpson_inte_basic...")
    test_simpson_inte_basic()
    print("Running test_calculate_theta_orthotropic_forward...")
    test_calculate_theta_orthotropic_forward()
    print("Running test_fit_orthotropic_disallows_G12...")
    test_fit_orthotropic_disallows_G12()
    print("Running test_fit_orthotropic_with_custom_G12...")
    test_fit_orthotropic_with_custom_G12()
    print("Running test_fit_orthotropic_recovery...")
    test_fit_orthotropic_recovery()
    print("Running test_fit_orthotropic_sigmax_recovery...")
    test_fit_orthotropic_sigmax_recovery()
    print("Running test_parameter_cascading_and_run_simulation...")
    test_parameter_cascading_and_run_simulation()
    print("All tests passed successfully!")
