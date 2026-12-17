import numpy as np
from calculate_theta_orthotropic import calculate_theta_orthotropic
from fit_orthotropic import fit_orthotropic, DEFAULT_PARAM_CONFIG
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
        w_rms=8.3e-6, r_0=9.8e-6,
        A_0=0.3e-3, flag_vacuum=0,
        h_1=85e-9, sigma_1=165.0, capac_1=2.42e6, alpha_T_1=23.1e-6, rho_1=2.70e3,
        C11_0_1=107.4e9, C12_0_1=60.5e9, C44_0_1=28.3e9, flag_texture=1,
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
    np.testing.assert_allclose(ratios_dyn, ref_ratios, rtol=1e-3)

    # 2. Forward calculation with new default oriented polyethylene parameters
    theta_pe, theta_def_pe, _, _ = calculate_theta_orthotropic(ff)
    assert len(theta_pe) == 5
    ratios_pe = -np.real(theta_pe) / np.imag(theta_pe)
    # Ratios increase monotonically as frequency decreases from 1 MHz to 100 Hz
    assert np.all(np.diff(ratios_pe) > 0)
    assert ratios_pe[-1] > 0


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
    model_params = {k: v['default'] for k, v in DEFAULT_PARAM_CONFIG.items() if 'default' in v}
    model_params['sigma_x_2'] = true_sigmax
    model_params['G_12'] = custom_g12
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, **model_params)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_custom_g12.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='sigma_x_2',
            initial_val=15.0,
            bounds=(1.0, 50.0),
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
    model_params = {k: v['default'] for k, v in DEFAULT_PARAM_CONFIG.items() if 'default' in v}
    model_params['sigma_z_2'] = true_val
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, **model_params)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_ortho.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='sigma_z_2',
            initial_val=0.20,
            bounds=(0.01, 10.0),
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
    model_params = {k: v['default'] for k, v in DEFAULT_PARAM_CONFIG.items() if 'default' in v}
    model_params['sigma_x_2'] = true_sigmax
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, **model_params)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_sigmax.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='sigma_x_2',
            initial_val=15.0,
            bounds=(1.0, 50.0),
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
    from fit_orthotropic import DEFAULT_PARAM_CONFIG
    # Test that run_simulation executes with defaults (using max_fit_points for fast testing)
    res = run_simulation(fit_parameter=True, plot_results=False, max_fit_points=6)
    assert res is not None
    assert 'fit_info' in res
    cur_param = res['fit_info']['param_to_fit']
    cur_params = [cur_param] if isinstance(cur_param, str) else list(cur_param)
    for p in cur_params:
        assert p in DEFAULT_PARAM_CONFIG
    if isinstance(cur_param, str):
        assert res['fit_info']['initial_value'] == DEFAULT_PARAM_CONFIG[cur_param]['default']
    else:
        for p in cur_params:
            assert res['fit_info']['initial_value'][p] == DEFAULT_PARAM_CONFIG[p]['default']

    # Check that un-fitted parameters default to DEFAULT_PARAM_CONFIG
    for other_p in ('sigma_x_2', 'sigma_y_2', 'sigma_z_2'):
        if other_p not in cur_params:
            assert res['active_parameters'][other_p] == DEFAULT_PARAM_CONFIG[other_p]['default']

    # Test that higher level overrides propagate to active_parameters and simulation
    res_override = run_simulation(
        fit_parameter=False,
        plot_results=False,
        sigma_x_2=25.0,
        G_12=80e6,
        w_rms=12e-6,
    )
    assert res_override['active_parameters']['sigma_x_2'] == 25.0
    assert res_override['active_parameters']['sigma_y_2'] == DEFAULT_PARAM_CONFIG['sigma_y_2']['default']
    assert res_override['active_parameters']['G_12'] == 80e6
    assert res_override['active_parameters']['w_rms'] == 12e-6


def test_thermal_conductivity_hierarchy():
    from orthotropic_material import run_simulation
    import copy

    # Verify that changing DEFAULT_PARAM_CONFIG overrides calculate_theta_orthotropic signature defaults
    orig_config = copy.deepcopy(DEFAULT_PARAM_CONFIG)
    try:
        # Change thermal conductivities in DEFAULT_PARAM_CONFIG
        DEFAULT_PARAM_CONFIG['sigma_y_2']['default'] = 0.88
        DEFAULT_PARAM_CONFIG['sigma_z_2']['default'] = 0.99
        DEFAULT_PARAM_CONFIG['sigma_1']['default'] = 45.0

        # Run forward simulation without explicit overrides
        res = run_simulation(fit_parameter=False, plot_results=False)
        assert res['active_parameters']['sigma_y_2'] == 0.88
        assert res['active_parameters']['sigma_z_2'] == 0.99
        assert res['active_parameters']['sigma_1'] == 45.0

        # Explicit argument at run_simulation level must take precedence over DEFAULT_PARAM_CONFIG
        res_explicit = run_simulation(fit_parameter=False, plot_results=False, sigma_y_2=1.23)
        assert res_explicit['active_parameters']['sigma_y_2'] == 1.23
        assert res_explicit['active_parameters']['sigma_z_2'] == 0.99
    finally:
        DEFAULT_PARAM_CONFIG.clear()
        DEFAULT_PARAM_CONFIG.update(orig_config)


def test_elastic_constants_and_coating_not_fittable():
    # Verify that all 9 elastic constants cannot be used as fitting parameters
    nine_constants = [
        'C11_2', 'C22_2', 'C33_2', 'C12_2', 'C13_2', 'C23_2', 'C44_2', 'C55_2', 'C66_2',
        'c12_2', 'c13_2', 'c23_2'
    ]
    for param in nine_constants:
        try:
            fit_orthotropic('a1', param_to_fit=param)
            assert False, f"Expected ValueError when fitting elastic constant {param}"
        except ValueError as e:
            assert "elastic constant and cannot be used as a fitting parameter" in str(e)

    # Verify that sigma_1 and h_1 cannot be used as fitting parameters
    for param in ('sigma_1', 'h_1', 'Sigma_1', 'H_1'):
        try:
            fit_orthotropic('a1', param_to_fit=param)
            assert False, f"Expected ValueError when fitting {param}"
        except ValueError as e:
            assert "cannot be used as a fitting parameter" in str(e)


def test_default_param_config_treatment_of_elastic_constants():
    from fit_orthotropic import DEFAULT_PARAM_CONFIG, default_param_config, ORTHOTROPIC_ELASTIC_CONSTANTS
    assert len(ORTHOTROPIC_ELASTIC_CONSTANTS) == 9
    assert default_param_config is DEFAULT_PARAM_CONFIG

    # All 9 elastic constants must be in DEFAULT_PARAM_CONFIG with defaults, but NO bounds
    for ec in ORTHOTROPIC_ELASTIC_CONSTANTS:
        assert ec in DEFAULT_PARAM_CONFIG, f"Missing {ec} in DEFAULT_PARAM_CONFIG"
        assert 'default' in DEFAULT_PARAM_CONFIG[ec]
        assert 'bounds' not in DEFAULT_PARAM_CONFIG[ec], f"{ec} should not have bounds"

    # sigma_1 and h_1 must also have defaults but NO bounds
    assert 'sigma_1' in DEFAULT_PARAM_CONFIG
    assert 'bounds' not in DEFAULT_PARAM_CONFIG['sigma_1']
    assert 'h_1' in DEFAULT_PARAM_CONFIG
    assert 'bounds' not in DEFAULT_PARAM_CONFIG['h_1']


def test_user_fixed_elastic_constants_propagation():
    from orthotropic_material import run_simulation
    # Test setting fixed elastic constants, sigma_1, and h_1 directly in run_simulation
    res = run_simulation(
        fit_parameter=False,
        plot_results=False,
        C12_2=3.1e9,
        C13_2=3.2e9,
        C23_2=2.8e9,
        sigma_1=45.0,
        h_1=95e-9,
    )
    assert res['active_parameters']['C12_2'] == 3.1e9
    assert res['active_parameters']['C13_2'] == 3.2e9
    assert res['active_parameters']['C23_2'] == 2.8e9
    assert res['active_parameters']['sigma_1'] == 45.0
    assert res['active_parameters']['h_1'] == 95e-9


def test_fit_orthotropic_two_parameters():
    # Synthesize data with known sigma_x_2 = 320.0 and alpha_T_2_z = 3.0e-6
    fd = np.logspace(3, 5, 8)
    true_sigmax = 320.0
    true_alphaz = 3.0e-6
    model_params = {k: v['default'] for k, v in DEFAULT_PARAM_CONFIG.items() if 'default' in v}
    model_params['sigma_x_2'] = true_sigmax
    model_params['alpha_T_2_z'] = true_alphaz
    model_params['phi'] = 0.0
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, **model_params)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_two_param.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit=['sigma_x_2', 'alpha_T_2_z'],
            initial_val=[350.0, 2.5e-6],
            bounds=[(200.0, 500.0), (1.0e-6, 6.0e-6)],
            fit_target='ratio',
            apply_leaking_correction=False,
            phi=0.0,
        )
        assert res['success'] is True
        assert isinstance(res['fitted_value'], dict)
        np.testing.assert_allclose(res['fitted_value']['sigma_x_2'], true_sigmax, rtol=1e-2)
        np.testing.assert_allclose(res['fitted_value']['alpha_T_2_z'], true_alphaz, rtol=1e-2)
    finally:
        import os
        if os.path.exists(syn_file):
            os.remove(syn_file)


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
    print("Running test_fit_orthotropic_two_parameters...")
    test_fit_orthotropic_two_parameters()
    print("Running test_parameter_cascading_and_run_simulation...")
    test_parameter_cascading_and_run_simulation()
    print("Running test_thermal_conductivity_hierarchy...")
    test_thermal_conductivity_hierarchy()
    print("Running test_elastic_constants_and_coating_not_fittable...")
    test_elastic_constants_and_coating_not_fittable()
    print("Running test_default_param_config_treatment_of_elastic_constants...")
    test_default_param_config_treatment_of_elastic_constants()
    print("Running test_user_fixed_elastic_constants_propagation...")
    test_user_fixed_elastic_constants_propagation()
    print("All tests passed successfully!")
