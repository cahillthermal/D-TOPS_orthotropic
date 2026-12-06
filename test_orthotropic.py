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
    # Check forward calculation on PBD_orthotropic.m frequency grid
    ff = np.logspace(np.log10(1e6), np.log10(1e2), 5)
    
    # 1. Quasi-static (accelerated)
    theta_qs, theta_def_qs, _, det_factor = calculate_theta_orthotropic(ff, quasi_static=True)
    assert len(theta_qs) == 5
    assert len(theta_def_qs) == 5
    assert det_factor > 0

    ratios_qs = -np.real(theta_qs) / np.imag(theta_qs)
    assert np.all(ratios_qs > 0)
    assert np.all(np.diff(ratios_qs) > 0)

    # 2. Dynamic mode (full PBD_orthotropic.m inertia)
    theta_dyn, _, _, _ = calculate_theta_orthotropic(ff, quasi_static=False)
    ratios_dyn = -np.real(theta_dyn) / np.imag(theta_dyn)

    # Reference values matching PBD_orthotropic.m
    ref_ratios = np.array([0.11014319, 0.42341518, 0.86342871, 1.89451937, 5.37447123])
    np.testing.assert_allclose(ratios_dyn, ref_ratios, rtol=1e-5)
    np.testing.assert_allclose(ratios_qs, ref_ratios, rtol=5e-4)


def test_fit_orthotropic_recovery():
    # Synthesize data with known sigma_z_2 = 0.55 W/m-K
    fd = np.logspace(3, 5, 8)
    true_val = 0.55
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, sigma_z_2=true_val)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_ortho.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='sigma_z_2',
            initial_val=0.3,
            fit_target='ratio',
            apply_leaking_correction=False,
        )
        assert res['success'] is True
        np.testing.assert_allclose(res['fitted_value'], true_val, rtol=1e-3)
    finally:
        import os
        if os.path.exists(syn_file):
            os.remove(syn_file)


def test_fit_orthotropic_G12_recovery():
    # Synthesize data with known interface conductance G_12 = 80e6 W/m^2-K
    fd = np.logspace(3, 5, 8)
    true_G12 = 80e6
    theta_true, _, _, det_factor = calculate_theta_orthotropic(fd, G_12=true_G12)
    V_true = det_factor * theta_true / np.sqrt(2.0)

    syn_file = 'test_syn_g12.txt'
    np.savetxt(syn_file, np.column_stack([np.real(V_true), np.imag(V_true), fd, np.ones(len(fd))]))

    try:
        res = fit_orthotropic(
            syn_file,
            param_to_fit='G_12',
            initial_val=120e6,
            fit_target='ratio',
            apply_leaking_correction=False,
        )
        assert res['success'] is True
        np.testing.assert_allclose(res['fitted_value'], true_G12, rtol=1e-3)
    finally:
        import os
        if os.path.exists(syn_file):
            os.remove(syn_file)


if __name__ == '__main__':
    print("Running test_simpson_inte_basic...")
    test_simpson_inte_basic()
    print("Running test_calculate_theta_orthotropic_forward...")
    test_calculate_theta_orthotropic_forward()
    print("Running test_fit_orthotropic_recovery...")
    test_fit_orthotropic_recovery()
    print("Running test_fit_orthotropic_G12_recovery...")
    test_fit_orthotropic_G12_recovery()
    print("All tests passed successfully!")
