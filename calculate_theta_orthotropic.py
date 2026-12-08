import numpy as np
import scipy.linalg


def calc_absorbance_from_nk(n_metal=2.63, k_metal=3.59):
    """Calculates surface absorbance A = 1 - R at normal incidence (Main.m)."""
    r_complex = (n_metal - 1.0 + 1j * k_metal) / (n_metal + 1.0 + 1j * k_metal)
    reflectance = np.abs(r_complex) ** 2
    return float(1.0 - reflectance)


def calculate_theta_orthotropic(
    f,
    # Laser and optics parameters (matched to Main.m: 5X lens, NbV transducer)
    lens_magnification=5.0,
    lens_transmittance=0.88,
    w_rms=None,             # Defaults to (5/lens_magnification)*12.2e-6 = 12.2e-6 m
    r_0=None,               # Defaults to (5/lens_magnification)*12.8e-6 = 12.8e-6 m
    phi=0.0,                # 0.0 rad aligns beam offset along x-axis (horizontal / draw direction)
    signal_sign=-1,         # -1 matches experimental lock-in polarity (+Vin, -Vout); +1 for opposite
    A_0=None,
    C_probe=0.75,
    n_metal=2.63,           # NbV at 780 nm (Main.m)
    k_metal=3.59,           # NbV at 780 nm (Main.m)
    sample_absorbance=None,
    incident_pump=0.15e-3,
    w_1_d=0.86e-3,
    det_factor=None,
    # Layer 0 (Air)
    sigma_0=0.028,
    capac_0=1192.0,
    dndT_0=-9e-7,
    flag_vacuum=0,
    # Layer 1 (Metal coating: NbV from Main.m)
    h_1=70e-9,              # 70 nm NbV (Main.m)
    sigma_1=20.0,           # 20 W/m-K (Main.m)
    capac_1=2.56e6,         # 2.56e6 J/m^3-K (Main.m)
    alpha_T_1=7.3e-6,       # NbV linear CTE (1/K)
    rho_1=8.57e3,           # NbV density (kg/m^3)
    C11_0_1=246.0e9,        # Nb single-crystal C11 (Pa)
    C12_0_1=134.0e9,        # Nb single-crystal C12 (Pa)
    C44_0_1=28.7e9,         # Nb single-crystal C44 (Pa)
    flag_texture=1,
    # Interface thermal conductance (W/m^2-K)
    G_12=100e6,
    # Layer 2 (Oriented polyethylene bulk material, semi-infinite)
    sigma_x_2=15.0,         # In-plane thermal conductivity along x / draw direction (W/m-K)
    sigma_y_2=0.20,         # Transverse in-plane thermal conductivity along y (W/m-K)
    sigma_z_2=0.20,         # Cross-plane thermal conductivity along z (W/m-K)
    capac_2=1.66e6,         # Volumetric heat capacity (J/m^3-K, from Main.m C_down(3))
    alpha_T_2_x=-10e-6,     # Axial CTE along polymer chains (1/K)
    alpha_T_2_y=150e-6,     # Transverse in-plane CTE (1/K)
    alpha_T_2_z=150e-6,     # Transverse through-thickness CTE (1/K)
    rho_2=970.0,            # Mass density of polyethylene (kg/m^3)
    C11_2=80e9,             # Axial stiffness along chain direction (Pa)
    C22_2=4.0e9,            # Transverse in-plane stiffness (Pa)
    C33_2=4.0e9,            # Transverse through-thickness stiffness (Pa)
    C12_2=2.5e9,
    C13_2=2.5e9,
    C23_2=2.0e9,
    C44_2=1.0e9,
    C55_2=1.5e9,
    C66_2=1.5e9,
    # Discretization
    n_p=63,
    n_psi=45,
    quasi_static=True,
):
    """
    Calculates complex probe beam deflection angle theta for a semi-infinite
    orthotropic material with a metal coating (NbV/PE), using optical and material
    parameters aligned with Main.m.
    """
    f = np.atleast_1d(np.asarray(f, dtype=float))
    n_f = len(f)

    if w_rms is None:
        w_rms = (5.0 / lens_magnification) * 12.2e-6
    if r_0 is None:
        r_0 = (5.0 / lens_magnification) * 12.8e-6

    focal_length = 200e-3 / lens_magnification
    if det_factor is None:
        det_factor = np.sqrt(8.0 / np.pi) * (focal_length / w_1_d)

    if sample_absorbance is None:
        sample_absorbance = calc_absorbance_from_nk(n_metal, k_metal)

    if A_0 is None:
        if incident_pump is not None:
            A_0 = incident_pump * lens_transmittance * sample_absorbance * (4.0 / np.pi)
        else:
            A_0 = 0.3e-3

    # Thermal diffusivities
    Dif_0 = sigma_0 / capac_0
    Dif_1 = sigma_1 / capac_1
    Dif_z_2 = sigma_z_2 / capac_2
    eta_x_2 = sigma_x_2 / sigma_z_2
    eta_y_2 = sigma_y_2 / sigma_z_2

    # Elastic constants for layer 1 (metal coating)
    if flag_texture < 2:
        C11_1 = (C11_0_1 + C12_0_1 + 2.0 * C44_0_1) / 2.0
        C22_1 = C11_1
        C33_1 = (C11_0_1 + 2.0 * C12_0_1 + 4.0 * C44_0_1) / 3.0
        C12_1 = (C11_0_1 + 5.0 * C12_0_1 - 2.0 * C44_0_1) / 6.0
        C13_1 = (C11_0_1 + 2.0 * C12_0_1 - 2.0 * C44_0_1) / 3.0
        C23_1 = C13_1
        C44_1 = (C11_0_1 - C12_0_1 + C44_0_1) / 3.0
        C55_1 = C44_1
        C66_1 = (C11_1 - C12_1) / 2.0
    else:
        C11_1 = (9.0 * C11_0_1 + 7.0 * C12_0_1 + 14.0 * C44_0_1) / 16.0
        C22_1 = C11_1
        C33_1 = (C11_0_1 + C12_0_1 + 2.0 * C44_0_1) / 2.0
        C12_1 = (3.0 * C11_0_1 + 13.0 * C12_0_1 - 6.0 * C44_0_1) / 16.0
        C13_1 = (C11_0_1 + 3.0 * C12_0_1 - 2.0 * C44_0_1) / 4.0
        C23_1 = C13_1
        C44_1 = (C11_0_1 - C12_0_1 + 2.0 * C44_0_1) / 4.0
        C55_1 = C44_1
        C66_1 = (C11_1 - C12_1) / 2.0

    beta_1 = (C11_0_1 + 2.0 * C12_0_1) * alpha_T_1
    betax_1 = beta_1
    betay_1 = beta_1
    betaz_1 = beta_1

    C22C11_1 = C22_1 / C11_1
    C33C11_1 = C33_1 / C11_1
    C12C11_1 = C12_1 / C11_1
    C13C11_1 = C13_1 / C11_1
    C23C11_1 = C23_1 / C11_1
    C44C11_1 = C44_1 / C11_1
    C55C11_1 = C55_1 / C11_1
    C66C11_1 = C66_1 / C11_1
    sqrtC11rho_1 = np.sqrt((1.0 + 1e-6 * 1j) * C11_1 / rho_1)
    betaxC11_1 = betax_1 / C11_1
    betayC11_1 = betay_1 / C11_1
    betazC11_1 = betaz_1 / C11_1

    # Thermal expansion and elastic constants for layer 2 (orthotropic bulk)
    betax_2 = C11_2 * alpha_T_2_x + C12_2 * alpha_T_2_y + C13_2 * alpha_T_2_z
    betay_2 = C12_2 * alpha_T_2_x + C22_2 * alpha_T_2_y + C23_2 * alpha_T_2_z
    betaz_2 = C13_2 * alpha_T_2_x + C23_2 * alpha_T_2_y + C33_2 * alpha_T_2_z

    C22C11_2 = C22_2 / C11_2
    C33C11_2 = C33_2 / C11_2
    C12C11_2 = C12_2 / C11_2
    C13C11_2 = C13_2 / C11_2
    C23C11_2 = C23_2 / C11_2
    C44C11_2 = C44_2 / C11_2
    C55C11_2 = C55_2 / C11_2
    C66C11_2 = C66_2 / C11_2
    sqrtC11rho_2 = np.sqrt((1.0 + 1e-6 * 1j) * C11_2 / rho_2)
    betaxC11_2 = betax_2 / C11_2
    betayC11_2 = betay_2 / C11_2
    betazC11_2 = betaz_2 / C11_2

    # Discretization of reciprocal space (p, psi)
    up_p = 8.0 / w_rms
    d_p = up_p / n_p
    pp = np.arange(1, n_p + 1) * d_p

    up_psi = np.pi / 2.0
    d_psi = up_psi / n_psi
    ppsi = np.arange(n_psi) * d_psi

    # Precompute 1D Simpson integration weights
    simp_w_psi = np.zeros(n_psi)
    simp_w_psi[0] = 1.0
    simp_w_psi[-1] = 1.0
    simp_w_psi[2:n_psi - 2:2] = 2.0
    simp_w_psi[1:n_psi - 1:2] = 4.0
    simp_w_psi *= (d_psi / 3.0)

    simp_w_p = np.zeros(n_p)
    simp_w_p[0] = 1.0
    simp_w_p[-1] = 1.0
    simp_w_p[2:n_p - 2:2] = 2.0
    simp_w_p[1:n_p - 1:2] = 4.0
    simp_w_p *= (d_p / 3.0)

    # Precompute p-dependent deformation matrices
    A_1_all, A_2_all = [], []
    N_1_all, N_2_all = [], []
    B_1_base_all, B_2_base_all = [], []

    for i_p in range(n_p):
        p = pp[i_p]
        k_def = p / np.sqrt(2.0)
        xi_def = p / np.sqrt(2.0)

        A_1 = np.zeros((6, 6), dtype=complex)
        A_1[0, 3] = 1.0; A_1[1, 4] = 1.0; A_1[2, 5] = 1.0
        A_1[3, 0] = C55C11_1; A_1[4, 1] = C44C11_1; A_1[5, 2] = C33C11_1
        A_1[0, 2] = C13C11_1 * 1j * k_def
        A_1[1, 2] = C23C11_1 * 1j * xi_def

        B_1_base = np.zeros((6, 6), dtype=complex)
        B_1_base[0, 0] = k_def**2 + C66C11_1 * xi_def**2
        B_1_base[1, 1] = C22C11_1 * xi_def**2 + C66C11_1 * k_def**2
        B_1_base[0, 1] = (C12C11_1 + C66C11_1) * k_def * xi_def
        B_1_base[1, 0] = (C12C11_1 + C66C11_1) * k_def * xi_def
        B_1_base[2, 3] = -1j * k_def
        B_1_base[2, 4] = -1j * xi_def
        B_1_base[3, 2] = -C55C11_1 * 1j * k_def
        B_1_base[4, 2] = -C44C11_1 * 1j * xi_def
        B_1_base[5, 0] = -C13C11_1 * 1j * k_def
        B_1_base[5, 1] = -C23C11_1 * 1j * xi_def
        B_1_base[3, 3] = 1.0; B_1_base[4, 4] = 1.0; B_1_base[5, 5] = 1.0

        D_1 = np.zeros(6, dtype=complex)
        D_1[0] = betaxC11_1 * 1j * k_def
        D_1[1] = betayC11_1 * 1j * xi_def
        D_1[5] = betazC11_1
        N_1 = np.linalg.solve(A_1, D_1)

        A_2 = np.zeros((6, 6), dtype=complex)
        A_2[0, 3] = 1.0; A_2[1, 4] = 1.0; A_2[2, 5] = 1.0
        A_2[3, 0] = C55C11_2; A_2[4, 1] = C44C11_2; A_2[5, 2] = C33C11_2
        A_2[0, 2] = C13C11_2 * 1j * k_def
        A_2[1, 2] = C23C11_2 * 1j * xi_def

        B_2_base = np.zeros((6, 6), dtype=complex)
        B_2_base[0, 0] = k_def**2 + C66C11_2 * xi_def**2
        B_2_base[1, 1] = C22C11_2 * xi_def**2 + C66C11_2 * k_def**2
        B_2_base[0, 1] = (C12C11_2 + C66C11_2) * k_def * xi_def
        B_2_base[1, 0] = (C12C11_2 + C66C11_2) * k_def * xi_def
        B_2_base[2, 3] = -1j * k_def
        B_2_base[2, 4] = -1j * xi_def
        B_2_base[3, 2] = -C55C11_2 * 1j * k_def
        B_2_base[4, 2] = -C44C11_2 * 1j * xi_def
        B_2_base[5, 0] = -C13C11_2 * 1j * k_def
        B_2_base[5, 1] = -C23C11_2 * 1j * xi_def
        B_2_base[3, 3] = 1.0; B_2_base[4, 4] = 1.0; B_2_base[5, 5] = 1.0

        D_2 = np.zeros(6, dtype=complex)
        D_2[0] = betaxC11_2 * 1j * k_def
        D_2[1] = betayC11_2 * 1j * xi_def
        D_2[5] = betazC11_2
        N_2 = np.linalg.solve(A_2, D_2)

        A_1_all.append(A_1)
        A_2_all.append(A_2)
        N_1_all.append(N_1)
        N_2_all.append(N_2)
        B_1_base_all.append(B_1_base)
        B_2_base_all.append(B_2_base)

    R_12 = (1.0 / G_12) if (G_12 is not None and G_12 > 0) else 0.0
    c11_ratio_21 = C11_2 / C11_1

    qs_sol = []
    if quasi_static:
        for i_p in range(n_p):
            B_1 = B_1_base_all[i_p]
            A_1 = A_1_all[i_p]
            w_1, Q_1 = scipy.linalg.eig(B_1, A_1, check_finite=False)
            LAMBDA_1 = w_1
            U_1 = np.linalg.solve(Q_1, N_1_all[i_p])

            B_2 = B_2_base_all[i_p]
            A_2 = A_2_all[i_p]
            w_raw_2, Q_raw_2 = scipy.linalg.eig(B_2, A_2, check_finite=False)
            sorted_idx_2 = np.argsort(w_raw_2.real >= 0, kind='stable')
            LAMBDA_2 = w_raw_2[sorted_idx_2]
            Q_2 = Q_raw_2[:, sorted_idx_2]
            U_2 = np.linalg.solve(Q_2, N_2_all[i_p])

            BCM = np.zeros((9, 9), dtype=complex)
            BCM[0:3, 0:6] = Q_1[3:6, :]
            BCM[3:9, 0:6] = Q_1[0:6, :] * np.exp(LAMBDA_1 * h_1)
            BCM[3:6, 6:9] = -Q_2[0:3, :3] * np.exp(LAMBDA_2[:3] * h_1)
            BCM[6:9, 6:9] = -c11_ratio_21 * Q_2[3:6, :3] * np.exp(LAMBDA_2[:3] * h_1)

            qs_sol.append((Q_1, LAMBDA_1, U_1, Q_2, LAMBDA_2, U_2, BCM))

    cos_diff = np.cos(ppsi - phi)
    cos_sum = np.cos(ppsi + phi)
    g_kernel = (
        -cos_diff[None, :] * np.sin(pp[:, None] * r_0 * cos_diff[None, :])
        - cos_sum[None, :] * np.sin(pp[:, None] * r_0 * cos_sum[None, :])
    )

    cos_psi_sq = np.cos(ppsi) ** 2
    sin_psi_sq = np.sin(ppsi) ** 2
    k_th_sq = (pp[:, None] ** 2) * cos_psi_sq[None, :]
    xi_th_sq = (pp[:, None] ** 2) * sin_psi_sq[None, :]
    p_sq = pp ** 2
    exp_pump = np.exp(-((w_rms * pp) ** 2) / 8.0)
    fs_all = A_0 * exp_pump

    theta_deformation = np.zeros(n_f, dtype=complex)
    theta_dndT_air = np.zeros(n_f, dtype=complex)

    for i_fr in range(n_f):
        omega = 2.0 * np.pi * f[i_fr]
        qn2_0 = 1j * omega / Dif_0
        qn2_1 = 1j * omega / Dif_1
        qn2_2 = 1j * omega / Dif_z_2

        w2_1 = -omega**2 / sqrtC11rho_1**2
        w2_2 = -omega**2 / sqrtC11rho_2**2

        I_p2 = np.zeros(n_p, dtype=complex)
        I_air_p2 = np.zeros(n_p, dtype=complex)

        for i_p in range(n_p):
            p2 = p_sq[i_p]
            f_s = fs_all[i_p]

            if quasi_static:
                Q_1, LAMBDA_1, U_1, Q_2, LAMBDA_2, U_2, BCM = qs_sol[i_p]
            else:
                B_1 = B_1_base_all[i_p].copy()
                B_1[0, 0] += w2_1; B_1[1, 1] += w2_1; B_1[2, 2] = w2_1
                A_1 = A_1_all[i_p]
                w_1, Q_1 = scipy.linalg.eig(B_1, A_1, check_finite=False)
                LAMBDA_1 = w_1
                U_1 = np.linalg.solve(Q_1, N_1_all[i_p])

                B_2 = B_2_base_all[i_p].copy()
                B_2[0, 0] += w2_2; B_2[1, 1] += w2_2; B_2[2, 2] = w2_2
                A_2 = A_2_all[i_p]
                w_raw_2, Q_raw_2 = scipy.linalg.eig(B_2, A_2, check_finite=False)
                sorted_idx_2 = np.argsort(w_raw_2.real >= 0, kind='stable')
                LAMBDA_2 = w_raw_2[sorted_idx_2]
                Q_2 = Q_raw_2[:, sorted_idx_2]
                U_2 = np.linalg.solve(Q_2, N_2_all[i_p])

                BCM = np.zeros((9, 9), dtype=complex)
                BCM[0:3, 0:6] = Q_1[3:6, :]
                BCM[3:9, 0:6] = Q_1[0:6, :] * np.exp(LAMBDA_1 * h_1)
                BCM[3:6, 6:9] = -Q_2[0:3, :3] * np.exp(LAMBDA_2[:3] * h_1)
                BCM[6:9, 6:9] = -c11_ratio_21 * Q_2[3:6, :3] * np.exp(LAMBDA_2[:3] * h_1)

            zeta_0 = np.sqrt(qn2_0 + p2)
            zeta_1 = np.sqrt(qn2_1 + p2)
            zeta_2 = np.sqrt(qn2_2 + eta_x_2 * k_th_sq[i_p, :] + eta_y_2 * xi_th_sq[i_p, :])
            zeta_1h_1 = zeta_1 * h_1

            tanh_z1 = np.tanh(zeta_1h_1)
            M1_01 = -tanh_z1 / (sigma_1 * zeta_1)
            M1_10 = -tanh_z1 * sigma_1 * zeta_1
            M2_10 = -sigma_z_2 * zeta_2

            if R_12 > 0.0:
                M12M1_00 = 1.0 - R_12 * M1_10
                M12M1_01 = M1_01 - R_12
                M_10 = M2_10 * M12M1_00 + M1_10
                M_11 = M2_10 * M12M1_01 + 1.0
            else:
                M_10 = M2_10 + M1_10
                M_11 = M2_10 * M1_01 + 1.0

            G_d = -M_11 / M_10
            G_u = 1.0 / (sigma_0 * zeta_0)
            G_tot = 1.0 / (1.0 / G_u + 1.0 / G_d)

            theta_s = f_s * G_tot
            f_s_d = theta_s / G_d
            cosh_z1 = np.cosh(zeta_1h_1)
            theta_bot_1 = (theta_s + M1_01 * f_s_d) * cosh_z1
            if R_12 > 0.0:
                theta_top_2 = (M12M1_00 * theta_s + M12M1_01 * f_s_d) * cosh_z1
            else:
                theta_top_2 = theta_bot_1

            exp_z1 = np.exp(zeta_1h_1)
            exp_neg_z1 = np.exp(-zeta_1h_1)
            denom_1 = exp_z1 - exp_neg_z1
            am_1 = (theta_bot_1 - theta_s * exp_neg_z1) / denom_1
            ap_1 = theta_s - am_1
            ap_2 = theta_top_2

            t1 = U_1[:, None] * (
                am_1[None, :] / (zeta_1 - LAMBDA_1[:, None])
                + ap_1[None, :] / (-zeta_1 - LAMBDA_1[:, None])
            )
            t1_ext = U_1[:, None] * (
                am_1[None, :] * exp_z1 / (zeta_1 - LAMBDA_1[:, None])
                + ap_1[None, :] * exp_neg_z1 / (-zeta_1 - LAMBDA_1[:, None])
            )
            t2 = U_2[:, None] * (
                ap_2[None, :] / (-zeta_2[None, :] - LAMBDA_2[:, None])
            )

            BCC = np.zeros((9, n_psi), dtype=complex)
            BCC[0:3, :] = -Q_1[3:6, :] @ t1
            BCC[3:6, :] = -Q_1[0:3, :] @ t1_ext + Q_2[0:3, :] @ t2
            BCC[6:9, :] = -Q_1[3:6, :] @ t1_ext + c11_ratio_21 * (Q_2[3:6, :] @ t2)

            J = np.linalg.solve(BCM, BCC)

            w_s_H = Q_1[2, :] @ J[:6, :]
            w_s_P = Q_1[2, :] @ t1
            Z_deformation = -(w_s_H + w_s_P)

            Zg = Z_deformation * g_kernel[i_p, :]
            I_p2[i_p] = (1.0 / np.pi) * np.dot(Zg, simp_w_psi) * exp_pump[i_p] * p2

            if flag_vacuum > 0:
                Z_dndT = -dndT_0 * theta_s / zeta_0
                Zg_air = Z_dndT * g_kernel[i_p, :]
                I_air_p2[i_p] = (1.0 / np.pi) * np.dot(Zg_air, simp_w_psi) * exp_pump[i_p] * p2

        theta_deformation[i_fr] = signal_sign * (C_probe / np.pi) * np.dot(I_p2, simp_w_p)
        if flag_vacuum > 0:
            theta_dndT_air[i_fr] = signal_sign * (C_probe / np.pi) * np.dot(I_air_p2, simp_w_p)

    theta = (theta_deformation + theta_dndT_air) if flag_vacuum > 0 else theta_deformation
    return theta, theta_deformation, theta_dndT_air, det_factor


calculate_theta = calculate_theta_orthotropic