# D-TOPS Orthotropic Symmetry Material Analysis

Python package for analyzing Dual-beam Thermal Objective / Photothermal Beam Deflection (D-TOPS) measurements on semi-infinite materials with orthotropic symmetry, translated and extended from the MATLAB forward model `PBD_orthotropic.m` and patterned after the `D-TOPS_thinfilm` codebase.

---

## 1. Physical Model Overview

The model calculates the probe beam deflection angle ($\theta$) caused by surface deformation from thermal expansion in a layered structure under periodic laser heating:

1. **Layer 0 (Air):** Semi-infinite medium ($\sigma_0 = 0.028\text{ W/m-K}, C_0 = 1192\text{ J/m}^3\text{-K}$).
2. **Layer 1 (Metal Coating):** 85 nm thin film (e.g. Al with (111) fiber texture, $\sigma_1 = 165\text{ W/m-K}, C_1 = 2.42\text{ MJ/m}^3\text{-K}$).
3. **Interface (1/2):** Thermal boundary conductance $G_{12}$ (defaults to $100 \times 10^6\text{ W/m}^2\text{-K}$). Because D-TOPS frequencies are below 5 MHz, $G_{12}$ is not sensitive enough to be extracted as a fit parameter and is instead set by the user as a modeling parameter.
4. **Layer 2 (Bulk Material):** Semi-infinite highly oriented drawn polyethylene (PE):
   - **Coordinate alignment:** The polymer chain draw direction / crystal alignment is along the in-plane $x$-axis.
   - **Beam offset orientation:** The probe beam offset $\vec{r}_0$ is oriented along the in-plane crystal alignment direction ($\phi = 0.0\text{ rad}$, parallel to $x$).
   - **Thermal conductivities:** High axial in-plane conductivity $\sigma_{x,2} = 15.0\text{ W/m-K}$; low transverse conductivities $\sigma_{y,2} = 0.20\text{ W/m-K}$ and $\sigma_{z,2} = 0.20\text{ W/m-K}$.
   - **Thermal expansion (CTE):** Axial $\alpha_{T,x,2} = -10 \times 10^{-6}\text{ K}^{-1}$ (negative due to polymer chain librations); transverse $\alpha_{T,y,2} = \alpha_{T,z,2} = 150 \times 10^{-6}\text{ K}^{-1}$ (van der Waals inter-chain expansion).
   - **Elastic stiffness:** Anisotropic stiffness reflecting covalent chain backbone vs van der Waals inter-chain bonding ($C_{11,2} = 80\text{ GPa}$, $C_{22,2} = C_{33,2} = 4.0\text{ GPa}$, $C_{44,2} = 1.0\text{ GPa}$, $C_{55,2} = C_{66,2} = 1.5\text{ GPa}$, $\rho_2 = 970\text{ kg/m}^3$).

The model solves the coupled thermal transfer matrix problem in 2D reciprocal space $(p, \psi)$ and the generalized elastodynamic eigenvalue problems in layers 1 and 2, applying decaying boundary conditions into the semi-infinite bulk substrate ($z \to \infty$). Deflection angle $\theta$ is integrated over $(p, \psi)$ with the TOPS geometric projection kernel.

---

## 2. Code Structure

- **`calculate_theta_orthotropic.py`**: High-performance forward model calculating complex beam deflection angle $\theta$, surface deformation $\theta_{def}$, and detection factor `det_factor`. Accepts user-specified $G_{12}$ for modeling (default: 100e6 W/m^2-K).
- **`fit_orthotropic.py`**: Parameter optimization module using non-linear least squares (`scipy.optimize.least_squares`) to fit any selected unknown material parameter (e.g. `sigma_x_2`, `sigma_y_2`, `sigma_z_2`, `capac_2`, `alpha_T_2_z`, etc.) to experimental lock-in data. Disallows $G_{12}$ as a fit target since D-TOPS frequencies (< 5 MHz) lack sensitivity to interfacial conductance.
- **`orthotropic_material.py`**: Top-level simulation and analysis driver with CLI interface (`--data`, `--fit`, `--param`, `--G_12`, etc.) and visualization plots.
- **`simpson_inte.py`**: Simpson's rule numerical integration matching MATLAB's `simpson_inte`.
- **`GetData_out_in_ratio_f_VSUM.py`**: Data loader for 4-column experimental data files `[Vin, Vout, f, V_SUM]`.
- **`datacorrection_complex_leaking.py`**: Instrumental complex leaking calibration correction.
- **`test_orthotropic.py`**: Verification suite validating numerical accuracy against `PBD_orthotropic.m` and parameter fitting recovery.

---

## 3. Usage Examples

### Forward Simulation
```bash
python orthotropic_material.py --data a1 --fit False
```

### Parameter Fitting
To fit an unknown parameter (for example, in-plane conductivity `sigma_x_2`) with a user-specified $G_{12}$:
```bash
python orthotropic_material.py --data a1 --fit True --param sigma_x_2 --G_12 80e6 --fmin 3e4 --fmax 2e5
```

To fit cross-plane thermal conductivity `sigma_z_2`:
```bash
python orthotropic_material.py --data a1 --fit True --param sigma_z_2 --init 0.4 --target ratio
```

To fit volumetric heat capacity `capac_2`:
```bash
python orthotropic_material.py --data a1 --fit True --param capac_2 --init 1.5e6
```

### Python API Usage
```python
from calculate_theta_orthotropic import calculate_theta_orthotropic
from fit_orthotropic import fit_orthotropic

# 1. High-speed forward model evaluation with custom G_12
f = [1e4, 5e4, 1e5]
theta, _, _, det_factor = calculate_theta_orthotropic(
    f, sigma_x_2=0.25, sigma_y_2=0.35, sigma_z_2=0.45, G_12=80e6, quasi_static=True
)
ratio = -theta.real / theta.imag

# 2. Fast fit of one unknown parameter with fixed modeling G_12
res = fit_orthotropic(
    FileNames_data='a1',
    param_to_fit='sigma_x_2',
    initial_val=0.2,
    fit_freq_range=(3e4, 2e5),
    fit_target='ratio',
    G_12=80e6,          # Set fixed G_12 for the model
    max_fit_points=12,  # Subsamples frequency iterations for fast convergence
)
print("Fitted sigma_x_2:", res['fitted_value'])
```

---

## 4. Performance Optimizations

1. **Quasi-Static Acoustic Formulation (`quasi_static=True`):** Since $\omega^2 / v^2 \ll p^2$ by 4 orders of magnitude at photothermal frequencies ($f \le 1\text{ MHz}$), the $63 \times 2$ elastodynamic eigenvalue problems and boundary condition matrices ($BCM$) are precomputed once outside the frequency loop rather than recalculated at every frequency, providing a 3x–40x speedup with $< 0.001\%$ numerical difference.
2. **Precomputed Simpson 1D Weight Vectors:** Evaluates reciprocal space integrations via fast NumPy dot products (`np.dot(Zg, simp_w_psi)` and `np.dot(I_p2, simp_w_p)`), removing inner function call overhead.
3. **Iterative Subsampling (`max_fit_points`):** Subsamples frequencies during non-linear optimization iterations to converge in 1–2 seconds, then evaluates all experimental frequency points for the final output.
