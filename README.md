# D-TOPS Orthotropic Symmetry Material Analysis

Python package for analyzing Dual-beam Thermal Objective / Photothermal Beam Deflection (D-TOPS) measurements on semi-infinite materials with orthotropic symmetry, translated and extended from the MATLAB forward model `PBD_orthotropic.m` and patterned after the `D-TOPS_thinfilm` codebase.

---

## 1. Physical Model Overview

The model calculates the probe beam deflection angle ($\theta$) caused by surface deformation from thermal expansion in a layered structure under periodic laser heating:

1. **Layer 0 (Air):** Semi-infinite medium ($\sigma_0, C_0$).
2. **Layer 1 (Metal Coating):** Thin film with thickness $h_1$, thermal properties ($\sigma_1, C_1$), and (111) or (110) crystallographic texture elastic constants ($C_{ij}^{(1)}$).
3. **Interface (1/2):** Thermal boundary conductance $G_{12}$.
4. **Layer 2 (Bulk Orthotropic Material):** Semi-infinite material with orthotropic symmetry ($h_2 \gg w_{rms}, r_0$):
   - Principal thermal conductivities: $\sigma_{x,2}$, $\sigma_{y,2}$, $\sigma_{z,2}$
   - Anisotropy ratios: $\eta_{x,2} = \sigma_{x,2}/\sigma_{z,2}$, $\eta_{y,2} = \sigma_{y,2}/\sigma_{z,2}$
   - Volumetric heat capacity: $C_2$
   - Linear thermal expansion coefficients: $\alpha_{T,x,2}$, $\alpha_{T,y,2}$, $\alpha_{T,z,2}$
   - 9 independent elastic constants: $C_{11,2}, C_{22,2}, C_{33,2}, C_{12,2}, C_{13,2}, C_{23,2}, C_{44,2}, C_{55,2}, C_{66,2}$

The model solves the coupled thermal transfer matrix problem in 2D reciprocal space $(p, \psi)$ and the generalized elastodynamic eigenvalue problems in layers 1 and 2, applying decaying boundary conditions into the semi-infinite bulk substrate ($z \to \infty$). Deflection angle $\theta$ is integrated over $(p, \psi)$ with the TOPS geometric projection kernel.

---

## 2. Code Structure

- **`calculate_theta_orthotropic.py`**: High-performance forward model calculating complex beam deflection angle $\theta$, surface deformation $\theta_{def}$, and detection factor `det_factor`.
- **`fit_orthotropic.py`**: Parameter optimization module using non-linear least squares (`scipy.optimize.least_squares`) to fit any selected unknown parameter (e.g. `sigma_x_2`, `sigma_y_2`, `sigma_z_2`, `G_12`, `alpha_T_2_z`, etc.) to experimental lock-in data.
- **`orthotropic_material.py`**: Top-level simulation and analysis driver with CLI interface and visualization plots.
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
To fit an unknown parameter (for example, in-plane conductivity `sigma_x_2`):
```bash
python orthotropic_material.py --data a1 --fit True --param sigma_x_2 --fmin 3e4 --fmax 2e5
```

To fit cross-plane thermal conductivity `sigma_z_2`:
```bash
python orthotropic_material.py --data a1 --fit True --param sigma_z_2 --init 0.4 --target ratio
```

To fit interfacial boundary conductance `G_12`:
```bash
python orthotropic_material.py --data a1 --fit True --param G_12 --init 80e6
```

### Python API Usage
```python
from calculate_theta_orthotropic import calculate_theta_orthotropic
from fit_orthotropic import fit_orthotropic

# 1. High-speed forward model evaluation (quasi_static=True by default)
f = [1e4, 5e4, 1e5]
theta, _, _, det_factor = calculate_theta_orthotropic(
    f, sigma_x_2=0.25, sigma_y_2=0.35, sigma_z_2=0.45, quasi_static=True
)
ratio = -theta.real / theta.imag

# 2. Fast fit of one unknown parameter to experimental data
res = fit_orthotropic(
    FileNames_data='a1',
    param_to_fit='sigma_x_2',
    initial_val=0.2,
    fit_freq_range=(3e4, 2e5),
    fit_target='ratio',
    max_fit_points=12,  # Subsamples frequency iterations for 2-second fits
)
print("Fitted sigma_x_2:", res['fitted_value'])
```

---

## 4. Performance Optimizations

1. **Quasi-Static Acoustic Formulation (`quasi_static=True`):** Since $\omega^2 / v^2 \ll p^2$ by 4 orders of magnitude at photothermal frequencies ($f \le 1\text{ MHz}$), the $63 \times 2$ elastodynamic eigenvalue problems and boundary condition matrices ($BCM$) are precomputed once outside the frequency loop rather than recalculated at every frequency, providing a 3x–40x speedup with $< 0.001\%$ numerical difference.
2. **Precomputed Simpson 1D Weight Vectors:** Evaluates reciprocal space integrations via fast NumPy dot products (`np.dot(Zg, simp_w_psi)` and `np.dot(I_p2, simp_w_p)`), removing inner function call overhead.
3. **Iterative Subsampling (`max_fit_points`):** Subsamples frequencies during non-linear optimization iterations to converge in 1–2 seconds, then evaluates all experimental frequency points for the final output.
