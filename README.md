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

## 2. Parameter Priority & Cascading Hierarchy

The code follows a clean cascading architecture where **higher-level changes override everything at lower levels** without requiring multiple edits across files:

```
[1. Command-Line Flags (CLI)]   (highest priority; only overrides if flag passed)
             │
             ▼
[2. orthotropic_material.py]   (run_simulation defaults; edit here for script execution)
             │
             ▼
[3. fit_orthotropic.py]        (DEFAULT_PARAM_CONFIG: initial guesses & bounds)
             │
             ▼
[4. calculate_theta_orthotropic.py] (physical model ground truth defaults)
```

- **Running without CLI parameters:** You can execute `python orthotropic_material.py` directly (or press Run in your IDE). In this situation, the defaults defined inside `run_simulation()` in `orthotropic_material.py` are used. When parameter values (like `initial_val` or `param_bounds`) are left as `None`, they automatically resolve to the standard physical values in `fit_orthotropic.py` and `calculate_theta_orthotropic.py`.
- **Running with CLI parameters:** Any flag provided on the command line (e.g. `--param sigma_z_2 --data myfile.txt`) takes top precedence and overrides the defaults in `orthotropic_material.py`.

---

## 3. Parameter Categories & How to Configure Them

Parameters are organized into three primary categories. They can be set either **directly in Python** inside `run_simulation(...)` in `orthotropic_material.py` (for script execution) or **via command-line arguments**.

### Category 1: Parameters Associated with Fitting

These control data loading, optimization objective, and parameter bounds:

| Parameter Name | CLI Argument | Python Argument | Default Value | Description |
|---|---|---|---|---|
| Data File Name | `--data <str>` | `FileNames_data` | `5_PE_N1_...txt` | Name or path of 4-column experimental data file `[Vin, Vout, f, V_SUM]` |
| Fit Switch | `--fit [True/False]` | `fit_parameter` | `True` | Whether to perform parameter optimization (`True`) or forward simulation only (`False`) |
| Parameter(s) to Fit | `--param <name> [<name2>]` | `param_to_fit` | `'sigma_x_2'` | Single parameter (e.g. `'sigma_x_2'`) or up to two parameters as a tuple/list (e.g. `('sigma_y_2', 'alpha_T_2_z')` or `['sigma_y_2', 'alpha_T_2_z']`). Supported candidates: bulk thermal conductivities (`sigma_x_2`, `sigma_y_2`, `sigma_z_2`), heat capacity (`capac_2`), and CTEs (`alpha_T_2_x`, `alpha_T_2_y`, `alpha_T_2_z`) |
| Initial Guess | `--init <val> [<val2>]` | `initial_val` | `None` (auto) | Initial guess for optimizer (scalar for 1 param, list/tuple for 2 params); if `None`, pulls from `DEFAULT_PARAM_CONFIG` |
| Search Bounds | `--bounds <min> <max> [<min2> <max2>]` | `param_bounds` | `None` (auto) | `(lower, upper)` search bounds for 1 param or `((l1, u1), (l2, u2))` for 2 params; if `None`, pulls from `DEFAULT_PARAM_CONFIG` |
| Frequency Range | `--fmin <Hz> --fmax <Hz>` | `fit_freq_range` | `(100.0, 10000.0)` | `(f_min, f_max)` frequency window for fitting; set to `None` to fit all data |
| Fit Signal Target | `--target <ratio/voltage>` | `fit_target` | `'voltage'` | `'voltage'` (fits in-phase and out-of-phase $V_{in}, V_{out}$) or `'ratio'` (fits lock-in ratio $-V_{in}/V_{out}$) |
| Leaking Correction | `--leaking [True/False]` | `apply_leaking_correction`| `True` | Applies complex instrumental leaking calibration to raw data |
| Fast Subsampling | `--max_fit_points <int>` | `max_fit_points` | `None` | Subsamples frequency iterations (e.g. 10–12 points) for fast convergence |

### Category 2: Parameters Associated with Material Properties

These control the thermal, mechanical, and geometric properties of each layer:

| Parameter Name | CLI Argument | Python Argument | Default Value | Description |
|---|---|---|---|---|
| **Bulk Material (Layer 2)** | | | | |
| In-plane $k_x$ (draw) | `--sigma_x_2 <float>` | `sigma_x_2` | `15.0` W/m-K | High thermal conductivity along polymer draw / crystal alignment axis $x$ |
| In-plane $k_y$ (transverse) | `--sigma_y_2 <float>` | `sigma_y_2` | `0.20` W/m-K | Low transverse in-plane thermal conductivity along $y$ |
| Cross-plane $k_z$ (thickness) | `--sigma_z_2 <float>` | `sigma_z_2` | `0.20` W/m-K | Transverse through-thickness thermal conductivity along $z$ |
| Heat Capacity | `--capac_2 <float>` | `capac_2` | `1.80e6` J/m$^3$-K | Bulk volumetric heat capacity |
| Mass Density | `--rho_2 <float>` | `rho_2` | `970.0` kg/m$^3$ | Bulk mass density |
| Axial CTE | `--alpha_T_2_x <float>` | `alpha_T_2_x` | `-10e-6` K$^{-1}$ | Linear thermal expansion coefficient along $x$ (negative for oriented PE) |
| Transverse CTE ($y, z$) | `--alpha_T_2_y`, `--alpha_T_2_z` | `alpha_T_2_y`, `alpha_T_2_z` | `150e-6` K$^{-1}$ | Inter-chain van der Waals thermal expansion coefficients |
| Elastic Constants | `--C11_2`, `--C22_2`, `--C33_2`, `--C12_2`, `--C13_2`, `--C23_2`, `--C44_2`, `--C55_2`, `--C66_2` | `C11_2`, `C22_2`, `C33_2`, `C12_2`, `C13_2`, `C23_2`, `C44_2`, `C55_2`, `C66_2` | See model | 9 independent elastic stiffness constants ($C_{11}=80$, $C_{22}=C_{33}=4.0$, $C_{12}=C_{13}=2.5$, $C_{23}=2.0$, $C_{44}=1.0$, $C_{55}=C_{66}=1.5$ GPa). Fixed parameters entered by user; never fitting parameters. |
| **Interface (1/2)** | | | | |
| Boundary Conductance | `--G_12 <float>` | `G_12` | `100e6` W/m$^2$-K | Interfacial conductance between metal coating and bulk substrate (fixed modeling parameter) |
| **Metal Coating (Layer 1)** | | | | |
| Coating Thickness | `--h_1 <float>` | `h_1` | `80e-9` m | Metal transducer layer thickness (fixed parameter entered by user; never fitting parameter) |
| Thermal Conductivity | `--sigma_1 <float>` | `sigma_1` | `20.0` W/m-K | Metal coating thermal conductivity (fixed parameter entered by user; never fitting parameter) |
| Heat Capacity | `--capac_1 <float>` | `capac_1` | `2.42e6` J/m$^3$-K | Metal coating volumetric heat capacity |
| Coating CTE | `--alpha_T_1 <float>` | `alpha_T_1` | `23.1e-6` K$^{-1}$ | Metal coating linear thermal expansion coefficient |
| Coating Density | `--rho_1 <float>` | `rho_1` | `2.70e3` kg/m$^3$ | Metal coating mass density |

### Category 3: Parameters Associated with the Experiment

These define optics, beam offset, and laser power:

| Parameter Name | CLI Argument | Python Argument | Default Value | Description |
|---|---|---|---|---|
| Beam Spot Size | `--w_rms <float>` | `w_rms` | `8.3e-6` m | RMS $1/e^2$ laser beam radius of pump and probe spots |
| Beam Offset | `--r_0 <float>` | `r_0` | `9.8e-6` m | Pump-probe beam separation distance |
| Offset Orientation | `--phi <float>` | `phi` | `0.0` rad | Beam offset angle relative to $x$-axis ($0.0$ aligned along $x$, $\pi/2$ along $y$) |
| Absorbed Pump Power | `--A_0 <float>` | `A_0` | `0.3e-3` W | Amplitude of AC component of absorbed pump laser power |
| Incident Pump Power | `--incident_pump <float>`| `incident_pump` | `None` | Incident pump laser power (used if $A_0$ is computed from absorbance) |
| Sample Absorbance | `--sample_absorbance <float>` | `sample_absorbance` | `None` | Optical absorbance fraction at pump wavelength |
| Lens Magnification | `--lens_magnification <float>` | `lens_magnification` | `10.0` | Objective lens magnification (e.g. 5x, 10x, 20x) |
| Lens Transmittance | `--lens_transmittance <float>` | `lens_transmittance` | `0.87` | Optical transmittance fraction of objective lens |
| Detector Beam Radius | `--w_1_d <float>` | `w_1_d` | `0.90e-3` m | Probe beam radius at position-sensitive detector |
| Detection Factor | `--det_factor <float>` | `det_factor` | `None` (auto) | Geometric deflection-to-voltage conversion factor |

---

## 4. Usage Examples

### Option A: Direct Script Execution (No CLI Parameters)
Open `orthotropic_material.py` and modify the default arguments at the top:

```python
# orthotropic_material.py
def run_simulation(
    FileNames_data='5_PE_N1_0p6GPa_radius_vertical_30k-30Hz_0p25pump_0p25probe_44mV_5X.txt',
    fit_parameter=True,
    # Fit one parameter:
    # param_to_fit='sigma_x_2',
    # Or fit two parameters simultaneously:
    param_to_fit=('sigma_y_2', 'alpha_T_2_z'),
    initial_val=None,              # None automatically loads default(s)
    param_bounds=None,             # None automatically loads bounds
    fit_freq_range=(100, 10000),   # Fitting frequency range (Hz)
    fit_target='voltage',          # 'voltage' or 'ratio'
    G_12=80e6,                     # Fixed modeling interface conductance
    w_rms=8.3e-6,                  # Experiment beam radius
    r_0=9.8e-6,                    # Experiment beam offset
    phi=0.0,                       # Beam offset orientation
    ...
):
```
Then execute:
```bash
python orthotropic_material.py
```
All specified higher-level parameters will override lower-level defaults across all modules.

### Option B: Command-Line Interface (CLI Overrides)

1. **Forward Simulation (no fitting):**
   ```bash
   python orthotropic_material.py --fit False
   ```

2. **Fit in-plane conductivity $\sigma_{x,2}$ with custom fixed $G_{12}$:**
   ```bash
   python orthotropic_material.py --param sigma_x_2 --G_12 80e6 --fmin 100 --fmax 10000
   ```

3. **Fit cross-plane conductivity $\sigma_{z,2}$ to lock-in ratio:**
   ```bash
   python orthotropic_material.py --param sigma_z_2 --init 0.35 --target ratio
   ```

4. **Fit two parameters simultaneously (e.g. in-plane thermal conductivity and cross-plane CTE):**
   ```bash
   python orthotropic_material.py --param sigma_y_2 alpha_T_2_z --target voltage
   ```

5. **Fit with experimental optics overrides (e.g. 5X objective, custom beam offset):**
   ```bash
   python orthotropic_material.py --param sigma_x_2 --w_rms 12.5e-6 --r_0 15.0e-6 --lens_magnification 5.0
   ```

### Option C: Python Module API
```python
from orthotropic_material import run_simulation

# Execute simulation & fitting programmatically (single parameter)
res = run_simulation(
    FileNames_data='5_PE_N1_0p6GPa_radius_vertical_30k-30Hz_0p25pump_0p25probe_44mV_5X.txt',
    param_to_fit='sigma_x_2',
    fit_target='voltage',
    G_12=90e6,
    plot_results=False,
)
print("Fitted value:", res['fit_info']['fitted_value'])  # Returns float for 1 param

# Fit two parameters simultaneously
res_two = run_simulation(
    FileNames_data='5_PE_N1_0p6GPa_radius_vertical_30k-30Hz_0p25pump_0p25probe_44mV_5X.txt',
    param_to_fit=('sigma_y_2', 'alpha_T_2_z'),
    fit_target='voltage',
    plot_results=False,
)
print("Fitted values:", res_two['fit_info']['fitted_value'])  # Returns dict: {'sigma_y_2': ..., 'alpha_T_2_z': ...}
```

---

## 5. Performance Optimizations

1. **Quasi-Static Acoustic Formulation (`quasi_static=True`):** Since $\omega^2 / v^2 \ll p^2$ by 4 orders of magnitude at photothermal frequencies ($f \le 1\text{ MHz}$), the $63 \times 2$ elastodynamic eigenvalue problems and boundary condition matrices ($BCM$) are precomputed once outside the frequency loop rather than recalculated at every frequency, providing a 3x–40x speedup with $< 0.001\%$ numerical difference.
2. **Precomputed Simpson 1D Weight Vectors:** Evaluates reciprocal space integrations via fast NumPy dot products (`np.dot(Zg, simp_w_psi)` and `np.dot(I_p2, simp_w_p)`), removing inner function call overhead.
3. **Iterative Subsampling (`max_fit_points`):** Subsamples frequencies during non-linear optimization iterations to converge in 1–2 seconds, then evaluates all experimental frequency points for the final output.

