import os
import numpy as np


def GetData_out_in_ratio_f_VSUM(file_name):
    """
    Reads experimental data from <file_name>.txt formatted with 4 columns:
    [Vin, Vout, f, V_SUM].

    Searches current directory first, then parallel D-TOPS_thinfilm directory if not found.

    Parameters
    ----------
    file_name : str
        Name or path of data file (with or without .txt extension).

    Returns
    -------
    Vout, Vin, Vratio, V_SUM, f : np.ndarray
        Experimental lock-in measurement channels and modulation frequency.
    """
    candidate_paths = []

    # Direct filename or with .txt
    candidate_paths.append(file_name)
    if not file_name.endswith('.txt'):
        candidate_paths.append(f"{file_name}.txt")

    # In parallel D-TOPS_thinfilm folder
    thinfilm_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'D-TOPS_thinfilm')
    candidate_paths.append(os.path.join(thinfilm_dir, file_name))
    if not file_name.endswith('.txt'):
        candidate_paths.append(os.path.join(thinfilm_dir, f"{file_name}.txt"))

    # Explicit full path to D-TOPS_thinfilm if relative fails
    thinfilm_dir_abs = r"C:\Users\david\software projects\D-TOPS_thinfilm"
    candidate_paths.append(os.path.join(thinfilm_dir_abs, file_name))
    if not file_name.endswith('.txt'):
        candidate_paths.append(os.path.join(thinfilm_dir_abs, f"{file_name}.txt"))

    resolved_path = None
    for path in candidate_paths:
        if os.path.isfile(path):
            resolved_path = path
            break

    if resolved_path is None:
        raise FileNotFoundError(
            f"Could not locate data file '{file_name}' in current workspace or D-TOPS_thinfilm directory."
        )

    data = np.loadtxt(resolved_path)
    # data columns: [Vin, Vout, f, V_SUM]
    Vin = data[:, 0]
    Vout = data[:, 1]
    f = data[:, 2]
    V_SUM = data[:, 3]
    Vratio = -Vin / Vout

    return Vout, Vin, Vratio, V_SUM, f
