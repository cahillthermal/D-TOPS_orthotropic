import glob
import os
import numpy as np


def GetData_out_in_ratio_f_VSUM(file_name):
    """
    Reads experimental D-TOPS data formatted with 4 columns: [Vin, Vout, f, V_SUM].
    Accepts full paths, relative paths, filenames with or without '.txt',
    or partial/unprefixed filenames in the current working directory.
    """
    if not file_name or not str(file_name).strip():
        raise ValueError("file_name cannot be empty.")

    file_name = str(file_name).strip()
    base_dir = os.path.dirname(os.path.abspath(__file__))

    candidate_paths = [
        file_name,
        f"{file_name}.txt" if not file_name.lower().endswith('.txt') else file_name,
        os.path.join(base_dir, file_name),
        os.path.join(base_dir, f"{file_name}.txt" if not file_name.lower().endswith('.txt') else file_name),
    ]

    resolved_path = None
    for path in candidate_paths:
        if os.path.isfile(path):
            resolved_path = path
            break

    # Fallback: search current directory & script directory for matching suffix/substring
    # (e.g., if '9_PE_N1...' is requested when file on disk is 'PE_N1...' or vice versa)
    if resolved_path is None:
        stem = os.path.splitext(os.path.basename(file_name))[0]
        clean_stem = stem.lstrip('0123456789_')
        for search_dir in [os.getcwd(), base_dir]:
            for txt_file in glob.glob(os.path.join(search_dir, "*.txt")):
                txt_stem = os.path.splitext(os.path.basename(txt_file))[0]
                if stem in txt_stem or (clean_stem and clean_stem in txt_stem):
                    resolved_path = txt_file
                    break
            if resolved_path is not None:
                break

    if resolved_path is None:
        raise FileNotFoundError(
            f"Could not locate data file '{file_name}' in '{os.getcwd()}' or '{base_dir}'."
        )

    data = np.loadtxt(resolved_path)
    # Columns: [Vin, Vout, f, V_SUM]
    Vin = data[:, 0]
    Vout = data[:, 1]
    f = data[:, 2]
    V_SUM = data[:, 3]
    Vratio = -Vin / Vout

    return Vout, Vin, Vratio, V_SUM, f