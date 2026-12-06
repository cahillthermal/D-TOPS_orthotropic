import numpy as np


def simpson_inte(array, pace, axis=0):
    """
    Simpson's rule numerical integration matching MATLAB simpson_inte.

    Parameters
    ----------
    array : array_like
        Array of integrand values.
    pace : float
        Integration step size (dx or dp or dpsi).
    axis : int, optional
        Axis along which to integrate. Default is 0.

    Returns
    -------
    float or complex or np.ndarray
        Integrated value.
    """
    arr = np.asarray(array)
    steps = arr.shape[axis]
    if steps < 3 or steps % 2 == 0:
        # Standard Simpson's rule requires odd number of points (even intervals)
        pass

    sl_first = [slice(None)] * arr.ndim
    sl_first[axis] = 0

    sl_last = [slice(None)] * arr.ndim
    sl_last[axis] = -1

    sl_edge = [slice(None)] * arr.ndim
    sl_edge[axis] = slice(2, steps - 2, 2)

    sl_mid = [slice(None)] * arr.ndim
    sl_mid[axis] = slice(1, steps - 1, 2)

    edge_sum = np.sum(arr[tuple(sl_edge)], axis=axis)
    mid_sum = np.sum(arr[tuple(sl_mid)], axis=axis)

    I = (1.0 / 6.0) * (2.0 * pace) * (arr[tuple(sl_first)] + 2.0 * edge_sum + 4.0 * mid_sum + arr[tuple(sl_last)])
    return I
