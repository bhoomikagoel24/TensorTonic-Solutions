import numpy as np

def tanh(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x = np.asarray(x, dtype=float)

    y = np.exp(x)-np.exp(-x)
    z = np.exp(x)+np.exp(-x)
    return y/z