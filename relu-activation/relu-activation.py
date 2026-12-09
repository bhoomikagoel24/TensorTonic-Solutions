import numpy as np

def relu(x) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x = np.asarray(x, dtype=float)

    # Apply ReLU elementWise.
    return np.maximum(x,0)
    # return relu(x)