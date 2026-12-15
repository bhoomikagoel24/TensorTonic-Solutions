
import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:

    # Step 1: Convert inputs into NumPy arrays
    x = np.asarray(x, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    beta = np.asarray(beta, dtype=float)

    # Step 2: Decide normalization axes
    if x.ndim == 2:
        axis = (0,)
        shape = (1, -1)

    elif x.ndim == 4:
        axis = (0, 2, 3)
        shape = (1, -1, 1, 1)

    else:
        raise ValueError("Input must be 2D or 4D")

    # Step 3: Calculate mean
    mean = np.mean(x, axis=axis, keepdims=True)

    # Step 4: Calculate variance
    variance = np.var(x, axis=axis, keepdims=True)

    # Step 5: Normalize input
    x_norm = (x - mean) / np.sqrt(variance + eps)

    # Step 6: Apply gamma and beta
    output = gamma.reshape(shape) * x_norm + beta.reshape(shape)

    # Step 7: Return result
    return output
