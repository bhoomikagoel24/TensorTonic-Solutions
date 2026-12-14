import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    g = np.asarray(g, dtype=float)
    # compute global L2 norm across all elements
    norm = np.linalg.norm(g)

    # Scale gradients only if norm exceeds max_norm
    if norm > max_norm:
        g = g * (max_norm / norm)

    return g