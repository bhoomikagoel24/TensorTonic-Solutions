import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    X = np.asarray(X, dtype=float)

    # Calculate mean and population standard deviation
    mean = np.mean(X, axis=axis, keepdims=True)
    sigma = np.std(X, axis=axis, ddof=0, keepdims=True)

    # Avoid division by zero or very small standard deviation
    # Basically  replacing the sigma
    sigma = np.where(sigma <= eps, 1.0, sigma)

    # Standardize
    z = (X - mean) / sigma
# First column zero aa jayega, but ye sirf isliye hua kyunki values identical thi.

# Requirement explicitly kehti hai ki small standard deviation wali slice ka output zero hona chahiye. Isliye final result mein us condition ko enforce karna zaroori hai.
    # Set slices with small standard deviation to zero
    z = np.where(np.std(X, axis=axis, keepdims=True) <= eps, 0.0, z)

    return z